"""Sequential persistent execution. Keep at most one training group alive."""

from collections import defaultdict
from importlib.metadata import version
import platform
from uuid import uuid4

from ...core.exceptions import ProjectError
from ...core.hashing import canonical_bytes
from ...core.identifiers import ObjectId, ObjectType as T
from ...experiments.execution import _preflight, _prepare
from ...publication_service import _owner
from ...registry.repositories import executions as sql, evaluations, models
from ...training import Trainer, LossWeights
from ..documents import ensure, link
from ..evaluations import service as evl
from ..models import publication as mdl
from ..models.loading import checked
from . import recovery
from ..references import PublicationRef


def environment():
    import torch
    import numpy as np

    return dict(package=version("transport-equilibrium"), torch=str(torch.__version__), numpy=np.__version__)


def verify(project, op, value, parent, scheme=None):
    """Check execution equivalence independently of a SQL candidate's key."""
    if op.kind == "TrainModel":
        _, info, source = checked(project, value, with_source=True)
        doc = info.provenance
        ensure(doc["split"] == parent.to_dict() and doc["scheme"] == scheme.to_dict()
               and info.computation_key == op.computation_key
               and canonical_bytes(doc["inputs"]) == canonical_bytes(op.parameters)
               and doc["environment"] == dict(environment(), python=platform.python_version()),
               "Incompatible training source, parameters or environment")
        return info.reference, info.model_hash, (info, source)
    result, evidence = evl.checked(project, value)
    spec = result.specification
    ensure(spec["model"] == parent.to_dict() and result.report.to_dict()["versions"] == environment()
           and canonical_bytes(spec["parameters"]) == canonical_bytes(op.parameters),
           "Incompatible evaluation")
    return result.reference, result.result_hash, evidence


def candidate(project, op, parent, scheme, explicit):
    if explicit:
        return verify(project, op, explicit, parent, scheme)
    with sql.session(project) as (db, _, info):
        _, pk = link(db, info.project_id, parent, T.SPLIT if scheme else T.MODEL)
        numbers = sql.candidates(db, op, pk)
    for number in numbers:
        try:
            return verify(project, op, ObjectId(sql.ROLES[op.kind], number), parent, scheme)
        except (ProjectError, ValueError, OSError):
            # Automatic search may skip an unavailable or incompatible unpinned candidate.
            continue


def origin(exp, op, a):
    return dict(kind="experiment", experiment_id=str(exp.experiment_id), execution_id=a.execution_id,
                node_id=op.node_id, attempt_id=a.attempt_id, request_key=a.request_key,
                computation_key=op.computation_key)


def failure(exc):
    return f"{type(exc).__name__}: {exc}"[:2048]


class Runner:
    def __init__(self, project, state):
        self.p, self.exp = project, state.experiment
        self.eid, self.policy, self.owner = state.execution_id, state.policy, str(uuid4())
        self.uid = project.project_id
        self.nodes = {op.node_id: op for op in self.exp.plan.operations}
        self.done = {n.node_id: n for n in state.nodes if n.reference}
        self.last = {a.node_id: a for a in state.attempts}
        config = self.exp.configuration
        self.sources = config["sources"]
        self.pinned = {k: PublicationRef.from_dict(v) for k, v in config["pinned"].items()}

    def write(self, fn, *args):
        with sql.session(self.p, write=True) as (db, _, info):
            ensure(info.project_id == self.uid, "Project changed")
            return fn(db, *args)

    def inputs(self, prepare):
        load, inspect = prepare.dependencies
        return (PublicationRef.from_dict(self.sources[load]["split"]),
                PublicationRef.from_dict(self.sources[inspect]["scheme"]))

    def reuse(self, op, parent, scheme, a):
        if self.policy == "force_new":
            return
        match = candidate(self.p, op, parent, scheme, self.pinned.get(op.node_id))
        if not match:
            if self.policy == "reuse_only":
                raise LookupError(f"No compatible result for {op.node_id}")
            return
        ref, _, evidence = match
        def confirm(db):
            obj, pk = link(db, self.uid, ref, sql.ROLES[op.kind])
            if scheme:
                info, source = evidence
                models.verify(db, self.uid, obj, info.provenance, source)
            else:
                evaluations.verify(db, self.uid, pk, evidence)
            sql.attach(db, self.uid, self.exp, a, op, obj.object_id, reused=True, expected=ref)
        self.write(confirm)
        return ref

    def attach(self, op, a):
        def commit(db, record, manifest):
            sql.attach(db, self.uid, self.exp, a, op, record.object_id)
        return commit

    def compute(self, op, parent, scheme, a, pipeline):
        if scheme:
            config = op.parameters["training"]
            fit = Trainer(epochs=config["epochs"], learning_rate=config["learning_rate"],
                          weights=LossWeights(**config["loss"])).fit(pipeline)
            def checkpoint(doc):
                ensure(doc["inputs"] == op.parameters and doc["split"] == parent.to_dict()
                       and doc["scheme"] == scheme.to_dict(), "Different training result")
                self.write(recovery.remember, a, recovery.model_stamp(doc))
            return mdl.publish(self.p, fit, origin=origin(self.exp, op, a),
                               checkpoint=checkpoint, attach=self.attach(op, a)).reference
        settings = op.parameters["evaluation"].copy()
        ensure(settings.pop("requires_test_approval") is False, "No test permission")
        bound = self.p.evaluations.evaluate(parent, **settings)
        ensure(canonical_bytes(bound.specification["parameters"]) == canonical_bytes(op.parameters),
               "Evaluation procedure changed")
        recovery.save_report(self, a, bound)
        result = evl.publish(self.p, bound, request_key=a.request_key, attach=self.attach(op, a))
        recovery.discard_report(self.p, a, bound._bytes)
        return result.reference

    def run_node(self, op, parent, scheme=None, split=None, prepare=None):
        name = op.node_id
        if name in self.done:
            node = self.done[name]
            ref, result_hash, evidence = verify(self.p, op, node.reference, parent, scheme)
            ensure(node.result_hash == result_hash, "Changed output hash")
            if node.status == "SUCCEEDED":
                a = self.last[name]
                if scheme:
                    info = evidence[0]
                    ensure(info.provenance["origin"] == origin(self.exp, op, a), "Changed output provenance")
                    mdl._discard(self.p, info)
                else:
                    recovery.discard_registered(self.p, a)
            return ref
        previous = self.last.get(name)
        if previous and previous.status == "RUNNING":
            ref = recovery.restore(self, op, previous, parent, scheme)
            if ref:
                return ref
        a = self.write(sql.begin, self.eid, name, self.owner)
        try:
            ref = self.reuse(op, parent, scheme, a)
            if ref:
                if prepare:
                    self.write(sql.mark, self.eid, prepare.node_id, "REUSED")
                return ref
            pipeline = None
            if prepare:
                try:
                    pipeline = _prepare(split, op.parameters)
                except Exception as exc:
                    self.write(sql.mark, self.eid, prepare.node_id, "FAILED", failure(exc))
                    raise
                self.write(sql.mark, self.eid, prepare.node_id, "SUCCEEDED")
            return self.compute(op, parent, scheme, a, pipeline)
        except Exception as exc:
            with sql.session(self.p, write=True) as (db, _, _):
                if db.execute("SELECT 1 FROM execution_outputs WHERE attempt_id=?", (a.attempt_id,)).fetchone():
                    raise
                if db.execute("SELECT work FROM execution_attempts WHERE attempt_id=?", (a.attempt_id,)).fetchone()[0]:
                    # Preserve the exact pending request for resume. Never substitute another fit.
                    raise
                sql.finish(db, a, "FAILED", failure(exc))
                if prepare:
                    db.execute("""UPDATE execution_nodes SET status='BLOCKED',error=?
                                  WHERE execution_id=? AND node_id=? AND status='PENDING'""",
                               (failure(exc), self.eid, prepare.node_id))
            return None

    def run(self):
        splits = _preflight(self.exp.plan, self.p)
        groups = defaultdict(list)
        with sql.session(self.p, write=True) as (db, _, _):
            for op in self.nodes.values():
                if op.kind in ("LoadSplit", "InspectModel"):
                    sql.mark(db, self.eid, op.node_id, "SUCCEEDED")
                elif op.kind == "EvaluateModel":
                    groups[op.dependencies[1]].append(op)
                    if op.requires_test_approval:
                        sql.mark(db, self.eid, op.node_id, "WAITING_APPROVAL")
        for train_id, group in groups.items():
            train = self.nodes[train_id]
            prepare = self.nodes[train.dependencies[0]]
            allowed = [op for op in group if not op.requires_test_approval]
            if not allowed:
                for op in (prepare, train):
                    self.write(sql.mark, self.eid, op.node_id, "WAITING_APPROVAL")
                continue
            parent, scheme = self.inputs(prepare)
            model = self.run_node(train, parent, scheme, splits[prepare.dependencies[0]], prepare)
            for op in allowed:
                if model:
                    self.run_node(op, model)
                else:
                    self.write(sql.mark, self.eid, op.node_id, "BLOCKED", train_id)
        return sql.read(self.p, self.eid)


def run(project, eid):
    eid = sql.identifier(eid)
    uid = recovery.current_project(project)
    with _owner(project.registry.path, uid, "execution-v1:"+eid):
        return Runner(project, sql.read(project, eid, current=True)).run()
