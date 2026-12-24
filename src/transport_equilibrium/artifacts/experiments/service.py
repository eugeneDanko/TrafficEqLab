"""Immutable published designs. Loading recompiles, but never fits or evaluates."""

from dataclasses import dataclass
import json

from ...core.hashing import canonical_bytes, content_hash
from ...core.identifiers import ObjectId, ObjectType as T
from ...experiments import ExecutionPlan, Repetitions
from ...registry.repositories import experiments as sql
from ..documents import Documents, ensure, link
from ..references import PublicationRef
from .validation import rebuild, resolve, restore_repetitions, specification


@dataclass(frozen=True, slots=True)
class ExperimentPublication:
    experiment_id: ObjectId
    reference: PublicationRef
    plan_hash: str
    reused: bool


@dataclass(frozen=True, slots=True)
class Experiment:
    experiment_id: ObjectId
    reference: PublicationRef
    plan: ExecutionPlan
    _spec: bytes
    _config: bytes

    @property
    def specification(self):
        return json.loads(self._spec)

    @property
    def configuration(self):
        return json.loads(self._config)

    @property
    def plan_hash(self):
        return self.plan.plan_hash


def _store(project):
    return Documents(project, T.EXPERIMENT, "experiment", 12, dict(
        specification=("format_version", "question", "comparison", "selection"),
        configuration=("condition", "design", "repetitions", "sources", "ready", "pinned"),
        plan=("operations", "bindings", "plan_hash")))


@dataclass(frozen=True, slots=True)
class ExperimentService:
    project: object

    def publish(self, *, question, condition, repetitions, design=None, hypothesis=None,
                factors=(), study=None, ready=None, request_key=None):
        return self._publish(None, question, condition, repetitions, design, hypothesis, factors,
                             study, ready, request_key)

    def _publish(self, parent, question, condition, repetitions, design, hypothesis, factors,
                 study, ready, request_key):
        if type(repetitions) is not Repetitions:
            raise TypeError("Use Repetitions")
        store = _store(self.project)
        spec = specification(question, hypothesis, factors, study, parent)
        with store.session(current=True) as (_, _, info):
            uid = info.project_id
        docs, _ = resolve(self.project, store, spec, dict(condition=condition, design=design),
                          repetitions, {} if ready is None else ready)
        if request_key is None:
            request_key = "experiment-v1:" + content_hash("experiment-publication", docs)

        def register(db, pk, context, record, manifest):
            sql.verify(db, uid, pk, context, insert=True)

        oid, reused = store.publish(uid, docs, request_key, lambda: rebuild(self.project, store, docs), register)
        result = self.load(oid)
        ensure(result.reference.content_hash == content_hash("experiment-publication", docs), "Changed EXP")
        return ExperimentPublication(oid, result.reference, result.plan_hash, reused)

    def load(self, experiment_id):
        store = _store(self.project)
        ref, op, pk, docs = store.snapshot(experiment_id)
        context = rebuild(self.project, store, docs)
        with store.session() as (db, _, info):
            ensure(link(db, info.project_id, ref, T.EXPERIMENT) == (op, pk), "Changed EXP")
            sql.verify(db, info.project_id, pk, context)
        spec, config, plan, _ = context
        return Experiment(op.object_id, ref, plan, canonical_bytes(spec), canonical_bytes(config))

    def start(self, experiment_id, *, policy="reuse_if_available"):
        from ...registry.repositories.executions import create
        return create(self.project, self.load(experiment_id), policy)

    def execute(self, experiment_id, *, policy="reuse_if_available"):
        from .execution import run
        return run(self.project, self.start(experiment_id, policy=policy))

    def resume(self, execution_id):
        from .execution import run
        return run(self.project, execution_id)

    def execution(self, execution_id):
        from ...registry.repositories.executions import read
        return read(self.project, execution_id)

    def select(self, execution_id, *, split_id=None, batch_size=32, balance_atol=1e-8, balance_rtol=1e-10):
        from .decisions import select
        return select(self.project, execution_id, split_id, batch_size, balance_atol, balance_rtol)

    def decision(self, decision_id):
        from .decisions import decision
        return decision(self.project, decision_id)

    def approve_test(self, decision_id):
        from .decisions import transition
        return transition(self.project, decision_id, disclose=False)

    def evaluate_test(self, decision_id):
        from .decisions import evaluate_test
        return evaluate_test(self.project, decision_id)

    def fork(self, parent_id, **changes):
        parent = self.load(parent_id)
        spec, config = parent.specification, parent.configuration
        fields = {k: spec[k] for k in ("question", "hypothesis", "factors", "study")}
        fields.update(condition=config["condition"], design=config["design"],
                      repetitions=restore_repetitions(config["repetitions"], len(parent.plan.bindings)),
                      ready=None, request_key=None)
        if changes.keys() - fields.keys():
            raise ValueError("Unknown fork fields")
        # A new design must explicitly opt in to precomputed results.
        return self._publish(parent.reference.to_dict(), **(fields | changes))
