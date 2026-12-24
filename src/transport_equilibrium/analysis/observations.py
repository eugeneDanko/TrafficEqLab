"""Cross-check an already authenticated execution using only its in-memory fields."""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import fields, replace
import re
from types import MappingProxyType

from ..artifacts.experiments.service import Experiment
from ..artifacts.experiments.validation import restore_repetitions
from ..artifacts.references import PublicationRef
from ..artifacts.schemes import SchemeDescriptor
from ..core.exceptions import ProjectError
from ..core.hashing import canonical_bytes, content_hash
from ..core.identifiers import ObjectId, ObjectType as T
from ..experiments.identity import condition_hash, run_hash, training_inputs
from ..experiments.plan_records import ExecutionPlan
from ..experiments.records import ResolvedCondition
from ..registry.repositories import executions as journal
from .records import AnalysisError, NodeState, Observation, ObservationKey


_ATTEMPT = (*journal.SUCCESS, "RUNNING", "FAILED", "INTERRUPTED")
_STATUSES = (*_ATTEMPT, "BLOCKED", "CANCELLED", "READY", "PENDING", "WAITING_APPROVAL")


@contextmanager
def _at(**location):
    try:
        yield
    except AnalysisError:
        raise
    except (ValueError, TypeError, LookupError, AttributeError, ProjectError) as exc:
        raise AnalysisError(str(exc), **location) from exc


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _ref(value, role, uid):
    ref = PublicationRef.from_dict(value.to_dict() if type(value) is PublicationRef else value)
    _check(ObjectId.parse(ref.object_id).object_type is role, f"Expected {role.prefix} reference")
    _check(ref.project_id == uid, "Foreign project reference")
    return ref


def _attempts(state, ops):
    by_node = defaultdict(list)
    ids = set()
    for a in state.attempts:
        with _at(node_id=getattr(a, "node_id", None)):
            _check(type(a) is journal.Attempt and a.execution_id == state.execution_id
                   and ops[a.node_id].kind in journal.ROLES, "Foreign attempt")
            _check(all(type(getattr(a, f.name)) is str or
                       (f.name in ("ended_at", "error", "work") and getattr(a, f.name) is None)
                       for f in fields(a) if f.name != "number"), "Invalid attempt fields")
            previous = by_node[a.node_id]
            _check(type(a.number) is int and a.number == len(previous)+1
                   and (not previous or previous[-1].status in ("FAILED", "INTERRUPTED"))
                   and a.status in _ATTEMPT and (a.status == "RUNNING") == (a.ended_at is None),
                   "Invalid attempt history")
            _check(a.attempt_id not in ids and a.request_key == journal.request_key(
                state.execution_id, a.node_id, journal.identifier(a.attempt_id)), "Invalid attempt identity")
            ids.add(a.attempt_id)
            previous.append(replace(a))
    return by_node


def _nodes(state, ops, uid, pinned, ready=None):
    history = _attempts(state, ops)
    outputs, nodes = {}, {}
    for n in state.nodes:
        with _at(node_id=getattr(n, "node_id", None)):
            _check(type(n) is journal.Node and type(n.node_id) is str and n.node_id in ops
                   and n.node_id not in nodes, "Unexpected or duplicate node")
            op = ops[n.node_id]
            role = journal.ROLES.get(op.kind)
            _check(type(n.status) is str and n.status in _STATUSES
                   and (n.error is None or type(n.error) is str), "Invalid node state")
            pin = _ref(pinned[n.node_id], role, uid) if n.node_id in pinned else None
            explicit = role is T.MODEL and ready is not None and n.node_id in ready
            if explicit:
                _check(pin == _ref(ready[n.node_id], T.MODEL, uid), "Conflicting ready model")
            attempts = tuple(history[n.node_id])
            last = attempts[-1].status if attempts else None
            if last in (*journal.SUCCESS, "RUNNING") or n.status == "RUNNING":
                _check(last == n.status, "Inconsistent last attempt")
            ref = None
            if role and n.status in journal.SUCCESS:
                _check(last == n.status and not op.requires_test_approval, "Unconfirmed output")
                _check(type(n.reference) is PublicationRef and type(n.result_hash) is str
                       and re.fullmatch("[0-9a-f]{64}", n.result_hash), "Missing or invalid output")
                ref = _ref(n.reference, role, uid)
                _check((state.policy != "force_new" or n.status == "SUCCEEDED")
                       and (state.policy != "reuse_only" or n.status == "REUSED"), "Output contradicts policy")
                if pin is not None:
                    _check(n.status == "REUSED" and ref == pin,
                           "Output contradicts pinned input")
                evidence = (ref, n.result_hash, op.source_binding, op.planning_key)
                _check(outputs.setdefault(ref.object_id, evidence) == evidence, "Conflicting output identity")
            else:
                _check(n.reference is None and n.result_hash is None, "Unexpected output")
            blocked = None
            if n.status == "BLOCKED" and op.kind == "EvaluateModel":
                blocked = op.dependencies[1]
                _check(n.error not in ops or n.error == blocked, "Wrong blocking node")
            nodes[n.node_id] = NodeState(
                n.node_id, op.kind, n.status, n.error, attempts, ref, n.result_hash, blocked,
                op.computation_key if op.kind == "TrainModel" else None, op.requires_test_approval,
                canonical_bytes(op.parameters) if op.kind == "EvaluateModel" else None,
                _training_inputs=op._parameters if role is T.MODEL else None,
                pinned_reference=pin if role is T.MODEL else None, explicit_model=explicit)
    for name in ops:
        if name not in nodes:
            raise AnalysisError("Missing execution node", node_id=name)
    return nodes


def _sources(ops, sources, uid):
    result, known = {}, {}
    for name, op in ops.items():
        with _at(node_id=name):
            if op.kind == "LoadSplit":
                reg = op.parameters["registration"]
                ds = _ref(sources[name]["dataset"], T.DATASET, uid)
                split = _ref(sources[name]["split"], T.SPLIT, uid)
                _check(reg["project_id"] == uid and ds.object_id == reg["dataset_id"] and split.object_id == reg["split_id"]
                       and split.manifest_sha256 == reg["manifest_sha256"]
                       and op.source_binding == content_hash("experiment-source", reg, version=1),
                       "Wrong dataset or split binding")
                result[name] = (ds, split)
            elif op.kind == "InspectModel":
                scheme = _ref(sources[name]["scheme"], T.SCHEME, uid)
                descriptor = SchemeDescriptor.from_dict(dict(format_version=1, **op.parameters["model"]))
                _check(scheme.content_hash == descriptor.scheme_hash, "Wrong scheme binding")
                result[name] = (scheme,)
            else:
                continue
            for ref in result[name]:
                _check(known.setdefault(ref.object_id, ref) == ref, "Conflicting source references")
    _check(sources.keys() == result.keys(), "Unexpected sources")
    return result


def _case(b, ops, conditions):
    _check(type(b.condition) is ResolvedCondition, "Expected resolved condition")
    doc = b.condition.to_dict()
    origin, condition = doc["origin"], doc["condition"]
    _check(type(origin["case_index"]) is int and origin["case_index"] == b.case_index
           and all(type(v) is str for v in origin["choices"].values()), "Invalid case origin")
    digest = condition_hash(condition)
    _check(digest == doc["condition_hash"], "Changed condition hash")
    reg = {k: v for k, v in condition["data"].items() if k not in ("created_at", "reused")}
    effective = canonical_bytes(dict(condition, data=reg))
    _check(conditions.setdefault(digest, effective) == effective, "Conflicting effective conditions")
    load = ops[b.load_id].parameters
    _check(canonical_bytes(reg) == canonical_bytes(load["registration"])
           and canonical_bytes(condition["model"]) == canonical_bytes(ops[b.inspect_id].parameters["model"]),
           "Wrong condition sources")
    return (ResolvedCondition(canonical_bytes(doc)), digest, MappingProxyType(origin["choices"]),
            tuple(_path(k) for k in origin["group_path"]), condition, load["fingerprints"])


def _path(key):
    if type(key) is str:
        return key
    _check(type(key) is list and len(key) == 2, "Invalid group path")
    return _path(key[0]), _path(key[1])


def _validate_bindings(plan, config, ops):
    # The plan validator reports global errors. Keep coordinates for local ones.
    repeats = restore_repetitions(config["repetitions"], len(plan.bindings))
    for index, b in enumerate(plan.bindings):
        i, j = b.case_index, b.repetition_index
        if type(i) is not int or type(j) is not int or (i, j) != divmod(index, repeats.count):
            raise AnalysisError("Invalid or duplicate position", case_index=i, repetition_index=j)
        for name, kind in ((b.load_id, "LoadSplit"), (b.inspect_id, "InspectModel"),
                           (b.prepare_id, "PrepareModel"), (b.train_id, "TrainModel"),
                           (b.evaluate_id, "EvaluateModel")):
            if type(name) is not str or name not in ops or ops[name].kind != kind:
                raise AnalysisError(f"Expected {kind}", node_id=name, case_index=i, repetition_index=j)
    _check(len(plan.bindings) % repeats.count == 0, "Incomplete plan repetitions")
    plan.validate()
    return repeats


def _positions(exp, eid, repeats, ops, nodes, sources):
    uid, oid = exp.reference.project_id, exp.reference.object_id
    positions, conditions, runs = {}, {}, {}
    for b in exp.plan.bindings:
        i, j = b.case_index, b.repetition_index
        with _at(case_index=i, repetition_index=j):
            if j == 0:
                resolved, digest, choices, path, condition, fingerprints = _case(b, ops, conditions)
            run = b.run
            pair = run.model_seed, run.shuffle_seed
            _check(all(type(s) is int for s in pair) and pair == repeats.pairs[j]
                   and type(run.parent_seed) is type(repeats.parent_seed)
                   and run.parent_seed == repeats.parent_seed and run.group_path == path,
                   "Changed seeds or group path")
            identity = (digest, *pair)
            _check(run_hash(*identity) == b.run_hash and runs.setdefault(b.run_hash, identity) == identity,
                   "Changed or conflicting run hash")
            train, evaluation = nodes[b.train_id], nodes[b.evaluate_id]
            _check(canonical_bytes(training_inputs(condition, fingerprints, *pair))
                   == canonical_bytes(ops[b.train_id].parameters), "Wrong training inputs")
            proc = evaluation.procedure
            _check(proc["training_key"] == train.computation_key
                   and canonical_bytes(proc["evaluation"]) == canonical_bytes(condition["evaluation"]),
                   "Wrong evaluation inputs")
            _check(not evaluation.reference or train.reference, "Evaluation without model")
            positions[i, j] = Observation(
                ObservationKey(uid, oid, eid, i, j), resolved, digest, b.run_hash, *pair,
                run.parent_seed, path, choices, b.load_id, b.inspect_id, b.prepare_id,
                *sources[b.load_id], *sources[b.inspect_id], train, evaluation)
    return positions


def build(state):
    if type(state) is not journal.Execution:
        raise TypeError("Expected a persisted Execution from project.experiments.execution(eid)")
    with _at():
        eid = journal.identifier(state.execution_id)
        exp = state.experiment
        _check(type(exp) is Experiment and type(exp.plan) is ExecutionPlan and type(state.execution_id) is str
               and type(state.policy) is str and state.policy in journal.POLICIES, "Invalid execution")
        ref = _ref(exp.reference, T.EXPERIMENT, exp.reference.project_id)
        _check(exp.experiment_id == ObjectId.parse(ref.object_id), "Changed experiment ID")
        plan, config, spec = exp.plan, exp.configuration, exp.specification
        ops = {op.node_id: op for op in plan.operations}
        repeats = _validate_bindings(plan, config, ops)
        sources = _sources(ops, config["sources"], ref.project_id)
        nodes = _nodes(state, ops, ref.project_id, config["pinned"], config["ready"])
        positions = _positions(exp, eid, repeats, ops, nodes, sources)
        docs = dict(specification=spec, configuration=config, plan=plan.to_dict())
        _check(content_hash("experiment-publication", docs, version=1) == ref.content_hash,
               "Changed EXP specification, configuration or plan")
        return ref, canonical_bytes(spec), canonical_bytes(config["design"]), nodes, positions
