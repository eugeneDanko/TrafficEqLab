"""Check actual training outputs of one snapshot. No candidate search or EVL reads."""

from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType

from ...artifacts.models.provenance import key as manual_key, training_uuid
from ...artifacts.references import PublicationRef, PublicationReferenceError
from ...core.exceptions import IdentifierError, ProjectError
from ...core.hashing import canonical_bytes
from ...core.identifiers import ObjectId, ObjectType as T
from ...registry.repositories import executions
from ...storage import CorruptPackage
from ...training.identity import operation_key
from ..dataset import AnalysisDataset
from ..records import AnalysisError
from .records import ModelDiagnostic, ModelSummaries, ModelSummary, ModelUse, TrainingSummary


@dataclass(frozen=True, slots=True)
class _Issue:
    stage: str
    reason: str
    detail: str
    verification: str = "INCONSISTENT"


@dataclass(frozen=True, slots=True)
class _Evidence:
    training: TrainingSummary
    model: ModelSummary
    inputs: bytes


def _reference_issue(exc):
    # The files/integrity_error report can collapse I/O failure and corruption.
    status = "NOT_CHECKED"
    if exc.reason == "not_found" or isinstance(exc.__cause__, FileNotFoundError):
        status = "MISSING"
    elif exc.reason in ("registration_changed", "foreign_project", "wrong_type", "mismatch",
                        "invalid_reference", "invalid_id", "invalid_hash", "invalid_project_id"):
        status = "INCONSISTENT"
    elif isinstance(exc.__cause__, CorruptPackage):
        status = "CORRUPTED"
    return _Issue(exc.stage, exc.reason, str(exc), status)


def _extract(ref, info):
    if info.reference != ref:
        return _Issue("publication", "reference", "Returned MDL differs from the requested publication")
    doc = info.provenance
    uid = training_uuid(doc["training_id"])
    scheme = PublicationRef.from_dict(doc["scheme"])
    split = PublicationRef.from_dict(doc["split"])
    params = doc["inputs"]
    origin = doc["origin"]
    if doc["role"] != "best" or doc["format_version"] != 1:
        return _Issue("provenance", "role", "Expected a v1 best model")
    if operation_key("TrainModel", params) != doc["computation_key"]:
        return _Issue("provenance", "computation_key", "Training inputs disagree with the recorded key")
    if origin == {"kind": "manual"}:
        expected = manual_key(uid)
    elif origin["kind"] == "experiment":
        ObjectId.parse(origin["experiment_id"], expected_type=T.EXPERIMENT)
        expected = executions.request_key(executions.identifier(origin["execution_id"]),
                                          origin["node_id"], executions.identifier(origin["attempt_id"]))
        if origin["request_key"] != expected or origin["computation_key"] != doc["computation_key"]:
            return _Issue("provenance", "origin", "Contradictory original training attempt")
    else:
        return _Issue("provenance", "origin", "Unknown training origin")
    if doc["request_key"] != expected:
        return _Issue("provenance", "request_key", "Publication request differs from training origin")

    training = TrainingSummary(
        ref.project_id, uid, scheme, split, params["train"], params["val"], doc["computation_key"],
        int(params["model_seed"]), int(params["shuffle_seed"]), doc["completed_at"], doc["seconds"],
        doc["epoch"], doc["best_val_mae_smp"], canonical_bytes(params["model"]),
        canonical_bytes(params["representation"]), canonical_bytes(params["training"]),
        canonical_bytes(params["versions"]), canonical_bytes(params["numerical_policy"]),
        canonical_bytes(doc["environment"]), canonical_bytes(origin))
    model = ModelSummary(ref, uid, scheme, split, params["model"]["architecture"], doc["role"],
                         doc["epoch"], doc["bundle_version"], doc["model_hash"],
                         doc["weights_sha256"], doc["transform_hash"])
    return _Evidence(training, model, canonical_bytes(params))


def _read(service, ref):
    # Only the existing loader opens files and the registry. Never retain its
    # ModelInfo, predictor, history or exception traceback in a summary.
    try:
        info = service.info(ref)
    except PublicationReferenceError as exc:
        return _reference_issue(exc)
    except FileNotFoundError as exc:
        return _Issue("models.info", "file_not_found", str(exc), "MISSING")
    except CorruptPackage as exc:
        return _Issue("models.info", "corrupt_package", str(exc), "CORRUPTED")
    except (ImportError, OSError, ProjectError, ValueError) as exc:
        # The loader uses ValueError both for bundle validation and for
        # incompatible runtime settings. Neither establishes a missing file.
        return _Issue("models.info", type(exc).__name__, str(exc), "NOT_CHECKED")
    try:
        return _extract(ref, info)
    except (ValueError, IdentifierError) as exc:
        return _Issue("provenance", "invalid_identity", str(exc))


def _conflicts(results):
    """Mark every conflicting publication, including the first one encountered."""
    ids, roles, trainings = {}, {}, {}
    invalid = {}
    for ref, item in results.items():
        first = ids.setdefault(ref.object_id, ref)
        if first != ref:
            invalid[first] = invalid[ref] = "conflicting_model_id"
        if isinstance(item, _Issue):
            continue
        key = ref.project_id, item.training.training_id
        previous = trainings.setdefault(key, ref)
        if results[previous].training != item.training:
            invalid[previous] = invalid[ref] = "conflicting_training"
        first = roles.setdefault((key, item.model.role), ref)
        if ref != first:
            invalid.setdefault(first, "conflicting_role")
            invalid.setdefault(ref, "conflicting_role")
    for ref, reason in invalid.items():
        results[ref] = _Issue("identity", reason, "Conflicting publications for one ID, UUID or role")


def _binding(row, item):
    n, t, model = row.training, item.training, item.model
    if row.scheme != t.scheme or row.split != t.split:
        return _Issue("binding", "sources", "Expected the exact SCH and SPL of this position")
    if n.result_hash != model.model_hash:
        return _Issue("binding", "model_hash", "Journal and model hashes differ")
    if n.computation_key != t.computation_key:
        return _Issue("binding", "computation_key", "Different TrainModel key")
    if (type(row.model_seed) is not int or type(row.shuffle_seed) is not int or
            (row.model_seed, row.shuffle_seed) != (t.model_seed, t.shuffle_seed)):
        return _Issue("binding", "seeds", "Different model or shuffle seed")
    if n._training_inputs != item.inputs:
        return _Issue("binding", "inputs", "Training inputs differ from the plan")
    if n.pinned_reference is not None and n.pinned_reference != model.reference:
        return _Issue("binding", "pinned", "Output differs from the pinned MDL")
    a = n.last_attempt
    if not a or a.status != n.status or a.node_id != n.node_id or a.execution_id != row.key.execution_id:
        return _Issue("binding", "attempt", "Missing or inconsistent final training attempt")
    origin = t.origin
    if n.status == "SUCCEEDED":
        expected = dict(kind="experiment", experiment_id=row.key.experiment_id,
                        execution_id=row.key.execution_id, node_id=n.node_id, attempt_id=a.attempt_id,
                        request_key=a.request_key, computation_key=n.computation_key)
        if origin != expected or n.pinned_reference is not None:
            return _Issue("binding", "own_origin", "New model does not match the producing attempt")
        return "OWN"
    if origin["kind"] == "manual":
        return "MANUAL"
    if origin["execution_id"] == row.key.execution_id or origin["attempt_id"] == a.attempt_id:
        return _Issue("binding", "reuse_origin", "Reused model claims the current execution or attempt")
    return "SAME_EXP" if origin["experiment_id"] == row.key.experiment_id else "OTHER_EXP"


def _selection(node):
    if node.reference is None:
        return "NO_OUTPUT"
    if node.status == "SUCCEEDED":
        return "NEW"
    if node.explicit_model:
        return "EXPLICIT_MODEL"
    return "VIA_EVALUATION" if node.pinned_reference is not None else "AUTOMATIC"


def _check_snapshot(ds, rows):
    seen = set()
    for row in rows:
        key, n = row.key, row.training
        if (key in seen or key.project_id != ds.project_id or key.experiment_id != ds.experiment_id
                or key.execution_id != ds.execution_id or n.kind != "TrainModel"
                or ds.node(n.node_id) != n or (n.status in executions.SUCCESS) != (n.reference is not None)
                or (n.explicit_model and n.pinned_reference is None)):
            raise AnalysisError("Inconsistent snapshot", node_id=n.node_id,
                                case_index=key.case_index, repetition_index=key.repetition_index)
        seen.add(key)


def load_model_summaries(ds: AnalysisDataset, project) -> ModelSummaries:
    """Verify one snapshot against the same project, without refreshing its journal."""
    if type(ds) is not AnalysisDataset:
        raise TypeError("Expected AnalysisDataset.from_execution(state)")
    with executions.session(project) as (_, _, info):
        if str(info.project_id) != ds.project_id:
            raise AnalysisError("Foreign project")
    rows = ds.observations()
    _check_snapshot(ds, rows)
    refs = dict.fromkeys(r.training.reference for r in rows if r.training.reference is not None)
    results = {ref: _read(project.models, ref) for ref in refs}
    _conflicts(results)
    positions, trainings, models = {}, {}, {}
    failures = defaultdict(list)
    for row in rows:
        node = row.training
        ref = node.reference
        item = results.get(ref)
        if item is None:
            check = _Issue("execution", "NO_OUTPUT", node.error or node.status, "NOT_CHECKED")
        elif isinstance(item, _Issue):
            check = item
        else:
            check = _binding(row, item)
        if isinstance(check, _Issue):
            failures[ref, node.node_id, check].append(row.key)
            status, reason = check.verification, check.reason
            relation = model = training = None
        else:
            status, reason, relation = "VERIFIED", None, check
            model = models.setdefault(ref, item.model)
            training = trainings.setdefault((ds.project_id, item.training.training_id), item.training)
        positions[row.key] = ModelUse(row.key, row.run_hash, node.node_id, node.status, _selection(node),
                                      ref, status, reason, relation, training, model)
    issues = tuple(ModelDiagnostic(err.stage, err.reason, err.detail, err.verification, ref, node, tuple(keys))
                   for (ref, node, err), keys in failures.items())
    return ModelSummaries(ds.reference, ds.execution_id, ds.plan_hash, tuple(positions.values()),
                          MappingProxyType(trainings), MappingProxyType(models), issues, MappingProxyType(positions))
