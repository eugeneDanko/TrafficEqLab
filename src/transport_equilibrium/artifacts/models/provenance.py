"""Check the original fit and derive a stable, JSON-only publication request."""

from dataclasses import asdict
from math import isfinite
from uuid import UUID

from ...core.hashing import content_hash
from ...core.identifiers import ObjectType as T
from ...evaluation.evaluate import _independent
from ...pipelines.inference import Predictor, encode
from ...registry.schema import _timestamp
from ...storage.formats.json import decode
from ...training import TrainingResult
from ...training.identity import actual_inputs, fingerprints, operation_key
from ..references import capture_reference
from ..schemes import SchemeDescriptor, describe_scheme


def require(ok, message):
    if not ok:
        raise ValueError(f"Invalid MDL: {message}")


def training_uuid(value):
    uid = UUID(value) if type(value) is str else value
    require(type(uid) is UUID and uid.version == 4 and str(uid) == str(value), "training UUID")
    return uid


def key(uid):
    return f"model-v1:{training_uuid(uid)}:best"


def describe(meta, receipt, sch, spl, origin):
    uid = receipt["training_id"]
    training_uuid(uid)
    _timestamp(receipt["completed_at"])
    require(type(receipt["seconds"]) is float and isfinite(receipt["seconds"]) and receipt["seconds"] >= 0,
            "elapsed time")
    params = actual_inputs(meta, receipt["fingerprints"])
    computation = operation_key("TrainModel", params)
    request_key = key(uid)
    if origin != {"kind": "manual"}:
        require(origin["kind"] == "experiment" and set(origin) == {
            "kind", "experiment_id", "execution_id", "node_id", "attempt_id", "request_key", "computation_key"
        } and all(type(v) is str and v.strip() for v in origin.values())
            and origin["computation_key"] == computation, "execution binding")
        request_key = origin["request_key"]
    best = meta["best_epoch"]
    return dict(format_version=1, role="best", epoch=best, bundle_version=meta["format_version"],
                best_val_mae_smp=meta["history"][best]["val"]["mae_smp"], request_key=request_key,
                training_id=uid, completed_at=receipt["completed_at"], seconds=receipt["seconds"],
                scheme=sch.to_dict(), split=spl.to_dict(), origin=origin, environment=meta["versions"],
                model_hash=receipt["model_hash"], weights_sha256=meta["weights_sha256"],
                inputs=params, computation_key=computation,
                transform_hash=content_hash("model-transform", meta["transform"], version=1))


def descriptor(meta):
    return SchemeDescriptor.from_dict(dict(format_version=1, architecture=meta["architecture"],
                                           scheme=meta["scheme"]))


def from_fit(project, result, origin):
    require(type(result) is TrainingResult and type(result.predictor) is Predictor, "original TrainingResult")
    require(type(result._snapshot) is bytes, "fit snapshot")
    predictor = result.predictor
    receipt = decode(result._snapshot)
    require(type(result.training_id) is UUID and str(result.training_id) == receipt["training_id"]
            and predictor.model_hash == receipt["model_hash"], "changed fit identity")
    meta = predictor.metadata
    require(str(project.project_id) == meta["source"]["project_id"], "foreign project")
    split = project.splits.load(meta["source"]["split_id"])
    require(type(result.history) is tuple and type(result.best_epoch) is int
            and result.best_epoch == meta["best_epoch"]
            and encode([asdict(h) for h in result.history]) == encode(meta["history"])
            and all(h.train.count == len(split.train) and h.val.count == len(split.val) for h in result.history),
            "changed history, best epoch or coverage")
    actual = getattr(predictor.adapter, "actual", predictor.adapter)
    implementation = f"{type(actual).__module__}.{type(actual).__qualname__}"
    require(implementation == meta["adapter"]["implementation"] and not getattr(actual, "__dict__", {}),
            "adapter implementation")
    _independent(predictor, split, "val")
    require(receipt["fingerprints"] == fingerprints(split), "train or val changed")
    arch, scheme = descriptor(meta).restore()
    require(describe_scheme(arch, predictor.scheme) == describe_scheme(arch, scheme), "scheme changed")
    spl = capture_reference(project, split.split_id, expected_type=T.SPLIT)
    require(spl.manifest_sha256 == meta["source"]["manifest_sha256"], "SPL changed")
    sch = project.schemes.publish(arch, scheme).reference
    return describe(meta, receipt, sch, spl, origin)


def digest(doc):
    return content_hash("model-publication", doc, version=1)
