"""Protocol and conflict checks without a project, torch or physical artifacts."""

from dataclasses import replace
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4

import pytest

from transport_equilibrium.analysis.records import NodeState, ObservationKey
from transport_equilibrium.analysis.summary import models
from transport_equilibrium.artifacts.references import PublicationRef, PublicationReferenceError
from transport_equilibrium.core.hashing import canonical_bytes
from transport_equilibrium.registry.repositories.executions import Attempt, request_key
from transport_equilibrium.storage import CorruptPackage
from transport_equilibrium.training.identity import operation_key


def test_import():
    subprocess.run([sys.executable, "-I", "-B", "-c",
                    "import sys; import transport_equilibrium.analysis.summary.models; "
                    "assert {'pandas','torch'}.isdisjoint(sys.modules)"], check=True)


@pytest.fixture
def case():
    project, eid, aid, uid = (str(uuid4()) for _ in range(4))
    ref = PublicationRef(1, project, "MDL-0001", 1, 1, 1, "1"*64, "2"*64)
    sch = replace(ref, object_id="SCH-0001")
    spl = replace(ref, object_id="SPL-0001")
    key = ObservationKey(project, "EXP-001", eid, 0, 0)
    request = request_key(eid, "op-000003", aid)
    attempt = Attempt(eid, "op-000003", aid, 1, str(uuid4()), request, "start", "end", "SUCCEEDED", None, None)
    params = dict(train="a"*64, val="b"*64, model_seed="0", shuffle_seed=str(2**64-1),
                  model=dict(architecture="example"), representation={}, training={},
                  versions={}, numerical_policy={})
    digest = operation_key("TrainModel", params)
    origin = dict(kind="experiment", experiment_id=key.experiment_id, execution_id=eid, attempt_id=aid,
                  node_id=attempt.node_id, request_key=request, computation_key=digest)
    doc = dict(format_version=1, role="best", epoch=0, best_val_mae_smp=0., completed_at="end",
               seconds=0., bundle_version=1, training_id=uid, scheme=sch.to_dict(), split=spl.to_dict(),
               inputs=params, origin=origin, request_key=request, computation_key=digest,
               environment={"python": "recorded"}, model_hash="4"*64, weights_sha256="5"*64, transform_hash="6"*64)
    node = NodeState(attempt.node_id, "TrainModel", "SUCCEEDED", None, (attempt,), ref, "4"*64,
                     None, digest, False, None, canonical_bytes(params))
    row = SimpleNamespace(training=node, key=key, scheme=sch, split=spl, model_seed=0, shuffle_seed=2**64-1)
    return row, SimpleNamespace(provenance=doc, reference=ref)


@pytest.mark.parametrize("damage", ["split", "scheme", "model_seed", "shuffle_seed", "computation_key",
                                    "inputs", "result_hash", "pinned", "attempt", "manual", "experiment",
                                    "bool", "origin", "request", "reference"])
def test_wrong_binding(case, damage):
    row, info = case
    n, d = row.training, info.provenance
    if damage in ("split", "scheme"):
        setattr(row, damage, replace(getattr(row, damage), content_hash="e"*64))
    elif damage in ("model_seed", "shuffle_seed"):
        setattr(row, damage, 42)
    elif damage == "bool":
        row.model_seed = False
    elif damage in ("computation_key", "result_hash"):
        row.training = replace(n, **{damage: "a"*64})
    elif damage == "inputs":
        row.training = replace(n, _training_inputs=b"{}")
    elif damage == "pinned":
        row.training = replace(n, pinned_reference=replace(info.reference, object_id="MDL-0002"))
    elif damage == "attempt":
        row.training = replace(n, attempts=(replace(n.last_attempt, attempt_id=str(uuid4())),))
    elif damage == "manual":
        d["origin"] = {"kind": "manual"}
        d["request_key"] = models.manual_key(d["training_id"])
    elif damage == "experiment":
        d["origin"]["experiment_id"] = "EXP-002"
    elif damage == "origin":
        d["origin"]["attempt_id"] = str(uuid4())
    elif damage == "request":
        d["request_key"] = "foreign"
    else:
        info.reference = replace(info.reference, object_id="EVL-0001")
    item = models._extract(n.reference, info)
    issue = item if isinstance(item, models._Issue) else models._binding(row, item)
    assert issue.verification == "INCONSISTENT"


def test_reuse_identity(case):
    row, info = case
    node = row.training
    item = models._extract(node.reference, info)
    assert models._binding(row, item) == "OWN"
    assert item.training.environment["python"] == "recorded"
    row.training = replace(node, status="REUSED", attempts=(replace(node.last_attempt, status="REUSED"),))
    assert models._binding(row, item).reason == "reuse_origin"
    assert models._selection(replace(row.training, pinned_reference=node.reference, explicit_model=True)) == "EXPLICIT_MODEL"


@pytest.mark.parametrize("damage", ["role", "training", "model_id"])
def test_conflicting_groups(case, damage):
    row, info = case
    ref = info.reference
    original = models._extract(ref, info)
    other = replace(ref, object_id="MDL-0002") if damage != "model_id" else replace(ref, content_hash="a"*64)
    t = original.training
    if damage == "training":
        t = replace(t, seconds=100.)
    second = replace(original, model=replace(original.model, reference=other), training=t)
    for results in ({ref: original, other: second}, {other: second, ref: original}):
        models._conflicts(results)
        assert all(x.verification == "INCONSISTENT" for x in results.values())


@pytest.mark.parametrize("error,expected", [
    (FileNotFoundError(), "MISSING"), (PermissionError(), "NOT_CHECKED"),
    (ModuleNotFoundError("torch"), "NOT_CHECKED"), (CorruptPackage("checksum"), "CORRUPTED"),
    (PublicationReferenceError("MDL-0001", "registry", "not_found", "none"), "MISSING"),
    (PublicationReferenceError("MDL-0001", "registry", "mismatch", "id"), "INCONSISTENT"),
    (PublicationReferenceError("MDL-0001", "recheck", "registration_changed", "new"), "INCONSISTENT"),
    (PublicationReferenceError("MDL-0001", "files", "integrity_error", "missing"), "NOT_CHECKED"),
    (PublicationReferenceError("MDL-0001", "registry", "unavailable", "status"), "NOT_CHECKED")
])
def test_failure_codes(case, error, expected):
    def fail(ref):
        raise error
    item = models._read(SimpleNamespace(info=fail), case[1].reference)
    assert item.verification == expected and not hasattr(item, "__traceback__")


@pytest.mark.parametrize("error", [RuntimeError, AssertionError, AttributeError, TypeError, KeyError])
def test_programming_errors(case, error):
    def fail(ref):
        raise error("unexpected")
    with pytest.raises(error):
        models._read(SimpleNamespace(info=fail), case[1].reference)
