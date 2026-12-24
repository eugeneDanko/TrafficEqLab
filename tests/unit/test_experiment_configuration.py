"""EXP-001.2.2: model settings, effective defaults and provenance before binding."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict
import json
from pathlib import Path
import subprocess
import sys

import pytest

from transport_equilibrium.core.hashing import canonical_bytes
from transport_equilibrium.experiments import (
    ConfiguredCondition, DesignError, compile_design, iter_configured_conditions, iter_selected_conditions,
)
from transport_equilibrium.experiments import configuration
from transport_equilibrium.models import EdgeArchitecture, HetGATArchitecture, MLPArchitecture, MPNNArchitecture
from transport_equilibrium.pipelines import model_pipeline
from transport_equilibrium.training import LossWeights, Trainer


TASKS = Path(__file__).resolve().parents[2] / "docs/tasks"
SOURCE = json.loads((TASKS / "EXP-001.1.examples.json").read_bytes())
EXAMPLES = {item["name"]: item for item in SOURCE["examples"]}


def raw(architecture="flat-mlp-v1"):
    return {"data": {"split_id": "SPL-0001"}, "model": {"architecture": architecture},
            "training": {"epochs": 4}}


def one(condition):
    row, = iter_configured_conditions(compile_design(condition=condition))
    assert isinstance(row, ConfiguredCondition)
    return row.to_dict()


def from_item(item):
    return compile_design(condition=item["condition"], design=item["design"])


def test_reference_series():
    rows = {}
    for key, n in (("fixed", 1), ("decoder", 2), ("nested", 20)):
        result = from_item(EXAMPLES[key])
        rows[key] = [row.to_dict() for row in iter_configured_conditions(result)]
        assert len(rows[key]) == n
        for row, selected in zip(rows[key], iter_selected_conditions(result), strict=True):
            for name, value in selected.to_dict()["origin"].items():
                assert value == row["origin"][name]
    assert rows["fixed"][0]["origin"] != rows["decoder"][0]["origin"]
    assert rows["fixed"][0]["condition"] == rows["decoder"][0]["condition"]
    settings = [row["condition"] for row in rows["nested"]]
    signatures = {(c["data"]["split_id"], c["model"]["architecture"], canonical_bytes(c["model"]["scheme"]))
                  for c in settings}
    assert len(signatures) == 10
    assert Counter(c["model"]["adapter"] for c in settings) == {"flat-v1": 8, "heterogeneous-v1": 12}
    pairs = defaultdict(list)
    for c in settings:
        if c["model"]["architecture"] == "hetgat-v1":
            candidate = deepcopy(c)
            decoder = candidate["model"]["scheme"].pop("decoder")
            pairs[canonical_bytes(candidate)].append(decoder)
    assert len(pairs) == 6 and all(pair == ["kan", "mlp"] for pair in pairs.values())
    c = settings[16]
    assert c["data"] == {"split_id": "SPL-0002"}
    assert c["model"]["scheme"] == dict(variant="C", hidden_dim=16, all_bpr=True, version=1,
                                         order="VR", od_use="both", decoder="kan",
                                         virtual_score="add", road_score="add")
    assert c["training"] == dict(epochs=8, learning_rate=.001, batch_size=12,
                                  loss=dict(flow=1., load=0., balance=0.), optimizer="Adam",
                                  order="shuffle-train-v1", selection="min_val_mae_smp_earliest",
                                  stopping="fixed_epochs")
    assert c["preprocessing"] == "identity"


@pytest.mark.parametrize(("arch", "key", "mode", "options"), [
    (MLPArchitecture, "flat-v1", "standardize", {}),
    (MLPArchitecture, "flat-v1", "standardize",
     dict(hidden_dims=[7], activation="relu", include_bpr=False)),
    (EdgeArchitecture, "graph-v1", "identity", {}),
    (MPNNArchitecture, "graph-v1", "identity", dict(hidden_dim=12, all_bpr=True)),
    (HetGATArchitecture, "heterogeneous-v1", "identity", dict(variant="A")),
    (HetGATArchitecture, "heterogeneous-v1", "identity", dict(variant="B")),
    (HetGATArchitecture, "heterogeneous-v1", "identity", {}),
    (HetGATArchitecture, "heterogeneous-v1", "identity",
     dict(variant="C", order="RV", decoder="kan", virtual_score="multiply", od_use="value")),
])
def test_owner_contracts_and_adapter_choice(arch, key, mode, options):
    request = raw(arch.name)
    request["model"]["scheme"] = options
    source = deepcopy(request)
    row = one(request)
    assert request == source
    model = row["condition"]["model"]
    actual = options.copy()
    if "hidden_dims" in actual:
        actual["hidden_dims"] = tuple(actual["hidden_dims"])
    scheme = arch.create_scheme(**actual)
    assert model["scheme"] == json.loads(json.dumps(asdict(scheme)))
    assert model["requirements"] == json.loads(json.dumps(asdict(arch.get_requirements(scheme))))
    assert model["adapter"] == key == arch.get_default_adapter(scheme).name
    assert model["output"] == asdict(arch.get_output_spec(scheme))
    assert row["condition"]["preprocessing"] == mode
    assert row["origin"]["automatic"]["model.adapter"] == dict(requested="AUTO", resolved=key)
    assert "model.adapter" in row["origin"]["defaults"]
    request["model"]["adapter"] = "AUTO"
    auto = one(request)
    assert "model.adapter" in auto["origin"]["explicit"]
    assert row["origin"]["automatic"] == auto["origin"]["automatic"]
    request["model"]["adapter"] = key
    explicit = one(request)
    assert explicit["origin"]["automatic"] == {}
    assert explicit["condition"] == auto["condition"] == row["condition"]


def test_defaults_and_explicit_values():
    request = raw()
    implicit = one(request)
    c = implicit["condition"]
    assert c["training"]["learning_rate"] == Trainer(epochs=4).learning_rate
    assert c["training"]["loss"] == asdict(LossWeights())
    assert c["training"]["batch_size"] == 32
    assert c["evaluation"] == dict(partition="val", batch_size=32, balance_atol=1e-8,
                                    balance_rtol=1e-10, requires_test_approval=False)
    assert c["model"]["scheme"] == dict(hidden_dims=[32, 16], activation="silu", include_bpr=True, version=1)
    assert implicit["origin"]["explicit"] == ["data.split_id", "model.architecture", "training.epochs"]
    assert {"training.loss.flow", "preprocessing", "model.scheme.include_bpr",
            "evaluation.partition"} <= set(implicit["origin"]["defaults"])
    request.update(training=deepcopy(c["training"]), preprocessing="standardize",
                   evaluation={k: v for k, v in c["evaluation"].items() if k != "requires_test_approval"})
    request["model"].update(scheme=c["model"]["scheme"], adapter="flat-v1")
    explicit = one(request)
    assert explicit["condition"] == c and explicit["origin"]["defaults"] == []
    request["preprocessing"] = "identity"
    assert one(request)["condition"]["preprocessing"] == "identity"


def test_od_use_owner_normalization():
    request = raw("hetgat-v1")
    for variant, expected in (("A", None), ("B", "both"), ("C", "both")):
        request["model"]["scheme"] = dict(variant=variant)
        default = one(request)
        request["model"]["scheme"]["od_use"] = None
        row = one(request)
        assert default["condition"] == row["condition"]
        assert row["condition"]["model"]["scheme"]["od_use"] == expected
        assert "model.scheme.od_use" in default["origin"]["defaults"]
        assert "model.scheme.od_use" in row["origin"]["explicit"]
        if expected is not None:
            assert row["origin"]["automatic"]["model.scheme.od_use"] == dict(requested=None, resolved="both")


@pytest.mark.parametrize("partition", ["val", "train", "test"])
def test_source_and_test_policy(partition):
    request = raw()
    request["data"].update(dataset_id="DS-0001", project_id="34c172c3-9c2c-4bac-93e9-82cc9fa46940",
                           dataset_hash="0"*64, split_hash="a"*64, publication_hash="f"*64)
    request["evaluation"] = dict(partition=partition, batch_size=1, balance_atol=0, balance_rtol=.5)
    c = one(request)["condition"]
    assert c["data"] == request["data"]
    assert c["evaluation"] == dict(request["evaluation"], requires_test_approval=partition == "test")


def test_real_normalization():
    request = raw()
    request["training"].update(learning_rate=1, loss=dict(flow=1, load=-0., balance=0))
    a = one(request)
    request["training"].update(learning_rate=1., loss=dict(flow=1., load=0, balance=0.))
    b = one(request)
    assert canonical_bytes(a["condition"]) == canonical_bytes(b["condition"])
    assert a["origin"]["design_hash"] != b["origin"]["design_hash"]
    assert canonical_bytes(a["condition"]["training"]["loss"]) == canonical_bytes(
        dict(flow=1., load=0., balance=0.))
    assert type(a["condition"]["training"]["learning_rate"]) is float
    for value in (2**53, 2**53+2, 2**62):
        request["training"]["loss"]["flow"] = value
        assert one(request)["condition"]["training"]["loss"]["flow"] == value


def set_field(obj, path, value):
    *prefix, last = path.split(".")
    for name in prefix:
        obj = obj.setdefault(name, {})
    obj[last] = value


@pytest.mark.parametrize(("path", "value"), [
    ("data.split_id", "SPL-1"), ("data.split_id", "DS-0001"), ("data.split_id", True),
    ("data.dataset_id", "DS-0000"), ("data.dataset_id", None), ("data.project_id", 1),
    ("data.project_id", "34C172C3-9C2C-4BAC-93E9-82CC9FA46940"), ("data.project_id", "bad"),
    ("data.split_hash", "A"*64), ("data.dataset_hash", "f"*63), ("data.publication_hash", 1),
    ("data", []), ("model", True), ("training", None), ("evaluation", []),
    ("model.architecture", "os.system"), ("model.architecture", []),
    ("model.adapter", "graph-v1"), ("model.adapter", "auto"), ("model.adapter", None),
    ("model.scheme", None), ("model.scheme.hidden_dims", "32"), ("model.scheme.hidden_dims", [1, False]),
    ("model.scheme.activation", "RELU"), ("model.scheme.include_bpr", 1), ("model.scheme.version", True),
    ("training.batch_size", True), ("training.batch_size", 0), ("training.batch_size", 1.),
    ("training.learning_rate", True), ("training.learning_rate", 0), ("training.learning_rate", 2**53+1),
    ("training.epochs", 0), ("training.epochs", True), ("training.loss", []),
    ("training.loss.load", -1), ("training.loss.balance", True), ("training.loss.flow", 2**63-1),
    ("training.optimizer", "SGD"), ("training.stopping", "early"), ("training.order", "random"),
    ("training.selection", "test"), ("training.weights", {}), ("training.seed", 42),
    ("preprocessing", None), ("preprocessing", "other"), ("evaluation.partition", "validation"),
    ("evaluation.batch_size", False), ("evaluation.balance_atol", -1), ("evaluation.balance_rtol", 1),
    ("evaluation.balance_atol", True), ("evaluation.balance_rtol", None),
    ("evaluation.allow_test", True), ("evaluation.allow_test", False),
    ("evaluation.requires_test_approval", False),
])
def test_bad_options(path, value):
    request = raw()
    set_field(request, path, value)
    with pytest.raises(DesignError) as err:
        one(request)
    details = err.value.to_dict()
    assert details["stage"] == "configure" and details["field"] == path
    assert details["case_index"] == 0 and details["group_path"] == []
    assert details["reason"] and details["detail"]


@pytest.mark.parametrize("path", ["data", "data.split_id", "training", "training.epochs",
                                  "model", "model.architecture"])
def test_missing(path):
    request = raw()
    if "." in path:
        top, name = path.split(".")
        del request[top][name]
    else:
        del request[path]
    with pytest.raises(DesignError, match="missing_field") as err:
        one(request)
    assert err.value.field == path


@pytest.mark.parametrize("path", ["self", "condition", "data.self", "model.cls", "model.scheme.self",
                                  "model.scheme.kwargs", "model.scheme.options", "model.scheme.__class__",
                                  "training.loss.self", "training.loss.field", "training.value", "evaluation.result"])
def test_unknown_names_never_become_keyword_arguments(path):
    request = raw()
    set_field(request, path, "typo")
    with pytest.raises(DesignError, match="unknown_field") as err:
        one(request)
    assert err.value.field == path


@pytest.mark.parametrize(("arch", "path", "value"), [
    ("edge-v1", "preprocessing", "standardize"),
    ("mpnn-v1", "model.scheme.hidden_dim", 1),
    ("hetgat-v1", "model.scheme.decoder", "invalid"),
    ("hetgat-v1", "model.scheme.road_score", "subtract"),
    ("hetgat-v1", "model.scheme.variant", "F"),
    ("hetgat-v1", "model.scheme.order", "VV"),
    ("flat-mlp-v1", "training.loss", {"flow": 0}),
])
def test_owner_error(arch, path, value):
    request = raw(arch)
    set_field(request, path, value)
    with pytest.raises(DesignError) as err:
        one(request)
    assert err.value.field == path
    assert isinstance(err.value.__cause__, ValueError)
    assert err.value.detail == str(err.value.__cause__)


def test_invalid_combination():
    request = raw("hetgat-v1")
    request["model"]["scheme"] = dict(variant="A", od_use="both")
    with pytest.raises(DesignError, match="no explicit OD volume") as err:
        one(request)
    assert err.value.field == "model.scheme.od_use"


def test_preview_isolation_and_delayed_configuration_error():
    request = raw()
    request["model"]["scheme"] = {"hidden_dims": {"$vary": {"good": [6, 4], "wrong": [0]}}}
    design = dict(combinations=dict(R=dict(grid=["model.scheme.hidden_dims"])), result="@R")
    result = compile_design(condition=request, design=design)
    request["model"]["scheme"]["hidden_dims"]["$vary"]["good"].clear()
    design.clear()
    assert list(iter_configured_conditions(result, limit=0)) == []
    saved, = iter_configured_conditions(result, limit=1)
    with pytest.raises(FrozenInstanceError):
        saved._document = b"{}"
    copy = saved.to_dict()
    copy["condition"]["model"]["scheme"]["hidden_dims"].clear()
    copy["origin"]["automatic"]["model.adapter"].clear()
    stream = iter_configured_conditions(result)
    assert saved == next(stream)
    assert saved.to_dict()["condition"]["model"]["scheme"]["hidden_dims"] == [6, 4]
    with pytest.raises(DesignError) as error:
        next(stream)
    assert (error.value.stage, error.value.case_index, error.value.field) == (
        "configure", 1, "model.scheme.hidden_dims")
    assert error.value.to_dict()["group_path"] == ["wrong"]
    with pytest.raises(DesignError, match="invalid_limit"):
        iter_configured_conditions(result, limit=True)


@pytest.mark.parametrize("stage", ["validate", "resolve"])
def test_prior_errors_preserved(stage):
    request = raw()
    key = "training.epochs"
    request["training"]["epochs"] = {"$vary": {"A": 1, "B": 2}}
    operands = [key, key] if stage == "validate" else [key]
    if stage == "resolve":
        request["model"]["scheme"] = {"activation": {"$vary": {"A": "relu"}}}
    result = compile_design(condition=request, design=dict(combinations=dict(R=dict(grid=operands)), result="@R"))
    with pytest.raises(DesignError) as previous:
        list(iter_selected_conditions(result))
    with pytest.raises(DesignError) as current:
        list(iter_configured_conditions(result))
    assert current.value.stage == stage and current.value.to_dict() == previous.value.to_dict()


@pytest.mark.parametrize("failure", [RuntimeError, TypeError, OSError])
def test_unexpected_error_is_not_an_invalid_setting(monkeypatch, failure):
    def broken(**kwargs):
        raise failure("internal")

    monkeypatch.setattr(MLPArchitecture, "create_scheme", staticmethod(broken))
    stream = iter_configured_conditions(compile_design(condition=raw()))
    with pytest.raises(failure, match="internal"):
        next(stream)


def test_no_inspection_or_execution(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("configuration performed an execution step")

    for owner, names in ((model_pipeline, ("inspect_model", "prepare_model")), (Trainer, ("fit",)),
                         (configuration, ("evaluate",)), (MLPArchitecture, ("build", "validate_data")),
                         (HetGATArchitecture, ("build", "validate_data"))):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    assert len(list(iter_configured_conditions(from_item(EXAMPLES["nested"])))) == 20


def test_million_prefix_is_bounded(monkeypatch):
    request = raw()
    labels = {str(i): i+1 for i in range(10)}
    axes = ["training.epochs", "training.batch_size", "training.loss.flow", "training.loss.load",
            "training.loss.balance", "evaluation.batch_size"]
    for path in axes:
        set_field(request, path, {"$vary": labels})
    result = compile_design(condition=request, design=dict(combinations=dict(R=dict(grid=axes)), result="@R"))
    calls = []
    original = configuration._configure

    def track(row):
        calls.append(row.to_dict()["origin"]["case_index"])
        assert len(calls) <= 5
        return original(row)

    monkeypatch.setattr(configuration, "_configure", track)
    assert result.case_count == 10**6
    rows = list(iter_configured_conditions(result, limit=5))
    assert calls == list(range(5))
    assert [r.to_dict()["condition"]["evaluation"]["batch_size"] for r in rows] == [1, 2, 3, 4, 5]


def test_fresh_no_io(tmp_path):
    result = from_item(EXAMPLES["nested"])
    program = """
import sys, json
from transport_equilibrium.experiments import compile_design, iter_configured_conditions
def block(event, args):
    if event in ('open', 'sqlite3.connect'):
        raise AssertionError(event)
sys.addaudithook(block)
result = compile_design(**json.loads(sys.argv[1]))
rows = [x.to_dict() for x in iter_configured_conditions(result)]
assert not {'torch', 'numpy', 'h5py', 'networkx'}.intersection(sys.modules)
print(json.dumps(rows, allow_nan=False))
"""
    payload = subprocess.check_output([sys.executable, "-I", "-B", "-c", program,
                                       json.dumps(result.to_dict())], cwd=tmp_path)
    assert canonical_bytes(json.loads(payload)) == canonical_bytes(
        [x.to_dict() for x in iter_configured_conditions(result)])
    assert list(tmp_path.iterdir()) == []
