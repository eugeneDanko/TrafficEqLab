"""Only disposable published projects. Structural inspection never opens a sample."""

from collections import Counter
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path

import pytest

from test_flat_inspection import SplitSpec, example, h5py, tree
from transport_equilibrium.core.hashing import canonical_bytes, content_hash
from transport_equilibrium.experiments import (
    DesignError, ResolvedCondition, ValidationReport, compile_design,
    iter_condition_checks, iter_configured_conditions, validate_conditions,
)
from transport_equilibrium.models import EdgeArchitecture, HetGATArchitecture, MLPArchitecture, MPNNArchitecture
from transport_equilibrium.pipelines import model_pipeline
from transport_equilibrium.splitting import DatasetView
from transport_equilibrium.splitting.service import SplitService
from transport_equilibrium.training import Trainer


DOCUMENT = Path(__file__).resolve().parents[2] / "docs/tasks/EXP-001.1.examples.json"
EXAMPLES = {item["name"]: item for item in json.loads(DOCUMENT.read_bytes())["examples"]}


def reference(name):
    item = EXAMPLES[name]
    return compile_design(condition=item["condition"], design=item["design"])


def settings():
    return dict(data={"split_id": "SPL-0001"}, model={"architecture": "flat-mlp-v1"},
                training={"epochs": 4})


def grid(condition, *axes):
    return compile_design(condition=condition, design={"combinations": {"R": {"grid": list(axes)}},
                                                      "result": "@R"})


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    project, first = example(tmp_path_factory.mktemp("two_splits"))
    spec = SplitSpec("second", first.dataset_id, "random_problem", 109, counts=dict(train=4, val=2, test=2))
    preview = project.splits.preview(spec)
    second = project.splits.publish(preview, audit=project.splits.audit(preview), request_key="second")
    assert str(second.split_id) == "SPL-0002"
    return project, first


@pytest.fixture(scope="module")
def foreign(tmp_path_factory):
    return example(tmp_path_factory.mktemp("another"))


@pytest.fixture(scope="module", params=["profile", "shape"])
def topology(request, tmp_path_factory):
    return request.param, *example(tmp_path_factory.mktemp(request.param), request.param)


def counters(monkeypatch):
    counts = Counter()
    load, inspect = SplitService.load, model_pipeline.inspect_model

    def track_load(self, split_id):
        counts[str(split_id)] += 1
        return load(self, split_id)

    def track_inspect(**kwargs):
        counts["inspect"] += 1
        return inspect(**kwargs)

    monkeypatch.setattr(SplitService, "load", track_load)
    monkeypatch.setattr(model_pipeline, "inspect_model", track_inspect)
    return counts


def test_c6_read_only_and_repeated_paths(pair, monkeypatch):
    project, _ = pair
    before = tree(project)
    counts = counters(monkeypatch)

    def forbidden(*args, **kwargs):
        pytest.fail("physical access or execution")

    for owner, names in ((DatasetView, ("iter_samples", "iter_batches", "read_positions", "__getitem__", "load_sample")),
                         (h5py.h5f, ("open",)), (model_pipeline, ("prepare_model",)), (Trainer, ("fit",)),
                         (MLPArchitecture, ("build",)), (EdgeArchitecture, ("build",))):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    result = reference("nested")
    report = validate_conditions(result, project=project)
    assert counts == {"SPL-0001": 1, "SPL-0002": 1, "inspect": 10}
    assert isinstance(report, ValidationReport) and report.ok and report.complete
    assert (report.processed, report.successful, report.failed, report.unique_conditions) == (20, 20, 0, 20)
    doc = report.to_dict()
    assert (doc["sources"], doc["source_schemes"], doc["adapters"]) == (2, 10, 2)
    assert doc["scope"] == "metadata" and not doc["test_authorized"]
    resolved = report.require()
    assert len(resolved) == 20
    for index, (bound, configured) in enumerate(zip(resolved, iter_configured_conditions(result), strict=True)):
        assert isinstance(bound, ResolvedCondition) and bound.status == "UNVERIFIED"
        row = bound.to_dict()
        assert row["origin"] == configured.to_dict()["origin"]
        assert row["origin"]["case_index"] == index
        assert row["unverified"] == ["physical arrays and directed edge order"]
        condition = row["condition"]
        assert "reused" not in condition["data"]
        assert condition["data"]["split_id"] == ("SPL-0001" if index < 8 else "SPL-0002")
        if index == 16:
            spec = condition["representation"]["data_spec"]
            assert spec["node_scale"] == [1, 1, 1000, 1000]
            assert spec["road_scale"] == [10, 1000, 1, 4] and spec["od_scale"] == 1000
        condition["data"].pop("created_at")
        assert content_hash("experiment-condition", condition, version=1) == bound.condition_hash
    doc["rows"][0]["origin"]["group_path"].clear()
    report.summary["equivalence_groups"].clear()
    assert report.to_dict()["rows"][0]["origin"]["group_path"] == [["S1", "A"], ["large", "relu"]]
    assert len(report.summary["equivalence_groups"]) == 20
    with pytest.raises(FrozenInstanceError):
        report.limit = 3

    design = result.to_dict()
    design["design"]["combinations"]["Groups"] = dict(Left="@C6", Right="@C6")
    design["design"]["result"] = "@Groups"
    again = validate_conditions(compile_design(**design), project=project)
    assert counts == {"SPL-0001": 2, "SPL-0002": 2, "inspect": 20}
    assert len(again.require()) == 40 and again.unique_conditions == 20
    assert sorted(again.summary["equivalence_groups"].values()) == [[i, i+20] for i in range(20)]
    assert len({canonical_bytes(c.to_dict()["origin"]["group_path"]) for c in again.require()}) == 40
    assert tree(project) == before


def test_sources_and_hash_equivalence(pair, foreign, monkeypatch):
    project, first = pair
    other, second = foreign
    assert first.split_id == second.split_id and first.project_id != second.project_id
    fixed, = validate_conditions(reference("fixed"), project=project).require()
    kan, mlp = validate_conditions(reference("decoder"), project=project).require()
    assert fixed.condition_hash == kan.condition_hash != mlp.condition_hash
    assert fixed.to_dict()["origin"] != kan.to_dict()["origin"]
    assert fixed.condition_hash != validate_conditions(reference("fixed"), project=other).require()[0].condition_hash
    expected = {key: first.registration.to_dict()[key] for key in
                ("project_id", "dataset_id", "split_id", "dataset_hash", "split_hash", "publication_hash")}
    condition = deepcopy(EXAMPLES["fixed"]["condition"])
    condition["data"] = expected
    same = compile_design(condition=condition)
    assert validate_conditions(same, project=project).require()[0].condition_hash == fixed.condition_hash
    wrong = validate_conditions(same, project=other)
    assert any(e["field"] == "data.project_id" for e in wrong.summary["errors"])
    with pytest.raises(ValueError):
        wrong.require()

    counts = counters(monkeypatch)
    options = {"A": expected}
    for key in ("dataset_id", "project_id", "split_hash", "dataset_hash", "publication_hash"):
        value = {"dataset_id": "DS-0042", "project_id": str(other.project_id)}.get(key, "0"*64)
        options[key] = dict(expected, **{key: value})
    options["Z"] = {"split_id": "SPL-0001"}
    condition["data"] = {"$vary": options}
    mixed = validate_conditions(grid(condition, "data"), project=project)
    assert counts == {"SPL-0001": 1, "inspect": 1}
    assert mixed.complete and not mixed.ok and mixed.successful == 2 and mixed.failed == 5
    assert mixed.unique_conditions == 1
    assert [row.case_index for row in mixed.rows if row.ok] == [0, 1]
    assert {e["field"] for e in mixed.summary["errors"]} == {"data."+k for k in options if len(k) > 1}
    for e in mixed.summary["errors"]:
        assert e["expected"] != e["actual"]
    with pytest.raises(ValueError):
        mixed.require()


def test_nonexistent_and_substituted_split(pair, monkeypatch):
    project, split = pair
    request = settings()
    request["data"]["split_id"] = "SPL-0002"
    result = compile_design(condition=request)
    with monkeypatch.context() as local:
        local.setattr(SplitService, "load", lambda self, identifier: split)
        report = validate_conditions(result, project=project)
        assert not report.ok and report.summary["errors"][0]["reason"] == "wrong_split"
    assert validate_conditions(result, project=project).ok
    request["data"]["split_id"] = "SPL-0999"
    report = validate_conditions(compile_design(condition=request), project=project)
    assert report.rows[0].status == "UNAVAILABLE"
    assert report.summary["errors"][0]["reason"] == "ObjectNotFoundError"
    assert not report.ok and report.successful == 0
    with pytest.raises(ValueError):
        report.require()


def test_compatibility_matches_owner(topology):
    mode, project, split = topology
    variants = [
        (MLPArchitecture(), {"include_bpr": False}), (MLPArchitecture(), {}),
        (EdgeArchitecture(), {}), (MPNNArchitecture(), {"all_bpr": True}),
        *((HetGATArchitecture(), {"variant": v}) for v in "ABC"),
    ]
    req = settings()
    req["model"] = {"$vary": {str(i): dict(architecture=arch.name, scheme=options)
                              for i, (arch, options) in enumerate(variants)}}
    report = validate_conditions(grid(req, "model"), project=project)
    assert report.complete and not report.ok and report.processed == 7
    assert report.failed == (1 if mode == "profile" else 4)
    for check, (arch, options) in zip(report.rows, variants, strict=True):
        expected = model_pipeline.inspect_model(split=split, architecture=arch, scheme=arch.create_scheme(**options))
        assert check.ok == expected.ok and check.status == expected.status
        row = check.to_dict()
        assert row["warnings"] == list(expected.warnings)
        assert row["unverified"] == list(expected.unverified)
        if expected.ok:
            spec = row["condition"]["representation"]["data_spec"]
            assert spec["width"] == expected.data_spec.width
        else:
            assert check.resolved is None
            for error, issue in zip(row["errors"], expected.issues, strict=True):
                assert error["partition"] == issue.partition and error["sample_id"] == issue.sample_id
                assert (error["reason"], error["expected"], error["actual"]) == (
                    issue.reason, issue.expected, issue.actual)
    assert report.summary["warnings"]
    with pytest.raises(ValueError):
        report.require()


def test_preview_conflict_stream_and_mixed_errors(pair, monkeypatch):
    project, _ = pair
    counts = counters(monkeypatch)
    request = settings()
    request["training"]["epochs"] = {"$vary": {"A": 1, "B": 2}}
    result = grid(request, "training.epochs", "training.epochs")
    zero = validate_conditions(result, project=project, limit=0)
    assert not counts and not zero.complete and zero.processed == 0
    prefix = validate_conditions(result, project=project, limit=1)
    assert prefix.preview and not prefix.ok and prefix.processed == prefix.successful == 1
    assert counts == {"SPL-0001": 1, "inspect": 1}
    full = validate_conditions(result, project=project)
    assert full.processed == 1 and not full.complete and full.summary["interrupted"]
    err, = full.summary["errors"]
    assert err["reason"] == "choice_conflict" and err["group_path"] == [["A", "B"]]
    overflow = validate_conditions(reference("fixed"), project=project, limit=50)
    for report in (zero, prefix, full, overflow, replace(prefix, limit=None)):
        with pytest.raises(ValueError):
            report.require()
    stream = iter_condition_checks(result, project=project)
    assert next(stream).case_index == 0
    with pytest.raises(DesignError, match="choice_conflict"):
        next(stream)
    request = settings()
    request["model"] = {"$vary": {
        "A": {"architecture": "edge-v1"},
        "B": {"architecture": "edge-v1", "adapter": "flat-v1"},
        "C": {"architecture": {"$vary": {"edge": "edge-v1"}}},
        "D": {"architecture": "mpnn-v1"},
    }}
    report = validate_conditions(grid(request, "model"), project=project)
    assert report.complete and not report.ok and report.failed == 2 and report.successful == 2
    assert [r.case_index for r in report.rows] == [0, 1, 2, 3]
    assert [e["stage"] for e in report.summary["errors"]] == ["configure", "resolve"]
    assert [e["group_path"] for e in report.summary["errors"]] == [["B"], ["C"]]
    assert report.rows[3].resolved is not None


def test_test_requires_approval_and_never_grants_it(pair, monkeypatch):
    project, _ = pair
    request = settings()
    request["evaluation"] = {"partition": {"$vary": {"A": "test", "B": "val"}}}
    result = grid(request, "evaluation.partition")
    counts = counters(monkeypatch)
    report = validate_conditions(result, project=project)
    assert report.ok and report.requires_test_approval and not report.summary["test_authorized"]
    a, b = report.require()
    assert a.condition_hash != b.condition_hash
    assert a.to_dict()["condition"]["evaluation"]["requires_test_approval"]
    assert counts == {"SPL-0001": 1, "inspect": 1}


def test_equal_settings_and_metadata_only_warnings(pair, monkeypatch):
    project, _ = pair
    request = settings()
    request["model"]["adapter"] = {"$vary": {"custom_label": "flat-v1", "other_label": "AUTO"}}
    request["preprocessing"] = {"$vary": {"default": "standardize", "raw": "identity"}}
    result = grid(request, "model.adapter", "preprocessing")
    counts = counters(monkeypatch)
    report = validate_conditions(result, project=project)
    a, b, c, d = report.require()
    assert a.condition_hash == c.condition_hash != b.condition_hash == d.condition_hash
    assert a.to_dict()["origin"]["choices"] != c.to_dict()["origin"]["choices"]
    assert counts["inspect"] == 1
    original = model_pipeline.inspect_model

    def warn(**kwargs):
        return replace(original(**kwargs), warnings=("technical warning",))

    monkeypatch.setattr(model_pipeline, "inspect_model", warn)
    repeated = validate_conditions(result, project=project)
    assert repeated.summary["warnings"] and not report.summary["warnings"]
    assert [r.condition_hash for r in repeated.require()] == [r.condition_hash for r in report.require()]


def test_mismatched_adapter_and_unexpected_failure(pair, monkeypatch):
    project, _ = pair
    original = model_pipeline.inspect_model

    def corrupt(**kwargs):
        report = original(**kwargs)
        return replace(report, data_spec=replace(report.data_spec, adapter="wrong-v1"))

    monkeypatch.setattr(model_pipeline, "inspect_model", corrupt)
    report = validate_conditions(reference("fixed"), project=project)
    assert not report.ok and report.summary["errors"][0]["field"] == "model.adapter"

    def broken(**kwargs):
        raise RuntimeError("internal failure")

    monkeypatch.setattr(model_pipeline, "inspect_model", broken)
    with pytest.raises(RuntimeError, match="internal failure"):
        validate_conditions(reference("fixed"), project=project)
