"""Plan only on disposable SPLs. Never prepare, train or read physical samples."""

from collections import Counter
from dataclasses import FrozenInstanceError, replace
import json
import subprocess
import sys

import pytest

from test_experiment_validation import (
    DatasetView, SplitService, SplitSpec, Trainer, counters, foreign, grid, h5py, model_pipeline,
    pair, reference, settings, tree,
)
from transport_equilibrium.core.hashing import canonical_bytes, content_hash
from transport_equilibrium.experiments import (
    DesignError, ExecutionPlan, Repetitions, build_plan, compile_design, validate_conditions,
)


THREE = Repetitions(count=3, parent_seed=42)
ONE = Repetitions(pairs=[(0, 2**64-1)])
COUNTS = dict(LoadSplit=2, InspectModel=10, PrepareModel=60, TrainModel=60, EvaluateModel=60)


def nodes(plan, kind):
    return [op for op in plan.operations if op.kind == kind]


def test_nested_metadata_only_reuse_and_order(pair, monkeypatch):
    project, _ = pair
    result = reference("nested")
    report = validate_conditions(result, project=project)
    before = tree(project)
    visits = Counter()
    original = DatasetView.iter_metadata

    def watch(self, **kwargs):
        visits[self.partition] += 1
        return original(self, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("execution or physical access during planning")

    for owner, names in ((DatasetView, ("iter_samples", "iter_batches", "read_positions", "__getitem__", "load_sample")),
                         (h5py.h5f, ("open",)), (model_pipeline, ("prepare_model",)), (Trainer, ("fit",))):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    monkeypatch.setattr(DatasetView, "iter_metadata", watch)
    counts = counters(monkeypatch)
    plan = build_plan(report, project=project, repetitions=THREE)
    assert isinstance(plan, ExecutionPlan)
    plan.validate()
    assert counts == {"SPL-0001": 1, "SPL-0002": 1, "inspect": 10}
    assert visits == {"train": 12, "val": 12, "test": 10}
    assert plan.summary["counts"] == COUNTS and len(plan.operations) == 192
    assert len(plan.bindings) == len({b.train_id for b in plan.bindings}) == 60
    assert len({op.computation_key for op in nodes(plan, "TrainModel")}) == 60
    for i, binding in enumerate(plan.bindings):
        assert (binding.case_index, binding.repetition_index) == divmod(i, 3)
        assert binding.condition == report.rows[i // 3].resolved
        assert binding.condition.status == "UNVERIFIED" and not binding.run.test_authorized
    assert tree(project) == before
    assert build_plan(report, project=project, repetitions=THREE) == plan
    design = result.to_dict()
    design["design"]["combinations"]["Groups"] = dict(Left="@C6", Right="@C6")
    design["design"]["result"] = "@Groups"
    doubled = validate_conditions(compile_design(**design), project=project)
    twice = build_plan(doubled, project=project, repetitions=THREE)
    assert twice.summary["counts"] == COUNTS and twice.summary["unique_runs"] == 60
    assert len(twice.bindings) == 120 and twice.operations == plan.operations
    assert twice.plan_hash != plan.plan_hash
    for a, b in zip(twice.bindings[:60], twice.bindings[60:], strict=True):
        assert a.group_path != b.group_path and a.run_hash == b.run_hash
        assert (a.train_id, a.evaluate_id) == (b.train_id, b.evaluate_id)
    assert tree(project) == before


def test_distinct_evaluations_share_only_training(pair):
    project, _ = pair
    request = settings()
    request["evaluation"] = {"$vary": {
        "A": {"partition": "val"}, "B": {"partition": "test"}, "C": {"partition": "train"},
        "D": {"partition": "val", "balance_atol": .25}, "E": {"partition": "val", "batch_size": 9}}}
    report = validate_conditions(grid(request, "evaluation"), project=project)
    plan = build_plan(report, project=project, repetitions=ONE)
    assert plan.summary["counts"] == dict(LoadSplit=1, InspectModel=1, PrepareModel=1,
                                          TrainModel=1, EvaluateModel=5)
    assert plan.summary["requires_test_approval"] and not plan.summary["test_authorized"]
    evals = nodes(plan, "EvaluateModel")
    assert len({op.planning_key for op in evals}) == 5
    assert all(op.computation_key is None for op in evals)
    assert [op.requires_test_approval for op in evals] == [False, True, False, False, False]
    assert evals[1].parameters["partition_fingerprint"] is None
    train, = nodes(plan, "TrainModel")
    assert train.parameters["shuffle_seed"] == "18446744073709551615"
    assert not {"source", "test", "evaluation", "split_id"}.intersection(train.parameters)
    assert all(b.train_id == train.node_id for b in plan.bindings)


def test_different_publications_identical_train_val(pair):
    project, first = pair
    spec = SplitSpec("same rows, new SPL", first.dataset_id, "random_problem", 42,
                     counts=dict(train=4, val=2, test=2))
    preview = project.splits.preview(spec)
    assert preview.partitions == first.preview.partitions
    second = project.splits.publish(preview, audit=project.splits.audit(preview), request_key="same-rows")
    assert second.split_id != first.split_id
    request = settings()
    request["data"]["split_id"] = {"$vary": {"A": str(first.split_id), "B": str(second.split_id)}}
    report = validate_conditions(grid(request, "data.split_id"), project=project)
    plan = build_plan(report, project=project, repetitions=ONE)
    a, b = nodes(plan, "TrainModel")
    assert a.computation_key == b.computation_key and a.source_binding != b.source_binding
    for kind in COUNTS:
        left, right = nodes(plan, kind)
        assert left.node_id != right.node_id and left.source_binding != right.source_binding


def test_repetition_equivalence_and_integrity(pair):
    project, _ = pair
    report = validate_conditions(reference("decoder"), project=project)
    plan = build_plan(report, project=project, repetitions=THREE)
    explicit = build_plan(report, project=project, repetitions=Repetitions(pairs=THREE.pairs))
    assert explicit.operations == plan.operations
    assert [b.run_hash for b in explicit.bindings] == [b.run_hash for b in plan.bindings]
    assert len({op.computation_key for op in nodes(plan, "TrainModel")}) == 6
    doc = plan.to_dict()
    doc.pop("summary")
    assert doc.pop("plan_hash") == content_hash("experiment-plan", doc, version=1)
    assert "created_at" not in json.dumps(doc)
    canonical_bytes(plan.to_dict())
    doc["conditions"][0].clear()
    plan.operations[0].parameters.clear()
    plan.summary["counts"].clear()
    assert plan.to_dict()["conditions"][0] and plan.operations[0].parameters and plan.summary["counts"]
    with pytest.raises(FrozenInstanceError):
        plan.plan_hash = ""
    a, b, c, *rest = plan.operations
    for op in (replace(b, dependencies=(b.node_id,)), replace(b, dependencies=(c.node_id,)),
               replace(b, dependencies=("missing",)), replace(b, expected_output="Split"),
               replace(b, node_id=a.node_id), replace(b, version=2), replace(b, planning_key="0"*64),
               replace(b, _parameters=b"{}")):
        with pytest.raises(ValueError):
            replace(plan, operations=(a, op, c, *rest))
    with pytest.raises(ValueError):
        replace(plan, bindings=(replace(plan.bindings[0], train_id=a.node_id), *plan.bindings[1:]))
    with pytest.raises(ValueError):
        replace(plan, bindings=plan.bindings[:-1])
    with pytest.raises(ValueError):
        replace(plan, plan_hash="x")


def test_reject_foreign_project_preview_invalid_report_and_version(pair, foreign, monkeypatch):
    project, _ = pair
    other, _ = foreign
    report = validate_conditions(reference("fixed"), project=project)
    preview = validate_conditions(reference("fixed"), project=project, limit=1)
    failed = validate_conditions(compile_design(condition={}), project=project)
    for rejected in (preview, replace(preview, limit=None), failed):
        with pytest.raises(ValueError, match="complete, successful"):
            build_plan(rejected, project=None, repetitions=ONE)
    with pytest.raises(DesignError, match="binding_changed"):
        build_plan(report, project=other, repetitions=ONE)
    original = model_pipeline.inspect_model

    def incompatible(**kwargs):
        checked = original(**kwargs)
        return replace(checked, data_spec=replace(checked.data_spec, version=2))

    monkeypatch.setattr(model_pipeline, "inspect_model", incompatible)
    with pytest.raises(DesignError, match="binding_changed"):
        build_plan(report, project=project, repetitions=ONE)


def test_registration_change_blocks_before_inspection(pair, monkeypatch):
    project, split = pair
    report = validate_conditions(reference("fixed"), project=project)
    changed = replace(split, registration=replace(split.registration, manifest_sha256="0"*64))
    monkeypatch.setattr(SplitService, "load", lambda self, oid: changed)
    monkeypatch.setattr(model_pipeline, "inspect_model", lambda **kw: pytest.fail("stale registration"))
    with pytest.raises(DesignError, match="data.manifest_sha256") as error:
        build_plan(report, project=project, repetitions=ONE)
    assert error.value.case_index == 0


def test_clean_import_and_no_model_backend_during_planning(pair):
    project, _ = pair
    script = """
import sys
from transport_equilibrium import Project
from transport_equilibrium.experiments import Repetitions, build_plan, compile_design, validate_conditions
heavy = {'numpy', 'torch', 'h5py'}
assert not heavy.intersection(sys.modules)
project = Project.open(sys.argv[1])
design = compile_design(condition=dict(data=dict(split_id='SPL-0001'),
    model=dict(architecture='flat-mlp-v1'), training=dict(epochs=1)))
report = validate_conditions(design, project=project)
# Split.load validates the Dataset NPY index. Only the storage dependency is allowed.
baseline = heavy.intersection(sys.modules)
assert baseline <= {'numpy'}, baseline
plan = build_plan(report, repetitions=Repetitions(count=2, parent_seed=42), project=project)
assert len(plan.bindings) == 2
assert heavy.intersection(sys.modules) == baseline, heavy.intersection(sys.modules)
"""
    proc = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(project.context.paths.project_root)],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
