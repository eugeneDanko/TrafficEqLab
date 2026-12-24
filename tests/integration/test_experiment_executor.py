"""Real, short CPU fits against temporary publications. No saved weights."""

from dataclasses import FrozenInstanceError, replace
import gc
import json
import weakref

import pytest

torch = pytest.importorskip("torch")

from test_experiment_validation import (
    DatasetView, SplitService, SplitSpec, Trainer, foreign, grid, model_pipeline, pair, settings, tree,
)
from transport_equilibrium.core.hashing import canonical_bytes
from transport_equilibrium.evaluation import evaluate
from transport_equilibrium.experiments import (
    DesignError, ExecutionResult, Repetitions, build_plan, compile_design, execute_plan, execution,
    validate_conditions,
)
from transport_equilibrium.experiments.identity import evaluation_hash, evaluation_key
from transport_equilibrium.models import HetGATArchitecture, MLPArchitecture
from transport_equilibrium.training import LossWeights


MAX = 2**64 - 1
ONE = Repetitions(pairs=[(MAX, MAX)])
TWO = Repetitions(pairs=[(17, 7), (31, 7)])


def make(project, request=None, *axes, repeats=ONE):
    request = request or settings()
    request["training"]["epochs"] = 1
    design = grid(request, *axes) if axes else compile_design(condition=request)
    return planned(project, design, repeats)


def planned(project, design, repetitions):
    report = validate_conditions(design, project=project)
    assert report.ok, report.summary
    return build_plan(report, project=project, repetitions=repetitions)


def errors(result):
    return [op.error for op in result.operations if op.error]


def no_test(monkeypatch):
    for name in ("iter_batches", "read_positions", "__getitem__", "iter_samples", "load_sample"):
        method = getattr(DatasetView, name)

        def guard(self, *args, _method=method, **kwargs):
            if self.partition == "test":
                pytest.fail("physical access to test")
            return _method(self, *args, **kwargs)

        monkeypatch.setattr(DatasetView, name, guard)


@pytest.mark.parametrize("decoder", [None, "mlp", "kan"])
def test_direct_equivalence_and_export(pair, monkeypatch, decoder):
    project, split = pair
    before = tree(project)
    no_test(monkeypatch)
    arch = MLPArchitecture() if decoder is None else HetGATArchitecture()
    fields = {} if decoder is None else dict(variant="C", order="VR", hidden_dim=8, decoder=decoder)
    request = settings()
    request["model"] = dict(architecture=arch.name, scheme=fields)
    weights = dict(flow=1., load=2., balance=.1)
    request["training"] = dict(epochs=2, learning_rate=.002, loss=weights, batch_size=3)
    options = dict(partition="val", batch_size=1, balance_atol=1.e-6, balance_rtol=1.e-4)
    request["evaluation"] = options
    plan = planned(project, compile_design(condition=request), ONE)
    pipeline = model_pipeline.prepare_model(split=split, architecture=arch, scheme=arch.create_scheme(**fields),
                                            seed=MAX, shuffle_seed=MAX, batch_size=3)
    direct = Trainer(epochs=2, learning_rate=.002, weights=LossWeights(**weights)).fit(pipeline)
    report = evaluate(direct.predictor, split, **options)
    result = execute_plan(plan, project=project)
    assert isinstance(result, ExecutionResult) and result.ok, errors(result)
    assert result.plan_hash == plan.plan_hash and result.summary["statuses"] == {"SUCCEEDED": 5}
    run, = result.bindings
    assert run.status == "SUCCEEDED" and run.binding is plan.bindings[0]
    assert run.model_hash == direct.predictor.model_hash == run.training.result_hash
    assert run.training.weights_sha256 == direct.predictor.metadata["weights_sha256"]
    assert run.history == direct.history and run.best_epoch == direct.best_epoch
    assert run.report.summary["mae_smp"] == report.summary["mae_smp"]
    assert run.evaluation.result_hash == evaluation_hash(report.to_dict())
    assert run.evaluation.computation_key == evaluation_key(run.evaluation.operation.parameters, run.model_hash)
    assert run.evaluation.computation_key != run.evaluation.operation.planning_key
    doc = json.loads(canonical_bytes(result.to_dict()))
    assert doc["bindings"][0]["run"]["shuffle_seed"] == doc["bindings"][0]["run"]["model_seed"] == str(MAX)
    assert doc["operations"][-1]["report"]["seconds"] and not doc["summary"]["resumable"]
    doc["operations"][-1]["report"]["samples"].clear()
    result.to_dict()["operations"][-2]["history"].clear()
    assert len(run.report.samples) == 2 and len(run.history) == 2
    with pytest.raises(FrozenInstanceError):
        run.training.best_epoch = -1
    assert tree(project) == before
    if decoder is None:
        again, = execute_plan(plan, project=project).bindings
        assert again.model_hash == run.model_hash and again.history == run.history
        assert again.evaluation.result_hash == run.evaluation.result_hash


def test_shared_results_mixed_evaluations_and_release(pair, monkeypatch):
    project, _ = pair
    request = settings()
    request["evaluation"] = {"$vary": {
        "A": {"partition": "test"}, "B": {"partition": "train"}, "C": {"partition": "val"},
        "D": {"partition": "val", "batch_size": 1}, "E": {"partition": "val"}}}
    plan = make(project, request, "evaluation", repeats=TWO)
    no_test(monkeypatch)
    old_fit = Trainer.fit
    old_prepare = model_pipeline.prepare_model
    seen, refs, tracked = [], [], set()

    def track(value):
        # The frozen pipeline, data module and predictor have slots without __weakref__.
        assert gc.is_tracked(value)
        tracked.add((type(value), id(value)))

    def released():
        gc.collect()
        assert all(ref() is None for ref in refs)
        assert not any((type(obj), id(obj)) in tracked for obj in gc.get_objects())

    def track_prepare(**kwargs):
        released()
        pipeline = old_prepare(**kwargs)
        track(pipeline)
        track(pipeline.data)
        return pipeline

    def track_fit(self, pipeline):
        fit = old_fit(self, pipeline)
        track(fit.predictor)
        refs.append(weakref.ref(fit.predictor.model))
        seen.append(pipeline.seed)
        return fit

    monkeypatch.setattr(model_pipeline, "prepare_model", track_prepare)
    monkeypatch.setattr(Trainer, "fit", track_fit)
    result = execute_plan(plan, project=project)
    assert seen == [17, 31] and not result.ok and not errors(result), errors(result)
    assert result.summary["run_statuses"] == {"WAITING_APPROVAL": 2, "SUCCEEDED": 8}
    assert [r.binding for r in result.bindings] == list(plan.bindings)
    for index in range(2):
        test, train, val, other, alias = result.bindings[index::2]
        assert test.report is test.evaluation.result_hash is test.evaluation.computation_key is None
        assert test.status == "WAITING_APPROVAL"
        assert test.training is train.training is val.training is other.training is alias.training
        assert train.history is val.history and val.report is alias.report
        assert val.evaluation is alias.evaluation and val.binding.group_path != alias.binding.group_path
        assert len({r.evaluation.computation_key for r in (train, val, other)}) == 3
        assert len(train.report.samples) == 4 and len(val.report.samples) == 2
    released()


def test_test_only_and_stale_sources(pair, foreign, monkeypatch):
    project, _ = pair
    request = settings()
    request["evaluation"] = {"partition": "test"}
    waiting = make(project, request)
    request = settings()
    request["data"]["split_id"] = {"$vary": {"A": "SPL-0001", "B": "SPL-0002"}}
    plan = make(project, request, "data.split_id")

    def forbidden(*args, **kwargs):
        pytest.fail("physical access before successful preflight or for test-only training")

    for name in ("iter_batches", "read_positions", "__getitem__", "iter_samples", "load_sample"):
        monkeypatch.setattr(DatasetView, name, forbidden)
    monkeypatch.setattr(model_pipeline, "prepare_model", forbidden)
    monkeypatch.setattr(Trainer, "fit", forbidden)
    monkeypatch.setattr(execution, "evaluate", forbidden)
    result = execute_plan(waiting, project=project)
    assert not result.ok and not errors(result)
    run, = result.bindings
    assert run.history is run.best_epoch is run.report is run.model_hash is None
    assert [op.status for op in result.operations] == ["SUCCEEDED"]*2 + ["WAITING_APPROVAL"]*3
    with pytest.raises(DesignError):
        execute_plan(plan, project=foreign[0])
    original = SplitService.load

    def stale(self, oid):
        split = original(self, oid)
        if str(oid) == "SPL-0002":
            return replace(split, registration=replace(split.registration, audit_hash="0"*64))
        return split

    with monkeypatch.context() as patch:
        patch.setattr(SplitService, "load", stale)
        with pytest.raises(DesignError):
            execute_plan(plan, project=project)
    from transport_equilibrium.experiments import planning
    fingerprint = planning.partition_fingerprint

    def changed(view):
        return "b"*64 if view.partition == "val" and str(view.split_id) == "SPL-0002" else fingerprint(view)

    monkeypatch.setattr(planning, "partition_fingerprint", changed)
    with pytest.raises(ValueError, match="Stale"):
        execute_plan(plan, project=project)


def test_separate_publications_require_two_fits(pair, monkeypatch):
    project, first = pair
    spec = SplitSpec("executor twin", first.dataset_id, "random_problem", 42, counts=dict(train=4, val=2, test=2))
    preview = project.splits.preview(spec)
    second = project.splits.publish(preview, audit=project.splits.audit(preview), request_key="executor-twin")
    request = settings()
    request["data"]["split_id"] = {"$vary": {"A": str(first.split_id), "B": str(second.split_id)}}
    plan = make(project, request, "data.split_id")
    old_fit, seen = Trainer.fit, []

    def track(self, pipeline):
        seen.append(pipeline.data.split.split_id)
        return old_fit(self, pipeline)

    monkeypatch.setattr(Trainer, "fit", track)
    result = execute_plan(plan, project=project)
    assert result.ok, errors(result)
    a, b = result.bindings
    assert seen == [first.split_id, second.split_id]
    assert a.training.computation_key == b.training.computation_key and a.training is not b.training
    assert a.model_hash != b.model_hash and a.report is not b.report


@pytest.mark.parametrize("stage", ["prepare", "train", "history", "weights", "evaluate", "coverage"])
def test_failed_operation_does_not_cancel_next_fit(pair, monkeypatch, stage):
    project, _ = pair
    plan = make(project, repeats=TWO)
    prepare, fit, score = model_pipeline.prepare_model, Trainer.fit, execution.evaluate

    def change_prepare(**kwargs):
        pipeline = prepare(**kwargs)
        return replace(pipeline, seed=3) if stage == "prepare" and pipeline.seed == 17 else pipeline

    def change_fit(self, pipeline):
        if pipeline.seed == 17 and stage == "train":
            raise RuntimeError("controlled failure")
        trained = fit(self, pipeline)
        if pipeline.seed == 17:
            if stage == "history":
                return replace(trained, history=())
            if stage == "weights":
                with torch.no_grad():
                    next(trained.predictor.model.parameters()).add_(1.)
        return trained

    def change_score(predictor, split, **kwargs):
        if predictor.metadata["model_seed"] == 17:
            if stage == "evaluate":
                raise ValueError("bad evaluation")
            if stage == "coverage":
                doc = score(predictor, split, **kwargs).to_dict()
                doc["samples"].pop()
                return execution.EvaluationReport(canonical_bytes(doc))
        return score(predictor, split, **kwargs)

    monkeypatch.setattr(model_pipeline, "prepare_model", change_prepare)
    monkeypatch.setattr(Trainer, "fit", change_fit)
    monkeypatch.setattr(execution, "evaluate", change_score)
    result = execute_plan(plan, project=project)
    bad, good = result.bindings
    assert not result.ok and good.status == "SUCCEEDED" and good.report
    error, = errors(result)
    assert type(error) is str and error
    assert bad.report is bad.evaluation.result_hash is None
    if stage == "prepare":
        assert bad.preparation.status == "FAILED" and bad.training.status == "BLOCKED"
        assert bad.training.blocked_by == bad.preparation.node_id
    elif stage in ("train", "weights", "history"):
        assert bad.training.status == "FAILED" and bad.history is bad.model_hash is None
    else:
        assert bad.training.status == "SUCCEEDED" and bad.evaluation.status == "FAILED"
    if bad.training.status != "SUCCEEDED":
        assert bad.evaluation.status == "BLOCKED" and bad.evaluation.blocked_by == bad.training.node_id


def test_independent_sibling_evaluation_and_interrupts(pair, monkeypatch):
    project, _ = pair
    request = settings()
    request["evaluation"] = {"partition": {"$vary": {"A": "train", "B": "val"}}}
    plan = make(project, request, "evaluation.partition")
    score = execution.evaluate

    def reject_train(predictor, split, **kwargs):
        if kwargs["partition"] == "train":
            raise RuntimeError("train diagnostics unavailable")
        return score(predictor, split, **kwargs)

    monkeypatch.setattr(execution, "evaluate", reject_train)
    result = execute_plan(plan, project=project)
    bad, good = result.bindings
    assert bad.status == "FAILED" and good.status == "SUCCEEDED" and bad.training is good.training
    for exc in (KeyboardInterrupt, SystemExit):
        def stop(*args, **kwargs):
            raise exc()

        monkeypatch.setattr(model_pipeline, "prepare_model", stop)
        with pytest.raises(exc):
            execute_plan(plan, project=project)
