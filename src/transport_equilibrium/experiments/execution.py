"""Sequential in-memory execution. Only the current training owns a live model."""

from collections import defaultdict
from dataclasses import asdict
from math import isclose

from ..evaluation import EvaluationReport, evaluate
from ..evaluation.evaluate import _identity
from ..pipelines import bundle, model_pipeline
from ..pipelines.inference import encode
from ..training import LossWeights, Trainer
from .configuration import _ARCHITECTURES
from .execution_records import ExecutionResult, OperationResult, RunResult
from .identity import evaluation_hash, evaluation_key
from .plan_records import ExecutionPlan
from .planning import _Builder


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _preflight(plan, project):
    if type(plan) is not ExecutionPlan:
        raise TypeError("Expected an ExecutionPlan from build_plan")
    plan.validate()
    builder = _Builder(project)
    fresh = builder.compile(b.run for b in plan.bindings)
    _check(fresh == plan, "Stale plan, SPL metadata or operation contract")
    return {load.node_id: builder.current.splits[split_id][0]
            for split_id, (load, _) in builder.sources.items()}


def _prepare(split, params):
    model = params["model"]
    rep = params["representation"]
    arch = _ARCHITECTURES[model["architecture"]]()
    options = model["scheme"].copy()
    if "hidden_dims" in options:
        options["hidden_dims"] = tuple(options["hidden_dims"])
    scheme = arch.create_scheme(**options)
    batch_size = params["training"]["batch_size"]
    seed, shuffle = int(params["model_seed"]), int(params["shuffle_seed"])
    pipeline = model_pipeline.prepare_model(
        split=split, architecture=arch, scheme=scheme, batch_size=batch_size,
        seed=seed, shuffle_seed=shuffle, preprocessing=rep["preprocessing"])
    data = pipeline.data
    _check(data.split is split and pipeline.architecture is arch and pipeline.scheme == scheme
           and encode(asdict(scheme)) == encode(model["scheme"])
           and data.adapter.name == rep["adapter"] and encode(asdict(data.spec)) == encode(rep["data_spec"])
           and data.transform.mode == rep["preprocessing"], "Prepared representation mismatch")
    _check(type(pipeline.seed) is int and pipeline.seed == seed
           and encode(asdict(data.sampler)) == encode(dict(batch_size=batch_size, seed=shuffle)),
           "Prepared seed or sampler mismatch")
    return pipeline


def _train(op, pipeline, params):
    config = params["training"]
    trainer = Trainer(epochs=config["epochs"], learning_rate=config["learning_rate"],
                      weights=LossWeights(**config["loss"]))
    fit = trainer.fit(pipeline)
    predictor = fit.predictor
    split = pipeline.data.split
    # Reuse the same source, tensor, ordered history and earliest-minimum checks as EVAL and bundle.
    meta = _identity(predictor, split, "val")
    bundle.records(meta)
    _check(meta["architecture"] == params["model"]["architecture"]
           and encode(meta["scheme"]) == encode(params["model"]["scheme"])
           and encode(meta["data_spec"]) == encode(params["representation"]["data_spec"])
           and encode(meta["transform"]) == encode(asdict(pipeline.data.transform))
           and meta["model_seed"] == int(params["model_seed"])
           and encode(meta["sampler"]) == encode(asdict(pipeline.data.sampler))
           and encode(meta["training"]) == encode(asdict(trainer))
           and all(meta[k] == config[k] for k in ("optimizer", "order", "selection", "stopping")),
           "Training configuration mismatch")
    _check(type(fit.history) is tuple and type(fit.best_epoch) is int
           and fit.best_epoch == meta["best_epoch"]
           and encode([asdict(h) for h in fit.history]) == encode(meta["history"])
           and all(h.train.count == len(split.train) and h.val.count == len(split.val) for h in fit.history),
           "Training history or best epoch mismatch")
    result = OperationResult(op, "SUCCEEDED", model_hash=predictor.model_hash,
                             weights_sha256=meta["weights_sha256"], history=fit.history,
                             best_epoch=fit.best_epoch, result_hash=predictor.model_hash)
    return predictor, result


def _evaluate(op, split, predictor, training):
    params = op.parameters
    options = params["evaluation"].copy()
    part = options["partition"]
    _check(part in ("train", "val") and options.pop("requires_test_approval") is False,
           "Evaluation requires separate approval")
    _check(predictor.model_hash == training.model_hash, "Changed predictor")
    report = evaluate(predictor, split, **options)
    _check(type(report) is EvaluationReport, "Expected EvaluationReport")
    doc = report.to_dict()
    meta = _identity(predictor, split, part)
    _check(doc["model_hash"] == training.model_hash == predictor.model_hash
           and doc["source"] == meta["source"] and doc["architecture"] == meta["architecture"]
           and doc["best_epoch"] == training.best_epoch and doc["version"] == params["version"]
           and encode({k: doc[k] for k in options}) == encode(options), "Evaluation identity mismatch")
    view = getattr(split, part)
    _check([s["sample_id"] for s in doc["samples"]] == [str(i) for i in view.sample_ids],
           "Incomplete or reordered evaluation")
    if part == "val":
        _check(isclose(doc["summary"]["mae_smp"], training.history[training.best_epoch].val.mae_smp,
                       rel_tol=1e-10, abs_tol=1e-9), "Validation MAE mismatch")
    return OperationResult(op, "SUCCEEDED", model_hash=training.model_hash, report=report,
                           evaluation_key=evaluation_key(params, training.model_hash),
                           result_hash=evaluation_hash(doc))


def _failed(op, exc):
    return OperationResult(op, "FAILED", error=f"{type(exc).__name__}: {exc}")


def _group(split, prepare, train, evaluations, results):
    # A function scope keeps pipelines, predictors and failed tracebacks out of the next group.
    allowed = []
    for op in evaluations:
        if op.requires_test_approval:
            results[op.node_id] = OperationResult(op, "WAITING_APPROVAL")
        else:
            allowed.append(op)
    if not allowed:
        for op in (prepare, train):
            results[op.node_id] = OperationResult(op, "WAITING_APPROVAL")
        return

    params = train.parameters
    try:
        pipeline = _prepare(split, params)
        results[prepare.node_id] = OperationResult(prepare, "SUCCEEDED")
    except Exception as exc:
        results[prepare.node_id] = _failed(prepare, exc)
        results[train.node_id] = OperationResult(train, "BLOCKED", blocked_by=prepare.node_id)
    else:
        try:
            predictor, results[train.node_id] = _train(train, pipeline, params)
        except Exception as exc:
            results[train.node_id] = _failed(train, exc)
    training = results[train.node_id]
    for op in allowed:
        if training.status != "SUCCEEDED":
            results[op.node_id] = OperationResult(op, "BLOCKED", blocked_by=train.node_id)
            continue
        try:
            results[op.node_id] = _evaluate(op, split, predictor, training)
        except Exception as exc:
            results[op.node_id] = _failed(op, exc)


def execute_plan(plan: ExecutionPlan, *, project) -> ExecutionResult:
    """Execute train/val only. No weights are retained for saving or resumption."""
    splits = _preflight(plan, project)
    nodes = {op.node_id: op for op in plan.operations}
    results = {}
    consumers = defaultdict(list)
    for op in plan.operations:
        if op.kind in ("LoadSplit", "InspectModel"):
            results[op.node_id] = OperationResult(op, "SUCCEEDED")
        elif op.kind == "EvaluateModel":
            consumers[op.dependencies[1]].append(op)
    for train in plan.operations:
        if train.kind == "TrainModel":
            prepare = nodes[train.dependencies[0]]
            _group(splits[prepare.dependencies[0]], prepare, train, consumers[train.node_id], results)
    bindings = tuple(RunResult(b, results[b.prepare_id], results[b.train_id], results[b.evaluate_id])
                     for b in plan.bindings)
    return ExecutionResult(plan.plan_hash, tuple(results[key] for key in nodes), bindings)
