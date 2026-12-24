"""Compile admitted runs to a split-scoped, in-memory execution plan."""

from ..core.hashing import canonical_bytes, content_hash
from .configuration import _Configuration
from .identity import operation_key, partition_fingerprint, training_inputs
from .plan_records import ExecutionPlan, PlanOperation, RunBinding, _plan_hash, _PORTS
from .records import DesignError, ValidationReport
from .repetitions import Repetitions, iter_run_specifications
from .validation import _Pass


def _recheck(current, run):
    row = run.condition.to_dict()
    condition = row["condition"]
    representation = condition["representation"]
    # Reapply today's registered contracts to the effective settings, not defaults.
    evaluation = condition["evaluation"].copy()
    evaluation.pop("requires_test_approval")
    raw = dict(data=row["expectations"], training=condition["training"], evaluation=evaluation,
               model=dict(condition["model"], adapter=representation["adapter"]),
               preprocessing=representation["preprocessing"])
    configured = _Configuration(dict(origin=row["origin"], condition=raw)).build().to_dict()
    # Check every previously bound registration field before inspecting a model.
    configured["condition"]["data"] = condition["data"]
    checked = current.bind(configured).to_dict()
    if (canonical_bytes(checked.get("condition")) != canonical_bytes(condition)
            or checked.get("condition_hash") != row["condition_hash"]
            or checked["status"] != row["status"] or checked["unverified"] != row["unverified"]
            or checked.get("requires_test_approval") != row["requires_test_approval"]):
        raise DesignError("plan", "binding_changed", case_index=run.case_index,
                          group_path=run.group_path, issues=checked["errors"],
                          expected=row["condition_hash"], actual=checked.get("condition_hash"))
    return condition


class _Builder:
    def __init__(self, project):
        self.current = _Pass(project)
        self.sources = {}
        self.nodes = {}

    def add(self, scope, kind, parents, params):
        key = operation_key(kind, params)
        # Reuse requires BOTH the computation and the very same registered SPL.
        address = (scope, kind, key)
        deps = tuple(p.node_id for p in parents)
        if address not in self.nodes:
            self.nodes[address] = PlanOperation(
                f"op-{len(self.nodes):06d}", kind, deps, _PORTS[kind][1], scope, key, canonical_bytes(params))
        op = self.nodes[address]
        if op.dependencies != deps:
            raise ValueError(f"Inconsistent dependencies for {kind}")
        return op

    def source(self, condition):
        registration = condition["data"].copy()
        registration.pop("created_at", None)
        split_id = registration["split_id"]
        if split_id not in self.sources:
            scope = content_hash("experiment-source", registration, version=1)
            split, _, _ = self.current.load(split_id)
            fingerprints = {p: partition_fingerprint(getattr(split, p)) for p in ("train", "val")}
            load = self.add(scope, "LoadSplit", (), dict(registration=registration, fingerprints=fingerprints))
            self.sources[split_id] = load, fingerprints
        return self.sources[split_id]

    def compile(self, runs):
        bindings = []
        for run in runs:
            if run.repetition_index == 0:
                c = _recheck(self.current, run)
                load, fingerprints = self.source(c)
                scope = load.source_binding
                rep = c["representation"]
                inspect = self.add(scope, "InspectModel", (load,), dict(
                    source=scope, model=c["model"], adapter=rep["adapter"], data_spec=rep["data_spec"],
                    output_spec=rep["output_spec"], version=c["versions"]["representation"]))
            inputs = training_inputs(c, fingerprints, run.model_seed, run.shuffle_seed)
            # Each independent training owns a pipeline, sampler and optimizer.
            train_key = operation_key("TrainModel", inputs)
            prepare = self.add(scope, "PrepareModel", (load, inspect), dict(
                owner=train_key, representation=rep, batch_size=c["training"]["batch_size"],
                model_seed=str(run.model_seed), shuffle_seed=str(run.shuffle_seed), fit_partition="train"))
            train = self.add(scope, "TrainModel", (prepare,), inputs)
            options = c["evaluation"]
            evaluate = self.add(scope, "EvaluateModel", (load, train), dict(
                training_key=train.computation_key, source=scope, evaluation=options,
                partition_fingerprint=fingerprints.get(options["partition"]),
                procedure="evaluate-v1", metrics=["flow_errors-v1", "aggregate_errors-v1", "physical_metrics-v1"],
                output_spec=rep["output_spec"], version=c["versions"]["evaluation"]))
            bindings.append(RunBinding(run, load.node_id, inspect.node_id, prepare.node_id,
                                       train.node_id, evaluate.node_id))
        ops, links = tuple(self.nodes.values()), tuple(bindings)
        return ExecutionPlan(ops, links, _plan_hash(ops, links))


def build_plan(report: ValidationReport, *, repetitions: Repetitions, project) -> ExecutionPlan:
    """Reconfirm metadata only. Physical checks and test permission remain mandatory."""
    runs = iter_run_specifications(report, repetitions=repetitions)
    return _Builder(project).compile(runs)
