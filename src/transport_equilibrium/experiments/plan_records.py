"""Fixed, topologically ordered experiment operations. No execution state."""

from collections import Counter
from dataclasses import dataclass
import json

from ..core.hashing import content_hash
from .identity import operation_key
from .records import RunSpecification


# Dependency order defines the input ports. No forward reference is legal.
_PORTS = {
    "LoadSplit": ((), "Split"),
    "InspectModel": (("LoadSplit",), "CompatibilityReport"),
    "PrepareModel": (("LoadSplit", "InspectModel"), "ModelPipeline"),
    "TrainModel": (("PrepareModel",), "TrainingResult"),
    "EvaluateModel": (("LoadSplit", "TrainModel"), "EvaluationReport"),
}


@dataclass(frozen=True, slots=True)
class PlanOperation:
    node_id: str
    kind: str
    dependencies: tuple[str, ...]
    expected_output: str
    source_binding: str
    planning_key: str
    _parameters: bytes
    version: int = 1

    @property
    def parameters(self):
        return json.loads(self._parameters)

    @property
    def computation_key(self):
        # The final evaluation key requires the actual model_hash.
        return None if self.kind == "EvaluateModel" else self.planning_key

    @property
    def requires_test_approval(self):
        return self.kind == "EvaluateModel" and self.parameters["evaluation"]["partition"] == "test"

    def to_dict(self):
        return dict(node_id=self.node_id, kind=self.kind, version=self.version,
                    dependencies=list(self.dependencies), expected_output=self.expected_output,
                    source_binding=self.source_binding, planning_key=self.planning_key,
                    computation_key=self.computation_key, result_hash=None, parameters=self.parameters,
                    requires_test_approval=self.requires_test_approval)


@dataclass(frozen=True, slots=True)
class RunBinding:
    run: RunSpecification
    load_id: str
    inspect_id: str
    prepare_id: str
    train_id: str
    evaluate_id: str

    @property
    def case_index(self):
        return self.run.case_index

    @property
    def repetition_index(self):
        return self.run.repetition_index

    @property
    def group_path(self):
        return self.run.group_path

    @property
    def run_hash(self):
        return self.run.run_hash

    @property
    def condition(self):
        return self.run.condition

    def to_dict(self):
        return dict(run=self.run.to_dict(), load_id=self.load_id, inspect_id=self.inspect_id,
                    prepare_id=self.prepare_id, train_id=self.train_id, evaluate_id=self.evaluate_id)


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    operations: tuple[PlanOperation, ...]
    bindings: tuple[RunBinding, ...]
    plan_hash: str
    version: int = 1

    @property
    def summary(self):
        counts = Counter(op.kind for op in self.operations)
        return dict(operations=len(self.operations), bindings=len(self.bindings),
                    unique_runs=len({b.run_hash for b in self.bindings}),
                    counts={kind: counts[kind] for kind in _PORTS},
                    requires_test_approval=any(op.requires_test_approval for op in self.operations),
                    test_authorized=False)

    def to_dict(self):
        return dict(_payload(self.operations, self.bindings), summary=self.summary, plan_hash=self.plan_hash)

    def __post_init__(self):
        self.validate()

    def validate(self):
        if (type(self.version) is not int or self.version != 1 or not self.bindings
                or type(self.operations) is not tuple or type(self.bindings) is not tuple):
            raise ValueError("Invalid execution plan")
        seen = {}
        for op in self.operations:
            if (type(op) is not PlanOperation or op.kind not in _PORTS or op.node_id in seen
                    or type(op.version) is not int or op.version != 1
                    or type(op.dependencies) is not tuple or type(op._parameters) is not bytes):
                raise ValueError("Invalid operation or duplicate node")
            if op.planning_key != operation_key(op.kind, op.parameters):
                raise ValueError("Changed operation parameters or key")
            inputs, output = _PORTS[op.kind]
            if op.expected_output != output or len(inputs) != len(op.dependencies):
                raise ValueError("Invalid operation ports")
            for ref, kind in zip(op.dependencies, inputs):
                parent = seen.get(ref)
                if parent is None or parent.kind != kind or parent.source_binding != op.source_binding:
                    raise ValueError("Missing, cyclic, foreign or mistyped dependency")
            seen[op.node_id] = op

        used = set()
        case, repetition = -1, 0
        current = None
        for b in self.bindings:
            if type(b) is not RunBinding or type(b.run) is not RunSpecification:
                raise ValueError("Invalid binding")
            if b.repetition_index == 0:
                case, repetition, current = case + 1, 0, b.condition
            if (b.case_index, b.repetition_index) != (case, repetition) or b.condition is not current:
                raise ValueError("Inconsistent case or repetition order")
            repetition += 1
            chain = (b.load_id, b.inspect_id, b.prepare_id, b.train_id, b.evaluate_id)
            for ref, kind in zip(chain, _PORTS, strict=True):
                if ref not in seen or seen[ref].kind != kind:
                    raise ValueError("Wrong binding port")
            if (seen[b.prepare_id].dependencies != (b.load_id, b.inspect_id)
                    or seen[b.train_id].dependencies != (b.prepare_id,)
                    or seen[b.evaluate_id].dependencies != (b.load_id, b.train_id)
                    or seen[b.inspect_id].dependencies != (b.load_id,)
                    or seen[b.evaluate_id].requires_test_approval != b.run.requires_test_approval):
                raise ValueError("Inconsistent run binding")
            used.update(chain)
        if used != seen.keys() or self.plan_hash != _plan_hash(self.operations, self.bindings):
            raise ValueError("Unreferenced operation or changed plan hash")


def _payload(operations, bindings):
    # Store each original case once. Its case_index is the reference in each run.
    conditions, links = [], []
    for binding in bindings:
        link = binding.to_dict()
        row = link["run"].pop("condition")
        if binding.repetition_index == 0:
            row["condition"]["data"].pop("created_at", None)
            conditions.append(row)
        link["run"]["condition_hash"] = row["condition_hash"]
        links.append(link)
    return dict(version=1, operations=[op.to_dict() for op in operations],
                conditions=conditions, bindings=links)


def _plan_hash(operations, bindings):
    return content_hash("experiment-plan", _payload(operations, bindings), version=1)
