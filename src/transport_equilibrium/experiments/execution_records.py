"""Immutable references to shared results, without a live pipeline or model."""

from collections import Counter
from dataclasses import asdict, dataclass

from ..evaluation import EvaluationReport
from ..training.trainer import Epoch
from .plan_records import PlanOperation, RunBinding


@dataclass(frozen=True, slots=True)
class OperationResult:
    operation: PlanOperation
    status: str
    error: str | None = None
    blocked_by: str | None = None
    model_hash: str | None = None
    weights_sha256: str | None = None
    history: tuple[Epoch, ...] | None = None
    best_epoch: int | None = None
    report: EvaluationReport | None = None
    evaluation_key: str | None = None
    result_hash: str | None = None

    @property
    def node_id(self):
        return self.operation.node_id

    @property
    def kind(self):
        return self.operation.kind

    @property
    def computation_key(self):
        return self.evaluation_key if self.kind == "EvaluateModel" else self.operation.computation_key

    def to_dict(self):
        return dict(node_id=self.node_id, kind=self.kind, status=self.status, error=self.error,
                    blocked_by=self.blocked_by, planning_key=self.operation.planning_key,
                    computation_key=self.computation_key, source_binding=self.operation.source_binding,
                    result_hash=self.result_hash, model_hash=self.model_hash,
                    weights_sha256=self.weights_sha256, best_epoch=self.best_epoch,
                    history=None if self.history is None else [asdict(h) for h in self.history],
                    report=None if self.report is None else self.report.to_dict())


@dataclass(frozen=True, slots=True)
class RunResult:
    """One original binding. References are shared even when paths differ."""

    binding: RunBinding
    preparation: OperationResult
    training: OperationResult
    evaluation: OperationResult

    @property
    def status(self):
        return self.evaluation.status

    @property
    def history(self):
        return self.training.history

    @property
    def best_epoch(self):
        return self.training.best_epoch

    @property
    def model_hash(self):
        return self.training.model_hash

    @property
    def report(self):
        return self.evaluation.report

    def to_dict(self):
        return dict(self.binding.to_dict(), status=self.status)


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Read-only observations only. No weights are retained, so this cannot resume."""

    plan_hash: str
    operations: tuple[OperationResult, ...]
    bindings: tuple[RunResult, ...]

    @property
    def ok(self):
        return bool(self.operations) and all(op.status == "SUCCEEDED" for op in self.operations)

    @property
    def summary(self):
        return dict(ok=self.ok, operations=len(self.operations), bindings=len(self.bindings),
                    statuses=dict(Counter(op.status for op in self.operations)),
                    run_statuses=dict(Counter(run.status for run in self.bindings)),
                    test_authorized=False, resumable=False)

    def to_dict(self):
        return dict(version=1, plan_hash=self.plan_hash, summary=self.summary,
                    operations=[op.to_dict() for op in self.operations],
                    bindings=[run.to_dict() for run in self.bindings])
