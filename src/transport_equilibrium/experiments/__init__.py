"""Experiment design, metadata planning and explicit in-memory execution."""

from .compiler import compile_design
from .plan_records import ExecutionPlan, PlanOperation, RunBinding
from .records import (
    Case, ConditionCheck, ConfiguredCondition, DesignError, ResolvedCondition,
    RunSpecification, SelectedCondition, ValidationReport,
)
from .repetitions import Repetitions, iter_run_specifications
from .resolver import iter_selected_conditions
from .result import CombinationResult

__all__ = [
    "compile_design", "CombinationResult", "Case", "DesignError",
    "build_plan", "ExecutionPlan", "PlanOperation", "RunBinding",
    "execute_plan", "ExecutionResult", "OperationResult", "RunResult",
    "iter_selected_conditions", "SelectedCondition",
    "Repetitions", "RunSpecification", "iter_run_specifications",
    "iter_configured_conditions", "ConfiguredCondition",
    "validate_conditions", "iter_condition_checks", "ConditionCheck", "ResolvedCondition", "ValidationReport",
]


def __getattr__(name):
    # Structural selection remains independent of the training settings module.
    if name == "execute_plan":
        from .execution import execute_plan
        return execute_plan
    if name in ("ExecutionResult", "OperationResult", "RunResult"):
        from . import execution_records
        return getattr(execution_records, name)
    if name == "build_plan":
        from .planning import build_plan
        return build_plan
    if name == "iter_configured_conditions":
        from .configuration import iter_configured_conditions
        return iter_configured_conditions
    if name in ("validate_conditions", "iter_condition_checks"):
        from . import validation
        return getattr(validation, name)
    raise AttributeError(name)
