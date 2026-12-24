"""Separate necessary conditions, source-wise feasibility and relative gap."""

from dataclasses import dataclass
from math import fsum, isfinite

import numpy as np

from ..equilibrium.model import SolverSettings, check_inputs
from ..equilibrium.validation import _costs, _feasibility
from ..generation.demand import Demand, demand_from_matrix
from .errors import vector


@dataclass(frozen=True, slots=True)
class PhysicalMetrics:
    status: str
    reason: str
    minimum: float
    negatives: int
    demand: float
    residuals: tuple[float, ...]
    max_abs_residual: float
    relative_imbalance: float | None
    imbalance_reason: str | None
    relative_gap: float | None
    gap_reason: str | None
    total_cost: float | None
    shortest_cost: float | None
    balance_atol: float
    balance_rtol: float


def physical_metrics(graph, profile, demand, prediction, *, by_source=None,
                     balance_atol=1e-8, balance_rtol=1e-10):
    """Report a numerical gap only with a valid source-by-arc certificate and q>0."""
    settings = SolverSettings(balance_atol=balance_atol, balance_rtol=balance_rtol)
    d = demand if isinstance(demand, Demand) else demand_from_matrix(graph, demand)
    check_inputs(graph, profile, d)
    y = vector(prediction, "prediction")
    if y.shape != graph.edge_id.shape:
        raise ValueError("Prediction does not align with directed roads")
    n = len(graph.node_id)
    # Use compensated summation, including opposing flows on the same road.
    incident = [[] for _ in range(n)]
    for i, j, value in zip(graph.tail, graph.head, y, strict=True):
        incident[i].append(float(value))
        incident[j].append(-float(value))
    residuals = tuple(fsum(incident[i]) - (fsum(d.matrix[i])-fsum(d.matrix[:, i])) for i in range(n))
    if not all(map(isfinite, residuals)):
        raise ValueError("Nonfinite balance residual")
    maximum = max(map(abs, residuals))
    relative = fsum(map(abs, residuals))/d.q if d.q else None
    if relative is not None and not isfinite(relative):
        raise ValueError("Nonfinite relative imbalance")
    negatives = int(np.count_nonzero(y < 0))

    def result(status, reason, costs=None):
        values = costs or {}
        return PhysicalMetrics(status, reason, float(y.min()), negatives, d.q, residuals, maximum,
                               relative, None if d.q else "zero_demand", values.get("relative_gap"),
                               None if costs else reason, values.get("total_cost"), values.get("shortest_cost"),
                               balance_atol, balance_rtol)

    if negatives:
        return result("violated", "negative_flow")
    if not d.q:
        if y.any():
            return result("violated", "nonzero_flow_without_demand")
        return result("confirmed", "zero_demand")
    if not y.any():
        return result("violated", "zero_flow_with_demand")
    if maximum > balance_atol+balance_rtol*d.q:
        return result("violated", "node_balance")
    if by_source is None:
        return result("unknown", "no_source_witness")
    try:
        witness = np.asarray(by_source)
        if witness.shape != (n, len(y)) or witness.dtype.kind not in "iuf":
            return result("unknown", "invalid_witness_axes")
        witness = witness.astype(np.float64, copy=False)
        if not np.isfinite(witness).all() or (witness < 0).any():
            return result("unknown", "invalid_witness_values")
        issues = set()
        with np.errstate(over="raise", invalid="raise"):
            _feasibility(graph, d.matrix, y, witness, settings, issues)
        if issues:
            return result("unknown", "invalid_witness_" + "_".join(sorted(issues)))
    except (ArithmeticError, ValueError, TypeError):
        return result("unknown", "invalid_witness")
    try:
        costs = _costs(graph, profile, d, y)
    except ArithmeticError:
        return result("confirmed", "costs_not_representable")
    if costs["relative_gap"] < -64*np.finfo(float).eps*n:
        return result("unknown", "inconsistent_negative_gap")
    return result("confirmed", "source_witness", costs)
