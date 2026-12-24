"""Regression observables in physical units; no tensor backend required."""

from dataclasses import dataclass
from math import fsum, isfinite, sqrt

import numpy as np


@dataclass(frozen=True, slots=True)
class FlowErrors:
    edges: int
    absolute_sum: float
    squared_sum: float
    load_absolute_sum: float

    @property
    def mae(self):
        return self.absolute_sum/self.edges

    @property
    def rmse(self):
        return sqrt(self.squared_sum/self.edges)

    @property
    def load_mae(self):
        return self.load_absolute_sum/self.edges


@dataclass(frozen=True, slots=True)
class Aggregate:
    samples: int
    edges: int
    mae_smp: float
    rmse_smp: float
    mae_edge: float
    rmse_edge: float
    mae_load_smp: float


def vector(values, name):
    v = np.asarray(values)
    if v.ndim != 1 or not v.size or v.dtype.kind not in "iuf":
        raise ValueError(f"{name}: expected a nonempty numeric vector")
    if not isinstance(values, np.ndarray) and any(isinstance(x, (bool, np.bool_)) for x in values):
        raise ValueError(f"{name}: boolean input")
    v = v.astype(np.float64, copy=False)
    if not np.isfinite(v).all():
        raise ValueError(f"{name}: expected finite values")
    return v


def flow_errors(reference, prediction, capacity):
    target = vector(reference, "reference")
    y = vector(prediction, "prediction")
    c = vector(capacity, "capacity")
    if target.shape != y.shape or c.shape != y.shape or (target < 0).any() or (c <= 0).any():
        raise ValueError("Wrong arc dimensions, negative target, or nonpositive capacity")
    with np.errstate(over="raise", invalid="raise"):
        error = np.abs(y-target)
        return FlowErrors(len(y), fsum(error), fsum(error*error), fsum(error/c))


def aggregate_errors(records):
    rows = tuple(records)
    if not rows or any(not isinstance(r, FlowErrors) or type(r.edges) is not int or r.edges <= 0
                       or not all(isfinite(a) and a >= 0 for a in
                                  (r.absolute_sum, r.squared_sum, r.load_absolute_sum)) for r in rows):
        raise ValueError("Expected nonempty per-sample flow statistics")
    k, e = len(rows), sum(r.edges for r in rows)
    return Aggregate(k, e, fsum(r.mae for r in rows)/k, fsum(r.rmse for r in rows)/k,
                     fsum(r.absolute_sum for r in rows)/e, sqrt(fsum(r.squared_sum for r in rows)/e),
                     fsum(r.load_mae for r in rows)/k)
