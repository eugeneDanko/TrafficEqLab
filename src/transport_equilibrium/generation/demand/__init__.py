"""One-hour directed demands, independent of the road profile."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from math import fsum, isfinite
from typing import Literal

import numpy as np

from ...core.hashing import content_hash
from ...core.randomness import child_seed
from ..hashes import fingerprint, frozen
from ..topology import Graph

PATTERNS = ("uniform", "to_center", "from_center", "intercluster", "distance_decay")


def _number(value, name):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class DemandSpec:
    pattern: Literal["uniform", "to_center", "from_center", "intercluster", "distance_decay"]
    q: float
    active_pairs: int | None = None
    active_fraction: float | None = None
    strength: float = 3.0
    spread: float = 0.0
    center: int | None = None
    clusters: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self):
        if self.pattern not in PATTERNS:
            raise ValueError("Unknown demand pattern")
        for key in ("q", "strength", "spread"):
            _number(getattr(self, key), key)
        if (self.active_pairs is None) == (self.active_fraction is None):
            raise ValueError("Specify exactly one support size")
        if self.active_pairs is not None:
            if type(self.active_pairs) is not int or self.active_pairs < 0:
                raise ValueError("Invalid active_pairs")
            support = self.active_pairs
        else:
            _number(self.active_fraction, "active_fraction")
            if self.active_fraction > 1:
                raise ValueError("Fraction exceeds one")
            support = self.active_fraction
        if bool(self.q) != bool(support):
            raise ValueError("Zero demand requires zero support and conversely")
        if self.center is not None and (self.pattern not in ("to_center", "from_center")
                                        or type(self.center) is not int or self.center < 0):
            raise ValueError("Invalid center")
        if type(self.clusters) is not tuple or any(
                type(group) is not tuple or not group or any(type(i) is not int for i in group)
                for group in self.clusters):
            raise ValueError("Expected nonempty tuples of node indices")
        if (self.pattern == "intercluster" and len(self.clusters) < 2) or (
                self.pattern != "intercluster" and self.clusters):
            raise ValueError("Intercluster demand requires an explicit partition")

    def count(self, n):
        if self.center is not None and self.center >= n:
            raise ValueError("Center outside graph")
        if self.clusters and sorted(i for group in self.clusters for i in group) != list(range(n)):
            raise ValueError("Partition must cover every node exactly once")
        total = n*(n-1)
        k = self.active_pairs
        if k is None:
            k = int((Decimal(str(self.active_fraction))*total).to_integral_value(rounding=ROUND_HALF_UP))
        if k > total or (self.q > 0 and k == 0):
            raise ValueError(f"Invalid support size {k} for {n} nodes")
        return k


@dataclass(frozen=True, slots=True)
class DemandMetrics:
    total: float
    active_pairs: int
    active_fraction: float
    concentration: float
    asymmetry: float
    mean_distance: float
    departures: tuple[float, ...]
    arrivals: tuple[float, ...]


@dataclass(frozen=True, slots=True, eq=False)
class Demand:
    matrix: np.ndarray
    topology_hash: str
    demand_hash: str
    metrics: DemandMetrics
    spec: DemandSpec | None
    seed: int | None
    candidate: int | None
    transpose_of: str | None = None

    @property
    def q(self):
        return self.metrics.total


@dataclass(frozen=True, slots=True)
class DemandPair:
    morning: Demand
    evening: Demand


def demand_hash(topology, matrix):
    return content_hash("demand", dict(topology=topology, period_hours=1, unit="veh",
                                       D=fingerprint("D", matrix, "veh")))


def _distance(graph):
    return np.hypot(graph.x[:, None] - graph.x, graph.y[:, None] - graph.y)


def _build(graph, values, spec=None, seed=None, candidate=None, transpose_of=None):
    n = len(graph.node_id)
    raw = np.asarray(values)
    if raw.shape != (n, n) or raw.dtype.kind not in "iuf":
        raise ValueError(f"Expected a numeric {n}x{n} matrix")
    d = frozen(raw, "<f8")
    if not np.isfinite(d).all() or (d < 0).any() or d.diagonal().any():
        raise ValueError("Invalid demand entries or diagonal")
    try:
        q = fsum(d.flat)
    except OverflowError as exc:
        raise ValueError("Total demand exceeds float64") from exc
    p = d / q if q else d
    k = int(np.count_nonzero(d))
    metrics = DemandMetrics(q, k, k/(n*(n-1)), float(np.sum(p*p)),
                            float(np.abs(p-p.T).sum()/2), float(np.sum(p*_distance(graph))),
                            tuple(map(fsum, d)), tuple(map(fsum, d.T)))
    return Demand(d, graph.topology_hash, demand_hash(graph.topology_hash, d),
                  metrics, spec, seed, candidate, transpose_of)


def demand_from_matrix(graph: Graph, matrix) -> Demand:
    if np.asarray(matrix, dtype=object).shape != (len(graph.node_id),)*2:
        raise ValueError("Demand shape does not match the graph")
    if any(isinstance(v, (bool, np.bool_)) for v in np.asarray(matrix, dtype=object).flat):
        raise ValueError("Boolean demand")
    return _build(graph, matrix)


def _scores(graph, spec, i, j):
    n = len(graph.node_id)
    if spec.pattern == "uniform":
        return np.zeros(len(i))
    if spec.pattern == "intercluster":
        labels = np.empty(n, dtype=int)
        for k, members in enumerate(spec.clusters):
            labels[list(members)] = k
        return spec.strength*(labels[i] != labels[j])
    distances = _distance(graph)
    if spec.pattern == "distance_decay":
        length = distances[i, j]
    else:
        center = spec.center
        if center is None:
            center = int(np.argmin(distances.sum(axis=1)))
        length = distances[center, j if spec.pattern == "to_center" else i]
    return -spec.strength*(length/length.max())


def generate_demand(graph: Graph, spec: DemandSpec, *, seed: int, candidate: int = 0) -> Demand:
    if not isinstance(graph, Graph) or not isinstance(spec, DemandSpec):
        raise TypeError("Expected Graph and DemandSpec")
    if type(candidate) is not int or not 0 <= candidate < 2**63:
        raise ValueError("Invalid candidate")
    n = len(graph.node_id)
    k = spec.count(n)

    def rng(role):
        sub = child_seed(seed, ["demand", graph.topology_hash, spec.pattern, candidate, role])
        return np.random.Generator(np.random.PCG64(sub))

    support = rng("support")
    d = np.zeros((n, n))
    if k:
        i, j = np.nonzero(~np.eye(n, dtype=bool))
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            score = _scores(graph, spec, i, j)
            # Gumbel ranking draws a weighted sample without replacement.
            chosen = np.argsort(-(score + support.gumbel(size=len(i))), kind="stable")[:k]
            log_w = score[chosen] + spec.spread * rng("weights").standard_normal(k)
            w = np.exp(log_w - log_w.max())
            w = (w / fsum(w)) * spec.q
            if (w <= 0).any() or not np.isfinite(w).all():
                raise ValueError("Cannot represent requested support in float64")
            d[i[chosen], j[chosen]] = w
    return _build(graph, d, spec, seed, candidate)


def generate_pair(graph: Graph, spec: DemandSpec, *, evening_q: float, seed: int,
                  candidate: int = 0) -> DemandPair:
    _number(evening_q, "evening_q")
    if not evening_q or not spec.q:
        raise ValueError("Linked pair requires two positive totals")
    morning = generate_demand(graph, spec, seed=seed, candidate=candidate)
    d = morning.matrix.T.copy()
    if evening_q != spec.q:
        d = (d / morning.q) * evening_q
    if np.count_nonzero(d) != morning.metrics.active_pairs:
        raise ValueError("Evening support underflow")
    evening = _build(graph, d, seed=seed, candidate=candidate, transpose_of=morning.demand_hash)
    return DemandPair(morning, evening)
