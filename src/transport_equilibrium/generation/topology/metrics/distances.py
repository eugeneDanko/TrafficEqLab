"""Exact hop distances and closeness on the undirected physical roads."""

import json
from collections import deque
from dataclasses import asdict, dataclass
from math import fsum, isfinite, sqrt
from statistics import pstdev

from .. import Graph
from ..passport import _validated_inputs


@dataclass(frozen=True, slots=True)
class ClosenessProfile:
    values: tuple[float, ...]
    minimum: float
    maximum: float
    mean: float
    std: float
    maximizer_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DistanceProfile:
    topology_hash: str
    pair_count: int
    distance_sum: int
    histogram: tuple[tuple[int, int], ...]
    mean: float
    median: float
    std: float
    cv: float
    p90: int
    p95: int
    distance_sums: tuple[int, ...]
    eccentricities: tuple[int, ...]
    radius: int
    diameter: int
    center_ids: tuple[int, ...]
    periphery_ids: tuple[int, ...]
    global_efficiency: float
    closeness: ClosenessProfile

    def to_dict(self) -> dict:
        """Return independent, strict JSON data."""
        return json.loads(json.dumps(asdict(self), allow_nan=False))


def _bfs(adj, source, counts):
    """Count each destination at first discovery, regardless of shortest path ties."""
    distance = [-1] * len(adj)
    distance[source] = 0
    queue = deque([source])
    total = eccentricity = 0
    while queue:
        u = queue.popleft()
        step = distance[u] + 1
        for v in adj[u]:
            if distance[v] != -1:
                continue
            distance[v] = step
            queue.append(v)
            total += step
            eccentricity = step  # FIFO discovery order is nondecreasing in distance.
            if v > source:
                counts[step] += 1
    if -1 in distance:
        raise ValueError(f"Disconnected graph at source {source}")
    return total, eccentricity


def _quantiles(histogram, pairs):
    # All four ranks are one-based and nondecreasing, including ties at P=1.
    ranks = ((pairs + 1) // 2, pairs // 2 + 1, (90 * pairs + 99) // 100, (95 * pairs + 99) // 100)
    selected = []
    cumulative = 0
    for step, count in histogram:
        cumulative += count
        while len(selected) < len(ranks) and ranks[len(selected)] <= cumulative:
            selected.append(step)
    left, right, p90, p95 = selected
    return (left + right) / 2, p90, p95


def _ids(values, target):
    return tuple(i for i, value in enumerate(values) if value == target)


def _closeness(sums):
    n = len(sums)
    values = tuple((n - 1) / total for total in sums)
    return ClosenessProfile(
        values=values,
        minimum=min(values),
        maximum=max(values),
        mean=fsum(values) / n,
        std=pstdev(values),
        maximizer_ids=_ids(sums, min(sums)),
    )


def _distances(adj, topology_hash, metrics):
    """Compute one group from validated adjacency, also usable by a future passport."""
    n = len(adj)
    pairs = n * (n - 1) // 2
    counts = [0] * n
    sums, eccentricities = [], []
    for source in range(n):
        total, eccentricity = _bfs(adj, source, counts)
        sums.append(total)
        eccentricities.append(eccentricity)

    histogram = tuple((step, count) for step, count in enumerate(counts) if count)
    distance_sum = sum(step * count for step, count in histogram)
    radius, diameter = min(eccentricities), max(eccentricities)
    if diameter != metrics.diameter:
        raise ValueError("Computed diameter differs from Metrics.diameter")
    if (
        counts[0]
        or counts[1] != metrics.num_undirected_pairs
        or sum(counts) != pairs
        or sum(sums) != 2 * distance_sum
        or histogram[-1][0] != diameter
    ):
        raise ValueError("Inconsistent distance histogram or node totals")

    mean = distance_sum / pairs
    median, p90, p95 = _quantiles(histogram, pairs)
    std = sqrt(fsum(count * (step - mean) ** 2 for step, count in histogram) / pairs)
    cv = std / mean
    efficiency = fsum(count / step for step, count in histogram) / pairs
    closeness = _closeness(sums)
    if not 0 < efficiency <= 1 or not all(
        isfinite(x) for x in (mean, median, std, cv, closeness.mean, closeness.std, *closeness.values)
    ):
        raise ValueError("Invalid distance or closeness statistics")

    return DistanceProfile(
        topology_hash=topology_hash,
        pair_count=pairs,
        distance_sum=distance_sum,
        histogram=histogram,
        mean=mean,
        median=median,
        std=std,
        cv=cv,
        p90=p90,
        p95=p95,
        distance_sums=tuple(sums),
        eccentricities=tuple(eccentricities),
        radius=radius,
        diameter=diameter,
        center_ids=_ids(eccentricities, radius),
        periphery_ids=_ids(eccentricities, diameter),
        global_efficiency=efficiency,
        closeness=closeness,
    )


def distance_profile(graph: Graph) -> DistanceProfile:
    """One BFS per node, O(N(N+M)) time and O(N+M) working memory."""
    adj = _validated_inputs(graph)[0]
    return _distances(adj, graph.topology_hash, graph.metrics)
