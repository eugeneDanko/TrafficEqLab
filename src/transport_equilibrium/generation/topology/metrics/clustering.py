"""Clustering, participation, girth and minimum detour classes."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from math import comb, fsum, isfinite
from statistics import median, pstdev

from .. import Graph
from ..passport import _validated_inputs
from .short_cycles import _chorded, _long_girth, _participation


@dataclass(frozen=True, slots=True)
class Clustering:
    local_coefficients: tuple[float, ...]
    mean: float
    eligible_mean: float | None
    eligible_mean_reason: str | None
    median: float
    std: float
    maximum: float
    zero_fraction: float
    transitivity: float


@dataclass(frozen=True, slots=True)
class Cycles:
    count: int
    per_node: tuple[int, ...]
    per_edge: tuple[int, ...]
    node_coverage: float
    edge_coverage: float


@dataclass(frozen=True, slots=True)
class FourCycles(Cycles):
    chordless_count: int
    chorded_count: int


@dataclass(frozen=True, slots=True)
class Detours:
    classes: tuple[str, ...]
    short_cycle_edge_coverage: float
    both_cycle_edge_coverage: float
    two_edges_fraction: float
    three_edges_fraction: float
    long_fraction: float
    unavailable_fraction: float


@dataclass(frozen=True, slots=True)
class ClusteringProfile:
    topology_hash: str
    road_endpoints: tuple[tuple[int, int], ...]
    clustering: Clustering
    triangles: Cycles
    four_cycles: FourCycles
    detours: Detours
    girth: int | None
    girth_reason: str | None

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self), allow_nan=False))


def _cycles(n, roads, scores, length):
    incident = [0] * n
    for (u, v), value in zip(roads, scores, strict=True):
        incident[u] += value
        incident[v] += value
    count, remainder = divmod(sum(scores), length)
    if remainder or any(x % 2 for x in incident) or any(x < 0 or x > count for x in scores):
        raise ValueError("Inconsistent cycle participation")
    nodes = tuple(x // 2 for x in incident)
    if max(nodes) > count:
        raise ValueError("Inconsistent node participation")
    return Cycles(count, nodes, scores, (n - nodes.count(0)) / n,
                  (len(roads) - scores.count(0)) / len(roads))


def _coefficients(adj, triangles):
    pairs = [comb(len(row), 2) for row in adj]
    local = tuple(t / p if p else 0.0 for t, p in zip(triangles.per_node, pairs))
    if any(t > p for t, p in zip(triangles.per_node, pairs)) or any(
        not isfinite(c) or not 0 <= c <= 1 for c in local
    ):
        raise ValueError("Invalid local clustering")
    total = fsum(local)
    eligible = len(adj) - pairs.count(0)
    possible = sum(pairs)
    return Clustering(
        local, total / len(adj), total / eligible if eligible else None,
        None if eligible else "no_eligible_nodes", median(local), pstdev(local),
        max(local), triangles.per_node.count(0) / len(adj),
        3 * triangles.count / possible if possible else 0.0,
    )


def _detours(roads, bridges, triangles, squares):
    classes = []
    both = 0
    for road, t, q in zip(roads, triangles, squares, strict=True):
        if road in bridges:
            if t or q:
                raise ValueError("A bridge cannot belong to a cycle")
            classes.append("no_detour")
        elif t:
            both += int(q > 0)
            classes.append("triangle_detour")
        elif q:
            classes.append("quadrilateral_detour")
        else:
            classes.append("long_detour")
    counts = Counter(classes)
    two, three = counts["triangle_detour"], counts["quadrilateral_detour"]
    m = len(roads)
    return Detours(
        tuple(classes), (two + three) / m, both / m, two / m, three / m,
        counts["long_detour"] / m, counts["no_detour"] / m,
    )


def _clustering(adj, roads, bridges, topology_hash):
    n = len(adj)
    t, q = _participation(adj, roads)
    triangles = _cycles(n, roads, t, 3)
    squares = _cycles(n, roads, q, 4)
    chorded = _chorded(adj, t)
    if not 0 <= chorded <= squares.count:
        raise ValueError("Inconsistent chord count")
    four = FourCycles(
        squares.count, squares.per_node, q, squares.node_coverage, squares.edge_coverage,
        squares.count - chorded, chorded,
    )
    if len(roads) == n - 1:
        girth = None
    elif triangles.count:
        girth = 3
    elif squares.count:
        girth = 4
    else:
        girth = _long_girth(adj)
    return ClusteringProfile(
        topology_hash, tuple(roads), _coefficients(adj, triangles), triangles, four,
        _detours(roads, bridges, t, q), girth, "acyclic" if girth is None else None,
    )


def clustering_profile(graph: Graph) -> ClusteringProfile:
    """Summarize the validated undirected topology without project access."""
    adj, roads, _, _, bridges, _ = _validated_inputs(graph)
    return _clustering(adj, roads, bridges, graph.topology_hash)
