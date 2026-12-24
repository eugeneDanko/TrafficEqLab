"""Derived basic graph passport. No project, publication or sampling state."""

import json
from dataclasses import asdict, dataclass
from math import frexp, fsum, hypot, isfinite, ldexp, sqrt
from statistics import pstdev
from typing import Literal

import numpy as np

from ...core.hashing import content_hash
from ..hashes import geometry_hash, topology_hash
from . import Graph, Metrics


@dataclass(frozen=True, slots=True)
class FillScale:
    lower: int | None
    upper: int | None
    fraction: float | None
    reason: str | None


@dataclass(frozen=True, slots=True)
class DegreeStats:
    histogram: tuple[tuple[int, int], ...]
    minimum: int
    maximum: int
    mean: float
    median: float
    std: float
    cv: float
    fraction_1: float
    fraction_2: float
    fraction_ge4: float


@dataclass(frozen=True, slots=True)
class BridgeDetail:
    u: int
    v: int
    smaller_size: int
    larger_size: int
    separated_pairs: int
    impact: float


@dataclass(frozen=True, slots=True)
class ArticulationPoint:
    node_id: int
    component_count: int


@dataclass(frozen=True, slots=True)
class Geometry:
    coordinate_unit: str
    width: float
    height: float
    area: float
    aspect_ratio: float | None
    nodes_per_area: float | None
    mean_length: float
    max_length: float
    length_cv: float
    undefined_reasons: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class GraphPassport:
    passport_version: int
    level: Literal["basic"]
    topology_hash: str
    geometry_hash: str
    graph_hash: str
    metrics: Metrics
    general_fill: FillScale
    planar_fill: FillScale
    degree_stats: DegreeStats
    component_count: int
    isolated_count: int
    unreachable_pairs: int
    bridge_details: tuple[BridgeDetail, ...]
    bridge_count: int
    bridge_fraction: float
    max_bridge_impact: float
    articulation_points: tuple[ArticulationPoint, ...]
    articulation_count: int
    articulation_fraction: float
    cycle_rank: int
    cyclic_road_fraction: float
    cyclic_vertex_fraction: float
    bridge_free_component_sizes: tuple[int, ...]
    protected_pairs: int
    total_pairs: int
    r2: float
    geometry: Geometry

    def to_dict(self) -> dict:
        """Independent JSON values, with tuples converted to arrays."""
        return json.loads(json.dumps(asdict(self), allow_nan=False))


def _inputs(graph):
    if not isinstance(graph, Graph) or type(graph.metrics) is not Metrics:
        raise TypeError("Expected a validated Graph with Metrics")
    arrays = graph.node_id, graph.edge_id, graph.tail, graph.head, graph.x, graph.y
    if any(not isinstance(a, np.ndarray) or a.ndim != 1 for a in arrays):
        raise ValueError("Expected one-dimensional graph arrays")
    n, e = len(graph.node_id), len(graph.edge_id)
    if (
        n < 2
        or e % 2
        or e < 2 * (n - 1)
        or any(a.dtype != np.dtype("<i8") for a in arrays[:4])
        or len(graph.tail) != e
        or len(graph.head) != e
        or not np.array_equal(graph.node_id, np.arange(n))
        or not np.array_equal(graph.edge_id, np.arange(e))
        or not np.array_equal(graph.tail[::2], graph.head[1::2])
        or not np.array_equal(graph.head[::2], graph.tail[1::2])
    ):
        raise ValueError("Invalid indices or reciprocal arcs")
    if any(a.dtype != np.dtype("<f8") or len(a) != n or not np.isfinite(a).all() for a in arrays[4:]):
        raise ValueError("Expected finite float64 coordinates for every node")
    x, y = graph.x.tolist(), graph.y.tolist()
    if len(set(zip(x, y))) != n:
        raise ValueError("Duplicate coordinates")
    # Canonical consecutive pairs give a linear order check and stable bridge output.
    roads = list(zip(graph.tail[::2].tolist(), graph.head[::2].tolist()))
    adj = [[] for _ in range(n)]
    previous = (-1, -1)
    for u, v in roads:
        if not 0 <= u < v < n or (u, v) <= previous:
            raise ValueError("Invalid or noncanonical road")
        previous = (u, v)
        adj[u].append(v)
        adj[v].append(u)
    th = topology_hash(*arrays[:4])
    gh = geometry_hash(graph.node_id, graph.x, graph.y)
    hashes = (graph.topology_hash, graph.geometry_hash, graph.graph_hash)
    if any(type(h) is not str for h in hashes) or hashes != (
        th,
        gh,
        content_hash("graph", {"topology": th, "geometry": gh}),
    ):
        raise ValueError("Graph hash mismatch")

    # make_graph checks planarity, diameter and crossings on generation and load.
    # Their range can be checked here without recomputing expensive metrics.
    m = e // 2
    t = graph.metrics
    if (
        any(
            type(i) is not int
            for i in (
                t.num_nodes,
                t.num_undirected_pairs,
                t.num_directed_edges,
                t.diameter,
                t.geometric_crossings,
            )
        )
        or (t.num_nodes, t.num_undirected_pairs, t.num_directed_edges) != (n, m, e)
        or type(t.density) is not float
        or t.density != m / (n * (n - 1) // 2)
        or type(t.degrees) is not tuple
        or any(type(i) is not int for i in t.degrees)
        or t.degrees != tuple(map(len, adj))
        or t.strongly_connected is not True
        or type(t.planar_underlying_graph) is not bool
        or not 1 <= t.diameter < n
        or not 0 <= t.geometric_crossings <= m * (m - 1) // 2
        or type(t.bridges) is not tuple
        or any(type(b) is not tuple or len(b) != 2 or any(type(i) is not int for i in b) for b in t.bridges)
    ):
        raise ValueError("Invalid or inconsistent Metrics")
    return adj, roads, x, y


def _cuts(adj):
    """Iterative low-link DFS. A separated child contributes one component."""
    n = len(adj)
    entered = [-1] * n
    low = [0] * n
    parent = [-1] * n
    size = [1] * n
    parts = [1] * n  # The parent side always survives for non-root vertices.
    parts[0] = 0
    entered[0] = 0
    clock = 1
    stack = [(0, iter(adj[0]))]
    bridges = {}
    while stack:
        u, neighbors = stack[-1]
        v = next(neighbors, None)
        if v is not None:
            if entered[v] < 0:
                parent[v] = u
                entered[v] = low[v] = clock
                clock += 1
                stack.append((v, iter(adj[v])))
            elif v != parent[u]:
                low[u] = min(low[u], entered[v])
            continue
        stack.pop()
        p = parent[u]
        if p >= 0:
            size[p] += size[u]
            low[p] = min(low[p], low[u])
            if low[u] >= entered[p]:
                parts[p] += 1
            if low[u] > entered[p]:
                bridges[min(p, u), max(p, u)] = min(size[u], n - size[u])
    if clock != n:
        raise ValueError("Disconnected graph")
    return bridges, tuple(ArticulationPoint(i, count) for i, count in enumerate(parts) if count > 1)


def _sizes(adj, bridges):
    seen = set()
    sizes = []
    for root in range(len(adj)):
        if root in seen:
            continue
        stack = [root]
        seen.add(root)
        size = 0
        while stack:
            u = stack.pop()
            size += 1
            for v in adj[u]:
                if v not in seen and (min(u, v), max(u, v)) not in bridges:
                    stack.append(v)
                    seen.add(v)
        sizes.append(size)
    return tuple(sorted(sizes, reverse=True))


def _degrees(degrees):
    n = len(degrees)
    counts = [0] * n
    for degree in degrees:
        counts[degree] += 1
    hist = tuple((d, c) for d, c in enumerate(counts) if c)

    def at(index):
        for d, c in hist:
            if index < c:
                return d
            index -= c
        raise IndexError(index)

    mean = sum(degrees) / n
    median = (at((n - 1) // 2) + at(n // 2)) / 2
    std = sqrt(fsum(c * (d - mean) ** 2 for d, c in hist) / n)
    return DegreeStats(
        hist,
        hist[0][0],
        hist[-1][0],
        mean,
        median,
        std,
        std / mean,
        counts[1] / n,
        counts[2] / n if n > 2 else 0.0,
        sum(counts[4:]) / n,
    )


def _fill(m, lower, upper):
    if lower == upper:
        return FillScale(lower, upper, None, "zero_range")
    return FillScale(lower, upper, (m - lower) / (upper - lower), None)


def _representable(name, value, *, positive=False):
    if not isfinite(value) or (positive and value == 0):
        raise ValueError(f"Geometry {name} is outside the representable float64 range")
    return value


def _geometry(roads, x, y):
    width = _representable("width", max(x) - min(x))
    height = _representable("height", max(y) - min(y))
    area = _representable("area", width * height, positive=width > 0 and height > 0)
    missing = []
    aspect = density = None
    if height:
        aspect = _representable("aspect_ratio", width / height, positive=width > 0)
    else:
        missing.append(("aspect_ratio", "zero_height"))
    if area:
        density = _representable("nodes_per_area", len(x) / area, positive=True)
    else:
        missing.append(("nodes_per_area", "zero_area"))

    # Scale before taking norms and moments. This also handles subnormal coordinates.
    # A power of two preserves adjacent representable lengths during scaling.
    scale = ldexp(1.0, frexp(max(width, height))[1] - 1)
    lengths = [hypot((x[u] - x[v]) / scale, (y[u] - y[v]) / scale) for u, v in roads]
    mean = fsum(lengths) / len(lengths)
    return Geometry(
        "synthetic",
        width,
        height,
        area,
        aspect,
        density,
        _representable("mean_length", scale * mean, positive=True),
        _representable("max_length", scale * max(lengths), positive=True),
        _representable("length_cv", pstdev(lengths) / mean),
        tuple(missing),
    )


def _validated_inputs(graph):
    """Shared structural validation before computing any metric group."""
    adj, roads, x, y = _inputs(graph)
    bridges, points = _cuts(adj)
    if tuple(road for road in roads if road in bridges) != graph.metrics.bridges:
        raise ValueError("Inconsistent Metrics.bridges")
    return adj, roads, x, y, bridges, points


def graph_passport(graph: Graph, *, level: str = "basic") -> GraphPassport:
    """Summarize a Graph validated by generate_graph or load_graph, without I/O."""
    if type(level) is not str or level != "basic":
        raise ValueError(f"Unsupported passport level {level!r}. Only 'basic' is available.")
    adj, roads, x, y, bridges, points = _validated_inputs(graph)
    n, m = len(adj), len(roads)
    pairs = n * (n - 1) // 2
    details = []
    for u, v in roads:
        if (u, v) in bridges:
            a = bridges[u, v]
            separated = a * (n - a)
            details.append(BridgeDetail(u, v, a, n - a, separated, separated / pairs))
    sizes = _sizes(adj, bridges)
    protected = sum(s * (s - 1) // 2 for s in sizes)
    planar = graph.metrics.planar_underlying_graph
    return GraphPassport(
        passport_version=1,
        level="basic",
        topology_hash=graph.topology_hash,
        geometry_hash=graph.geometry_hash,
        graph_hash=graph.graph_hash,
        metrics=graph.metrics,
        general_fill=_fill(m, n - 1, pairs),
        planar_fill=(
            _fill(m, n - 1, 3 * n - 6 if n >= 3 else 1)
            if planar
            else FillScale(None, None, None, "nonplanar")
        ),
        degree_stats=_degrees(graph.metrics.degrees),
        component_count=1,
        isolated_count=0,
        unreachable_pairs=0,
        bridge_details=tuple(details),
        bridge_count=len(details),
        bridge_fraction=len(details) / m,
        max_bridge_impact=max((b.impact for b in details), default=0.0),
        articulation_points=points,
        articulation_count=len(points),
        articulation_fraction=len(points) / n,
        cycle_rank=m - n + 1,
        cyclic_road_fraction=(m - len(details)) / m,
        cyclic_vertex_fraction=sum(s for s in sizes if s > 1) / n,
        bridge_free_component_sizes=sizes,
        protected_pairs=protected,
        total_pairs=pairs,
        r2=protected / pairs,
        geometry=_geometry(roads, x, y),
    )
