"""Simple connected graphs with a canonical pair of arcs per connection."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from itertools import combinations
from math import cos, sin, tau
from typing import Literal

import networkx as nx
import numpy as np

from ...core.hashing import content_hash
from ...core.randomness import child_seed
from ..hashes import frozen, geometry_hash, topology_hash


def _integer(value, minimum=1):
    if type(value) is not int or not minimum <= value < 2**63:
        raise ValueError(f"Expected integer >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class GraphSpec:
    family: Literal["grid", "radial", "clustered", "random"]
    n: int | None = None
    planar: bool | None = None
    connections: int | None = None
    range_fraction: float | None = None
    maximum_fraction: float | None = None
    rows: int | None = None
    cols: int | None = None
    rings: int | None = None
    spokes: int | None = None
    cluster_sizes: tuple[int, ...] = ()
    max_attempts: int = 32

    def __post_init__(self):
        _integer(self.max_attempts)
        if self.planar is not None and type(self.planar) is not bool:
            raise ValueError("planar must be True, False or None")
        if type(self.cluster_sizes) is not tuple:
            raise ValueError("Expected tuple of cluster sizes")
        groups = {"grid": (self.rows, self.cols), "radial": (self.rings, self.spokes),
                  "clustered": self.cluster_sizes,
                  "random": (self.n, self.connections, self.range_fraction, self.maximum_fraction)}
        if self.family not in groups or any(
                any(x is not None for x in args) for key, args in groups.items() if key != self.family):
            raise ValueError("Unknown family or incompatible parameters")
        if self.family != "random" and self.planar is False:
            raise ValueError("This family is always planar")
        if self.family == "grid":
            _integer(_integer(self.rows) * _integer(self.cols), 2)
        elif self.family == "radial":
            _integer(1 + _integer(self.rings) * _integer(self.spokes, 3))
        elif self.family == "clustered":
            if len(self.cluster_sizes) < 2:
                raise ValueError("At least two clusters required")
            _integer(sum(_integer(size, 3) for size in self.cluster_sizes))
        else:
            _integer(self.n, 2)
            self.target()

    def target(self):
        n = self.n
        if n is None:
            raise ValueError("Only random graphs have a target")
        low = n - 1
        high = 3*n - 6 if self.planar and n > 2 else n*(n-1)//2
        if self.planar is False and n < 5:
            raise ValueError("Nonplanarity requires at least five nodes")
        if sum(x is not None for x in (self.connections, self.range_fraction, self.maximum_fraction)) != 1:
            raise ValueError("Specify exactly one connection count or fraction")
        if self.connections is not None:
            m = _integer(self.connections)
        else:
            f = self.range_fraction if self.range_fraction is not None else self.maximum_fraction
            if type(f) not in (int, float) or not 0 <= f <= 1:
                raise ValueError("Fraction must be in [0,1]")
            start = low if self.range_fraction is not None else 0
            m = start + int((Decimal(str(f)) * (high-start)).to_integral_value(rounding=ROUND_HALF_UP))
        minimum = (10 if n == 5 else n + 3) if self.planar is False else low
        if not minimum <= m <= high:
            raise ValueError(f"Expected {minimum}..{high} connections, got {m}")
        return m


@dataclass(frozen=True, slots=True)
class Metrics:
    num_nodes: int
    num_undirected_pairs: int
    num_directed_edges: int
    density: float
    degrees: tuple[int, ...]
    bridges: tuple[tuple[int, int], ...]
    diameter: int
    strongly_connected: bool
    planar_underlying_graph: bool
    geometric_crossings: int


@dataclass(frozen=True, slots=True, eq=False)
class Graph:
    spec: GraphSpec
    seed: int
    candidate: int
    attempt: int
    node_id: np.ndarray
    edge_id: np.ndarray
    tail: np.ndarray
    head: np.ndarray
    x: np.ndarray
    y: np.ndarray
    metrics: Metrics
    topology_hash: str
    geometry_hash: str
    graph_hash: str


def _cycle(g, pos, start, size, center, radius):
    nx.add_cycle(g, range(start, start + size))
    for i in range(size):
        angle = tau*i/size
        pos.append((center + radius*cos(angle), radius*sin(angle)))


def _fixed(spec):
    g, pos = nx.Graph(), []
    if spec.family == "grid":
        for row in range(spec.rows):
            for col in range(spec.cols):
                u = len(pos)
                pos.append((col, row))
                if col:
                    g.add_edge(u-1, u)
                if row:
                    g.add_edge(u-spec.cols, u)
    elif spec.family == "radial":
        pos.append((0, 0))
        for ring in range(spec.rings):
            start = len(pos)
            _cycle(g, pos, start, spec.spokes, 0, ring+1)
            for u in range(start, start + spec.spokes):
                g.add_edge(u, u-spec.spokes if ring else 0)
    else:
        for i, size in enumerate(spec.cluster_sizes):
            start = len(pos)
            _cycle(g, pos, start, size, 4*i, 1)
            if i:
                g.add_edge(previous, start + size//2)
            previous = start
    return g, pos


def _random(spec, rng):
    n, m = spec.n, spec.target()
    order = rng.permutation(n).tolist()
    g = nx.Graph()
    g.add_nodes_from(range(n))
    if spec.planar and n >= 3:
        # Split triangular faces, then retain a spanning tree and sample extra edges.
        nx.add_cycle(g, order[:3])
        faces = [order[:3]]
        for u in order[3:]:
            a, b, c = faces.pop(int(rng.integers(len(faces))))
            g.add_edges_from((u, v) for v in (a, b, c))
            faces.extend(((u, a, b), (u, b, c), (u, c, a)))
        tree = {tuple(sorted(e)) for e in nx.bfs_edges(g, order[0])}
        extra = sorted({tuple(sorted(e)) for e in g.edges} - tree)
        rng.shuffle(extra)
        g.remove_edges_from(extra[:g.number_of_edges()-m])
    else:
        start = 1
        if spec.planar is False:
            if n == 5:
                g.add_edges_from(combinations(order, 2))
                start = 5
            else:
                g.add_edges_from((u, v) for u in order[:3] for v in order[3:6])
                start = 6
        for i in range(start, n):
            g.add_edge(order[i], order[int(rng.integers(i))])
        need = m - g.number_of_edges()
        if need:
            remaining = [(a, b) for a, b in combinations(range(n), 2) if not g.has_edge(a, b)]
            for j in rng.choice(len(remaining), need, replace=False):
                g.add_edge(*remaining[j])
    if spec.planar and n >= 3:
        planar, embedding = nx.check_planarity(g)
        if not planar:
            raise ValueError("Construction is not planar")
        coords = nx.combinatorial_embedding_to_pos(embedding)
        pos = [coords[i] for i in range(n)]
    else:
        pos = rng.random((n, 2)).tolist()
    return g, pos


def validate_topology(node_id, edge_id, tail, head):
    n, e = len(node_id), len(edge_id)
    if n < 2 or e % 2 or any(a.dtype != np.dtype("<i8") or a.shape != (count,)
                             for a, count in ((node_id, n), (edge_id, e), (tail, e), (head, e))):
        raise ValueError("Invalid topology shape or dtype")
    if not np.array_equal(node_id, np.arange(n)) or not np.array_equal(edge_id, np.arange(e)):
        raise ValueError("Noncanonical indices")
    pairs = list(zip(tail[::2].tolist(), head[::2].tolist()))
    if (pairs != sorted(set(pairs)) or any(not 0 <= a < b < n for a, b in pairs)
            or not np.array_equal(tail[1::2], head[::2]) or not np.array_equal(head[1::2], tail[::2])):
        raise ValueError("Invalid arc order or endpoints")
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(pairs)
    if not nx.is_connected(g):
        raise ValueError("Disconnected topology")
    return g


def _side(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _between(a, b, c):
    return all(min(x, y) <= z <= max(x, y) for x, y, z in zip(a, b, c))


def _cross(a, b, c, d):
    for p, q, r in ((a, b, c), (a, b, d), (c, d, a), (c, d, b)):
        if r not in (p, q) and _side(p, q, r) == 0 and _between(p, q, r):
            return True
    return (_side(a, b, c)*_side(a, b, d) < 0 and _side(c, d, a)*_side(c, d, b) < 0)


def validate_geometry(g, x, y):
    if any(a.dtype != np.dtype("<f8") or a.shape != (len(g),) or not np.isfinite(a).all() for a in (x, y)):
        raise ValueError("Invalid coordinates")
    pos = list(zip(x.tolist(), y.tolist()))
    if len(set(pos)) != len(g):
        raise ValueError("Duplicate coordinates")
    return sum(_cross(pos[a], pos[b], pos[c], pos[d]) for (a, b), (c, d) in combinations(g.edges, 2))


def make_graph(spec, seed, candidate, attempt, node_id, edge_id, tail, head, x, y):
    g = validate_topology(node_id, edge_id, tail, head)
    crossings = validate_geometry(g, x, y)
    planar = nx.check_planarity(g)[0]
    if spec.planar is not None and planar != spec.planar:
        raise ValueError("Planarity requirement violated")
    if spec.family == "random" and (len(g) != spec.n or g.number_of_edges() != spec.target()):
        raise ValueError("Requested size mismatch")
    metrics = Metrics(len(g), g.number_of_edges(), len(edge_id), nx.density(g),
                      tuple(g.degree(i) for i in range(len(g))),
                      tuple(sorted(tuple(sorted(e)) for e in nx.bridges(g))), nx.diameter(g),
                      True, planar, crossings)
    th = topology_hash(node_id, edge_id, tail, head)
    gh = geometry_hash(node_id, x, y)
    return Graph(spec, seed, candidate, attempt, node_id, edge_id, tail, head, x, y, metrics, th, gh,
                 content_hash("graph", {"topology": th, "geometry": gh}))


def generate_graph(spec: GraphSpec, *, seed: int, candidate: int = 0, attempt: int = 0) -> Graph:
    if not isinstance(spec, GraphSpec) or _integer(attempt, 0) >= spec.max_attempts:
        raise ValueError("Invalid specification or attempt limit reached")
    child = child_seed(seed, ["topology", spec.family, candidate, attempt])
    if spec.family == "random":
        g, pos = _random(spec, np.random.Generator(np.random.PCG64(child)))
    else:
        g, pos = _fixed(spec)
    edges = sorted(tuple(sorted(e)) for e in g.edges)
    arcs = [(a, b) for u, v in edges for a, b in ((u, v), (v, u))]
    tail, head = zip(*arcs)
    x, y = zip(*pos)
    return make_graph(spec, seed, candidate, attempt, frozen(range(len(g)), "<i8"),
                      frozen(range(len(arcs)), "<i8"), frozen(tail, "<i8"), frozen(head, "<i8"),
                      frozen(x, "<f8"), frozen(y, "<f8"))


def generate_unique(spec: GraphSpec, *, count: int, seed: int) -> tuple[Graph, ...]:
    _integer(count)
    if count > 1 and spec.family != "random":
        raise ValueError("Fixed family has only one topology for this configuration")
    unique = {}
    for candidate in range(count):
        for attempt in range(spec.max_attempts):
            graph = generate_graph(spec, seed=seed, candidate=candidate, attempt=attempt)
            if graph.topology_hash not in unique:
                unique[graph.topology_hash] = graph
                break
        else:
            raise ValueError(f"Unique topology limit reached at candidate {candidate}")
    return tuple(unique.values())


from .passport import GraphPassport, graph_passport
from .metrics.distances import ClosenessProfile, DistanceProfile, distance_profile
from .metrics.centrality import CentralityProfile, centrality_profile
from .metrics.clustering import ClusteringProfile, clustering_profile
from .partitions import GraphPartition, make_partition, planted_partition
from .metrics.communities import (
    CommunityConnection, CommunityDetail, CommunityProfile, CommunitySummary, community_profile,
)
from .report import GraphReport, describe_graph
