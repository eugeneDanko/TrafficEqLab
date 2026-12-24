"""Structural measurements of one given partition of physical roads."""

import json
from dataclasses import asdict, dataclass
from math import fsum, isfinite
from statistics import pstdev

from .. import Graph
from ..partitions import GraphPartition, _partition
from ..passport import _validated_inputs

Road = tuple[int, int]


class _Record:
    __slots__ = ()

    def to_dict(self) -> dict:
        """Return independent, strict JSON data, including nested records."""
        return json.loads(json.dumps(asdict(self), allow_nan=False))


@dataclass(frozen=True, slots=True)
class CommunityConnection(_Record):
    """One nonzero upper-triangle entry of B and its physical roads."""

    source: int
    target: int
    road_count: int
    roads: tuple[Road, ...]
    bridges: tuple[Road, ...]


@dataclass(frozen=True, slots=True)
class CommunityDetail(_Record):
    group_id: int
    node_ids: tuple[int, ...]
    size: int
    internal_edges: int
    boundary_edges: int
    degree_sum: int
    mean_internal_degree: float
    internal_density: float | None
    internal_density_reason: str | None
    component_count: int
    connected: bool
    boundary_nodes: tuple[int, ...]
    boundary_node_count: int
    boundary_node_fraction: float
    exit_concentration: float | None
    exit_concentration_reason: str | None
    external_fraction: float
    conductance: float | None
    conductance_reason: str | None
    neighbors: tuple[int, ...]
    boundary_bridges: tuple[Road, ...]
    boundary_bridge_count: int


@dataclass(frozen=True, slots=True)
class CommunitySummary(_Record):
    group_count: int
    min_size: int
    max_size: int
    mean_size: float
    std_size: float
    cv_size: float
    largest_fraction: float
    singleton_count: int
    disconnected_count: int
    intra_edges: int
    inter_edges: int
    inter_fraction: float
    inter_bridge_count: int


@dataclass(frozen=True, slots=True)
class CommunityProfile(_Record):
    topology_hash: str
    partition_hash: str
    kind: str
    resolution: float
    modularity: float
    groups: tuple[CommunityDetail, ...]
    summary: CommunitySummary
    external_degrees: tuple[int, ...]
    diagonal: tuple[int, ...]
    connections: tuple[CommunityConnection, ...]


def _check_partition(partition, topology_hash, n):
    if type(partition) is not GraphPartition:
        raise TypeError("Expected a GraphPartition")
    if type(partition.topology_hash) is not str or partition.topology_hash != topology_hash:
        raise ValueError("Partition topology_hash does not match graph")
    if (
        type(partition.kind) is not str or partition.kind not in ("custom", "planted")
        or type(partition.partition_hash) is not str
        or type(partition.labels) is not tuple
        or any(type(label) is not int for label in partition.labels)
        or type(partition.groups) is not tuple
        or any(type(group) is not tuple for group in partition.groups)
    ):
        raise ValueError("Invalid partition fields")
    # Reuse the factory's coverage, ordering and content hash rules. Origin
    # belongs to the partition, even if the current graph has another recipe.
    if _partition(topology_hash, n, partition.groups, partition.kind) != partition:
        raise ValueError("Inconsistent partition groups, labels or hash")


def _components(adj, labels, k):
    counts = [0] * k
    seen = bytearray(len(adj))
    for root, group in enumerate(labels):
        if seen[root]:
            continue
        counts[group] += 1
        seen[root] = 1
        stack = [root]
        while stack:
            for v in adj[stack.pop()]:
                if not seen[v] and labels[v] == group:
                    stack.append(v)
                    seen[v] = 1
    return counts


def _communities(adj, roads, bridges, partition, resolution):
    """Compute on validated inputs. Each physical road contributes once."""
    n, m, k = len(adj), len(roads), partition.group_count
    labels = partition.labels
    internal = [0] * k
    external = [0] * n
    by_pair = {}
    cuts = [[] for _ in range(k)]
    for road in roads:
        u, v = road
        a, b = labels[u], labels[v]
        if a == b:
            internal[a] += 1
            continue
        external[u] += 1
        external[v] += 1
        pair = (a, b) if a < b else (b, a)
        by_pair.setdefault(pair, []).append(road)
        if road in bridges:
            cuts[a].append(road)
            cuts[b].append(road)

    connections = []
    neighbors = [[] for _ in range(k)]
    boundary = [0] * k
    for (a, b), edges in sorted(by_pair.items()):
        neighbors[a].append(b)
        neighbors[b].append(a)
        boundary[a] += len(edges)
        boundary[b] += len(edges)
        connections.append(CommunityConnection(
            a, b, len(edges), tuple(edges), tuple(e for e in edges if e in bridges),
        ))

    components = _components(adj, labels, k)
    details = []
    for i, nodes in enumerate(partition.groups):
        size = len(nodes)
        inside, out = internal[i], boundary[i]
        volume = 2 * inside + out
        smaller = min(volume, 2 * m - volume)
        exits = tuple(v for v in nodes if external[v])
        if sum(external[v] for v in exits) != out or sum(len(adj[v]) for v in nodes) != volume:
            raise ValueError("Inconsistent boundary or degree sum")
        details.append(CommunityDetail(
            group_id=i, node_ids=nodes, size=size, internal_edges=inside,
            boundary_edges=out, degree_sum=volume, mean_internal_degree=2 * inside / size,
            internal_density=2 * inside / (size * (size - 1)) if size > 1 else None,
            internal_density_reason=None if size > 1 else "singleton",
            component_count=components[i], connected=components[i] == 1,
            boundary_nodes=exits, boundary_node_count=len(exits),
            boundary_node_fraction=len(exits) / size,
            exit_concentration=max(external[v] for v in exits) / out if out else None,
            exit_concentration_reason=None if out else "no_boundary_edges",
            external_fraction=out / volume,
            conductance=out / smaller if smaller else None,
            conductance_reason=None if smaller else "zero_denominator",
            neighbors=tuple(neighbors[i]), boundary_bridges=tuple(cuts[i]),
            boundary_bridge_count=len(cuts[i]),
        ))

    sizes = [d.size for d in details]
    mean = n / k
    std = pstdev(sizes)
    intra = sum(internal)
    inter = sum(c.road_count for c in connections)
    if (sum(sizes) != n or sum(boundary) != 2 * inter or intra + inter != m
            or sum(d.degree_sum for d in details) != 2 * m):
        raise ValueError("Inconsistent community totals")
    summary = CommunitySummary(
        group_count=k, min_size=min(sizes), max_size=max(sizes), mean_size=mean,
        std_size=std, cv_size=std / mean, largest_fraction=max(sizes) / n,
        singleton_count=sizes.count(1), disconnected_count=k - components.count(1),
        intra_edges=intra, inter_edges=inter, inter_fraction=inter / m,
        inter_bridge_count=sum(len(c.bridges) for c in connections),
    )
    modularity = fsum(
        d.internal_edges / m - resolution * (d.degree_sum / (2 * m)) ** 2 for d in details
    )
    return CommunityProfile(
        partition.topology_hash, partition.partition_hash, partition.kind,
        resolution, modularity, tuple(details), summary, tuple(external),
        tuple(internal), tuple(connections),
    )


def community_profile(
    graph: Graph, partition: GraphPartition, *, resolution: float = 1.0,
) -> CommunityProfile:
    """Measure a supplied partition without detecting or changing communities."""
    adj, roads, _, _, bridges, _ = _validated_inputs(graph)
    _check_partition(partition, graph.topology_hash, len(adj))
    if type(resolution) not in (int, float):
        raise TypeError("Expected int or float resolution")
    try:
        gamma = float(resolution)
    except OverflowError as exc:
        raise ValueError("Resolution must be finite") from exc
    if not isfinite(gamma) or gamma <= 0:
        raise ValueError("Resolution must be finite and positive")
    return _communities(adj, roads, bridges, partition, gamma)
