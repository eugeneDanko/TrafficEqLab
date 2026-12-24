"""Immutable node partitions bound to a validated physical topology."""

from dataclasses import dataclass, replace
from typing import Literal

from ...core.hashing import content_hash
from . import Graph, GraphSpec
from .passport import _validated_inputs


@dataclass(frozen=True, slots=True, init=False)
class GraphPartition:
    topology_hash: str
    partition_hash: str
    kind: Literal["custom", "planted"]
    groups: tuple[tuple[int, ...], ...]
    labels: tuple[int, ...]

    def __init__(self):
        # Also reject dataclasses.replace, which calls the public constructor.
        raise TypeError("Use make_partition or planted_partition")

    @property
    def group_count(self) -> int:
        return len(self.groups)

    def to_dict(self) -> dict:
        return {
            "topology_hash": self.topology_hash,
            "partition_hash": self.partition_hash,
            "kind": self.kind,
            "groups": [list(group) for group in self.groups],
            "labels": list(self.labels),
            "group_count": self.group_count,
        }


def _partition(topology_hash, n, groups, kind):
    if type(groups) not in (list, tuple):
        raise TypeError("Expected a list or tuple of groups")
    if not groups:
        raise ValueError("Empty partition")
    seen = set()
    ordered = []
    for i, group in enumerate(groups):
        if type(group) not in (list, tuple):
            raise TypeError(f"Group {i} must be a list or tuple")
        if not group:
            raise ValueError(f"Empty group {i}")
        for v in group:
            if type(v) is not int:
                raise TypeError(f"Group {i}: expected a built-in int node ID")
            if not 0 <= v < n:
                raise ValueError(f"Group {i}: node {v} outside 0..{n - 1}")
            if v in seen:
                raise ValueError(f"Group {i}: duplicate node {v}")
            seen.add(v)
        ordered.append(tuple(sorted(group)))
    if len(seen) != n:
        missing = next(v for v in range(n) if v not in seen)
        raise ValueError(f"Missing node {missing}")

    ordered.sort(key=lambda group: group[0])
    labels = [0] * n
    for i, group in enumerate(ordered):
        for v in group:
            labels[v] = i
    digest = content_hash(
        "graph_partition", {"topology_hash": topology_hash, "labels": labels},
        version=1, protocol=1,
    )
    result = object.__new__(GraphPartition)
    object.__setattr__(result, "topology_hash", topology_hash)
    object.__setattr__(result, "partition_hash", digest)
    object.__setattr__(result, "kind", kind)
    object.__setattr__(result, "groups", tuple(ordered))
    object.__setattr__(result, "labels", tuple(labels))
    return result


def make_partition(graph: Graph, *, groups) -> GraphPartition:
    """Canonicalize a complete, disjoint assignment of nodes to custom groups."""
    adj, *_ = _validated_inputs(graph)
    return _partition(graph.topology_hash, len(adj), groups, "custom")


def planted_partition(graph: Graph) -> GraphPartition | None:
    """Recover the current clustered recipe only if every road agrees."""
    adj, roads, *_ = _validated_inputs(graph)
    if type(graph.spec) is not GraphSpec:
        raise ValueError("Expected a valid GraphSpec")
    spec = replace(graph.spec)  # Reapply GraphSpec validation before using sizes.
    if spec.family != "clustered":
        return None
    n = len(adj)
    if sum(spec.cluster_sizes) != n:
        raise ValueError("Cluster sizes do not match the number of nodes")

    expected = set()
    groups = []
    previous = start = 0
    for size in spec.cluster_sizes:
        end = start + size
        groups.append(tuple(range(start, end)))
        expected.update((v, v + 1) for v in range(start, end - 1))
        expected.add((start, end - 1))
        if start:
            expected.add((previous, start + size // 2))
        previous, start = start, end
    if expected != set(roads):
        raise ValueError("Physical roads do not match the clustered recipe")
    return _partition(graph.topology_hash, n, groups, "planted")
