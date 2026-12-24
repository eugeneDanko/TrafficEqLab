"""Exact unweighted Brandes centrality on undirected physical roads."""

import json
from dataclasses import asdict, dataclass

from .. import Graph
from ..passport import _validated_inputs
from .concentration import CentralityGroup, EdgeCentrality, _concentration


@dataclass(frozen=True, slots=True)
class CentralityProfile:
    topology_hash: str
    nodes: CentralityGroup
    edges: EdgeCentrality
    algorithm: str = "brandes_unweighted_undirected_v1"
    exact: bool = True

    def to_dict(self) -> dict:
        """Return independent, strict JSON data."""
        return json.loads(json.dumps(asdict(self), allow_nan=False))


def _forward(adj, source):
    """BFS queue doubles as the order for the backward pass."""
    n = len(adj)
    distances = [-1] * n
    sigma = [0] * n
    predecessors = [[] for _ in adj]
    distances[source] = 0
    sigma[source] = 1
    order = [source]
    for v in order:
        step = distances[v] + 1
        for w in adj[v]:
            if distances[w] == -1:
                distances[w] = step
                order.append(w)
            if distances[w] == step:
                sigma[w] += sigma[v]
                predecessors[w].append(v)
    return distances, order, sigma, predecessors


def _centrality(adj, roads, topology_hash):
    """Use already validated adjacency and canonical roads."""
    n = len(adj)
    nodes = [0.0] * n
    edges = [0.0] * len(roads)
    indices = {road: i for i, road in enumerate(roads)}
    for source in range(n):
        _, order, sigma, predecessors = _forward(adj, source)
        delta = [0.0] * n
        for w in reversed(order):
            for v in predecessors[w]:
                contribution = (sigma[v] / sigma[w]) * (1.0 + delta[w])
                delta[v] += contribution
                road = (v, w) if v < w else (w, v)
                edges[indices[road]] += contribution
            if w != source:
                nodes[w] += delta[w]
    return CentralityProfile(
        topology_hash=topology_hash,
        nodes=_concentration((v / 2 for v in nodes), range(n), (n - 1) * (n - 2) // 2),
        edges=_concentration((v / 2 for v in edges), roads, n * (n - 1) // 2, edges=True),
    )


def centrality_profile(graph: Graph) -> CentralityProfile:
    """Compute both groups in memory, ignoring lengths, weights and demand."""
    adj, roads, *_ = _validated_inputs(graph)
    return _centrality(adj, roads, graph.topology_hash)
