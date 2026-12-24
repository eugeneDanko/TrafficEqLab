"""Cross-check Brandes against rational path fractions and independent identities."""

import json
import random
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
from itertools import combinations
from math import fsum

import pytest

nx = pytest.importorskip("networkx")
np = pytest.importorskip("numpy")
from transport_equilibrium.generation.hashes import frozen
from transport_equilibrium.generation.topology import (
    CentralityProfile, GraphSpec, centrality_profile, distance_profile,
    generate_graph, graph_passport, make_graph,
)
from transport_equilibrium.generation.topology.metrics import centrality, distances


def _arcs(g):
    roads = sorted(tuple(sorted(e)) for e in g.edges)
    tail, head = zip(*(arc for u, v in roads for arc in ((u, v), (v, u))))
    return frozen(tail, "<i8"), frozen(head, "<i8")


def _graph(g, coords=None):
    n = len(g)
    x, y = zip(*(coords if coords is not None else [(i, i * i) for i in range(n)]))
    return make_graph(
        GraphSpec("random", n=n, connections=g.number_of_edges()),
        42,
        0,
        0,
        frozen(range(n), "<i8"),
        frozen(range(2 * g.number_of_edges()), "<i8"),
        *_arcs(g),
        frozen(x, "<f8"),
        frozen(y, "<f8"),
    )


def approx(value):
    return pytest.approx(value, abs=1e-12, rel=1e-12)


def _check(graph, *, enumerate_paths=True):
    bc = centrality_profile(graph)
    nodes, edges = bc.nodes.betweenness, bc.edges.betweenness
    roads = tuple(zip(graph.tail[::2].tolist(), graph.head[::2].tolist()))
    assert bc.edges.road_endpoints == roads
    g = nx.Graph(roads)
    n = len(g)
    vertex = nx.betweenness_centrality(g, normalized=False, weight=None, endpoints=False)
    edge = nx.edge_betweenness_centrality(g, normalized=False, weight=None)
    assert nodes == approx(tuple(vertex[i] for i in range(n)))
    assert edges == approx(tuple(edge.get((u, v), edge.get((v, u))) for u, v in roads))
    if enumerate_paths:
        vertex = [Fraction()] * n
        edge = dict.fromkeys(roads, Fraction())
        for s, t in combinations(range(n), 2):
            paths = list(nx.all_shortest_paths(g, s, t))
            share = Fraction(1, len(paths))
            for path in paths:
                for v in path[1:-1]:
                    vertex[v] += share
                for u, v in zip(path, path[1:]):
                    edge[tuple(sorted((u, v)))] += share
        assert nodes == approx(tuple(map(float, vertex)))
        assert edges == approx(tuple(map(float, edge.values())))
    d = distance_profile(graph)
    assert fsum(edges) == approx(d.distance_sum)
    assert fsum(nodes) == approx(d.distance_sum - d.pair_count)
    scores = dict(zip(roads, edges))
    for bridge in graph_passport(graph).bridge_details:
        assert scores[bridge.u, bridge.v] == approx(bridge.separated_pairs)
    for v in range(n):
        assert fsum(scores[r] for r in roads if v in r) == approx(2 * nodes[v] + n - 1)
    return bc


def test_small_connected_graphs():
    for g in nx.graph_atlas_g():
        if 2 <= len(g) <= 5 and nx.is_connected(g):
            _check(_graph(g))


def test_analytic():
    k2 = _check(_graph(nx.path_graph(2)))
    assert k2.nodes.betweenness == (0, 0) and k2.nodes.normalized() is None
    assert k2.nodes.normalization_reason == "zero_denominator"
    assert k2.edges.normalized() == (1,) and k2.edges.gini == 0 and k2.edges.top10_share == 1
    chain = _check(_graph(nx.path_graph(5)))
    assert chain.nodes.betweenness == (0, 3, 4, 3, 0)
    assert chain.edges.betweenness == (4, 6, 6, 4)
    assert chain.edges.maximizer_ids == ((1, 2), (2, 3))
    assert chain.edges.top10_ids == ((1, 2),) and chain.edges.top10_share == 6 / 20
    assert chain.nodes.normalized()[2] == 4 / 6 and chain.edges.normalized()[1] == 6 / 10
    star = _check(_graph(nx.star_graph(4)))
    assert star.nodes.betweenness == (6, 0, 0, 0, 0) and star.nodes.gini == 4 / 5
    assert star.edges.betweenness == (4,) * 4 and star.edges.gini == 0
    clique = _check(_graph(nx.complete_graph(5)))
    assert clique.edges.betweenness == (1,) * 10
    assert clique.nodes.normalized() == (0,) * 5 and clique.nodes.normalization_reason is None
    assert clique.nodes.cv is clique.nodes.gini is clique.nodes.top10_share is None
    cycle = _check(_graph(nx.cycle_graph(4)))
    assert cycle.nodes.betweenness == (0.5,) * 4 and cycle.edges.betweenness == (2,) * 4
    assert cycle.nodes.gini == cycle.edges.gini == 0


@pytest.mark.parametrize("extra,s,node,edge", [
    ([], 64, 12.5, 16), ([(0, 6)], 56, 77 / 6, 25 / 3), ([(2, 6)], 52, 5, 8),
])
def test_districts(extra, s, node, edge):
    g = nx.disjoint_union(nx.cycle_graph(4), nx.cycle_graph(4))
    g.add_edges_from([(0, 4), *extra])
    graph = _graph(g)
    p = _check(graph)
    assert fsum(p.edges.betweenness) == approx(s)
    assert p.nodes.maximum == approx(node) and p.edges.maximum == approx(edge)
    assert graph_passport(graph).r2 == approx(1 if extra else 3 / 7)


def test_three_paths():
    g = nx.Graph([(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (3, 6), (4, 6), (5, 6)])
    assert _check(_graph(g)).edges.betweenness[:2] == approx((6, 14 / 3))


def test_large_multiplicity():
    g = nx.Graph()
    for i in range(65):
        for j in (66 + 2 * i, 67 + 2 * i):
            g.add_edges_from([(i, j), (j, i + 1)])
    adj = [list(g[i]) for i in range(len(g))]
    assert centrality._forward(adj, 0)[2][65] == 2**65
    _check(_graph(g), enumerate_paths=False)


@pytest.mark.parametrize("spec", [
    GraphSpec("grid", rows=4, cols=4), GraphSpec("radial", rings=2, spokes=5),
    GraphSpec("clustered", cluster_sizes=(4, 5, 4)),
    *(GraphSpec("random", n=8, connections=13, planar=p) for p in (True, False, None)),
])
def test_families(spec):
    _check(generate_graph(spec, seed=42))


def test_relabel():
    g = nx.path_graph(5)
    perm = {0: 4, 1: 3, 2: 2, 3: 0, 4: 1}
    a = _check(_graph(g))
    b = _check(_graph(nx.relabel_nodes(g, perm)))
    assert a.nodes.betweenness == tuple(b.nodes.betweenness[perm[i]] for i in g)
    reverse = dict(zip(b.edges.road_endpoints, b.edges.betweenness))
    assert a.edges.betweenness == tuple(
        reverse[tuple(sorted((perm[u], perm[v])))] for u, v in a.edges.road_endpoints
    )
    assert b.edges.top10_ids == ((0, 2),)


def test_origin_and_layout_do_not_affect_result():
    g = nx.cycle_graph(4)
    a = _graph(g)
    b = _graph(g, [(0, 0), (2, 2), (2, 0), (0, 2)])
    assert a.geometry_hash != b.geometry_hash
    assert centrality_profile(a) == centrality_profile(
        replace(b, spec=GraphSpec("grid", rows=2, cols=2), seed=17)
    )


def test_immutable_pure_result():
    graph = _graph(nx.path_graph(5))
    before = graph_passport(graph).to_dict()
    py_rng = random.getstate()
    np_rng = np.random.get_state()
    p = centrality_profile(graph)
    assert isinstance(p, CentralityProfile) and p.exact and p.topology_hash == graph.topology_hash
    assert p == centrality_profile(graph) and random.getstate() == py_rng
    new = np.random.get_state()
    assert np_rng[0] == new[0] and np.array_equal(np_rng[1], new[1]) and np_rng[2:] == new[2:]
    assert before == graph_passport(graph).to_dict() and "centrality" not in before
    for level in ("standard", "extended"):
        with pytest.raises(ValueError, match="basic"):
            graph_passport(graph, level=level)
    with pytest.raises(FrozenInstanceError):
        p.exact = False
    with pytest.raises(FrozenInstanceError):
        p.edges.minimum = 0
    with pytest.raises(TypeError):
        p.nodes.betweenness[0] = 0
    data = p.to_dict()
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    data["nodes"]["betweenness"].clear()
    assert p.to_dict()["nodes"]["betweenness"]


def test_rejected_inputs():
    graph = _graph(nx.cycle_graph(6))
    with pytest.raises(TypeError):
        centrality_profile(None)
    for change in (
        dict(head=graph.tail),
        dict(x=graph.x[::-1]),
        dict(topology_hash="a" * 64),
        dict(metrics=replace(graph.metrics, bridges=((0, 1),))),
    ):
        with pytest.raises(ValueError):
            centrality_profile(replace(graph, **change))


def test_one_validation_and_bfs(monkeypatch):
    graph = _graph(nx.path_graph(11))
    calls = []
    validate, forward = centrality._validated_inputs, centrality._forward

    def counted(adj, source):
        calls.append(source)
        return forward(adj, source)

    def validated(graph):
        calls.append("validate")
        return validate(graph)

    monkeypatch.setattr(centrality, "_validated_inputs", validated)
    monkeypatch.setattr(centrality, "_forward", counted)
    monkeypatch.setattr(distances, "_bfs", lambda *args: pytest.fail("extra BFS"))
    for name in ("betweenness_centrality", "edge_betweenness_centrality", "diameter", "check_planarity"):
        monkeypatch.setattr(nx, name, lambda *a, **k: pytest.fail("repeated traversal"))
    centrality_profile(graph)
    assert calls == ["validate", *range(11)]
