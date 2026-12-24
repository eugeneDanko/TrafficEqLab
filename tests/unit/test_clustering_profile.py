"""Independent references for clustering, chords, girth and edge detours."""

import json
import random
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from math import isinf
from statistics import mean, median, pstdev

import pytest

nx = pytest.importorskip("networkx")
np = pytest.importorskip("numpy")
from transport_equilibrium.generation.hashes import frozen
from transport_equilibrium.generation.topology import (
    ClusteringProfile, GraphSpec, clustering_profile, centrality_profile,
    generate_graph, graph_passport, make_graph,
)
from transport_equilibrium.generation.topology.metrics import clustering, distances, centrality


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


CLASSES = ("triangle_detour", "quadrilateral_detour", "long_detour", "no_detour")


def _check(graph):
    p = clustering_profile(graph)
    roads = tuple(zip(graph.tail[::2].tolist(), graph.head[::2].tolist()))
    assert roads == p.road_endpoints
    g = nx.Graph(roads)
    n, m = len(g), len(roads)
    cycles = list(nx.simple_cycles(g, length_bound=4))
    for k, block in ((3, p.triangles), (4, p.four_cycles)):
        rings = [r for r in cycles if len(r) == k]
        nodes = Counter(v for r in rings for v in r)
        edges = Counter(tuple(sorted(e)) for r in rings for e in zip(r, r[1:] + r[:1]))
        assert block.count == len(rings)
        assert block.per_node == tuple(nodes[i] for i in range(n))
        assert block.per_edge == tuple(edges[r] for r in roads)
        assert block.node_coverage == approx(len(nodes) / n)
        assert block.edge_coverage == approx(len(edges) / m)
        assert sum(block.per_node) == sum(block.per_edge) == k * block.count
        for v in range(n):
            assert sum(x for e, x in zip(roads, block.per_edge) if v in e) == 2 * block.per_node[v]
    q = p.four_cycles
    assert q.chorded_count == sum(
        g.has_edge(a, c) or g.has_edge(b, d)
        for a, b, c, d in (r for r in cycles if len(r) == 4)
    )
    assert q.chorded_count + q.chordless_count == q.count
    c = p.clustering
    local = [nx.clustering(g, i) for i in range(n)]
    eligible = [local[i] for i in range(n) if g.degree(i) >= 2]
    assert c.local_coefficients == approx(tuple(local))
    assert c.mean == approx(mean(local)) and c.median == approx(median(local))
    assert c.std == approx(pstdev(local)) and c.maximum == approx(max(local))
    assert c.zero_fraction == approx(local.count(0) / n)
    assert c.transitivity == approx(nx.transitivity(g))
    if eligible:
        assert c.eligible_mean == approx(mean(eligible)) and c.eligible_mean_reason is None
    else:
        assert c.eligible_mean is None and c.eligible_mean_reason == "no_eligible_nodes"
    girth = nx.girth(g)
    assert p.girth == (None if isinf(girth) else girth)
    assert p.girth_reason == ("acyclic" if isinf(girth) else None)
    detours = p.detours
    for i, (u, v) in enumerate(roads):
        g.remove_edge(u, v)
        try:
            length = nx.shortest_path_length(g, u, v)
            expected = CLASSES[min(length, 4) - 2]
        except nx.NetworkXNoPath:
            expected = "no_detour"
            assert p.triangles.per_edge[i] == q.per_edge[i] == 0
        g.add_edge(u, v)
        assert detours.classes[i] == expected
    fractions = (detours.two_edges_fraction, detours.three_edges_fraction,
                 detours.long_fraction, detours.unavailable_fraction)
    assert fractions == approx(tuple(detours.classes.count(x) / m for x in CLASSES))
    assert sum(fractions) == approx(1)
    both = sum(t > 0 and s > 0 for t, s in zip(p.triangles.per_edge, q.per_edge))
    assert detours.both_cycle_edge_coverage == approx(both / m)
    assert detours.short_cycle_edge_coverage == approx(
        p.triangles.edge_coverage + q.edge_coverage - both / m
    )
    return p


def test_atlas():
    count = 0
    for g in nx.graph_atlas_g():
        if len(g) >= 2 and nx.is_connected(g):
            _check(_graph(g))
            count += 1
    assert count == 995


def test_diagonal_and_leaf():
    g = nx.cycle_graph(4)
    g.add_edge(0, 2)
    p = _check(_graph(g))
    assert p.clustering.local_coefficients == approx((2 / 3, 1, 2 / 3, 1))
    assert p.clustering.mean == approx(5 / 6) and p.clustering.transitivity == 3 / 4
    i = p.road_endpoints.index((0, 2))
    assert p.triangles.per_edge[i] == 2 and p.four_cycles.per_edge[i] == 0
    assert p.detours.both_cycle_edge_coverage == 4 / 5
    assert p.detours.short_cycle_edge_coverage == 1
    g = nx.cycle_graph(3)
    g.add_edge(0, 3)
    c = _check(_graph(g)).clustering
    assert c.mean == approx(7 / 12) and c.eligible_mean == approx(7 / 9)
    assert c.transitivity == approx(3 / 5)


def test_mixed():
    g = nx.disjoint_union_all([nx.cycle_graph(k) for k in (3, 4, 5)])
    g.add_edges_from([(0, 3), (4, 7)])
    p = _check(_graph(g))
    assert tuple(p.detours.classes.count(x) for x in CLASSES) == (3, 4, 5, 2)
    h = nx.disjoint_union(nx.complete_graph(4), nx.cycle_graph(4))
    h.add_edge(0, 4)
    q = _check(_graph(h)).four_cycles
    assert (q.count, q.chorded_count, q.chordless_count) == (4, 3, 1)


@pytest.mark.parametrize("r,c", [(3, 3), (4, 4), (2, 8)])
def test_grid(r, c):
    graph = generate_graph(GraphSpec("grid", rows=r, cols=c), seed=42)
    p = _check(graph)
    assert p.road_endpoints == centrality_profile(graph).edges.road_endpoints
    q = p.four_cycles
    assert q.count == q.chordless_count == (r - 1) * (c - 1)
    if r == c == 3:
        assert q.per_node == (1, 2, 1, 2, 4, 2, 1, 2, 1)
        assert q.per_edge == tuple(2 if 4 in e else 1 for e in p.road_endpoints)


@pytest.mark.parametrize("spec", [
    GraphSpec("grid", rows=4, cols=4), GraphSpec("radial", rings=2, spokes=5),
    GraphSpec("clustered", cluster_sizes=(4, 5, 4)),
    *(GraphSpec("random", n=8, connections=13, planar=p) for p in (True, False, None)),
])
def test_families(spec):
    _check(generate_graph(spec, seed=42))


def test_relabel():
    g = nx.cycle_graph(5)
    g.add_edges_from([(0, 2), (2, 5)])
    perm = dict(enumerate([3, 0, 4, 2, 5, 1]))
    a = _check(_graph(g))
    b = _check(_graph(nx.relabel_nodes(g, perm)))
    for x, y in ((a.triangles, b.triangles), (a.four_cycles, b.four_cycles)):
        assert x.per_node == tuple(y.per_node[perm[i]] for i in g)
        reverse = dict(zip(b.road_endpoints, y.per_edge))
        assert x.per_edge == tuple(reverse[tuple(sorted((perm[u], perm[v])))]
                                   for u, v in a.road_endpoints)


def test_origin_and_layout_do_not_affect_result():
    g = nx.cycle_graph(4)
    a = _graph(g)
    b = _graph(g, [(0, 0), (2, 2), (2, 0), (0, 2)])
    assert a.geometry_hash != b.geometry_hash
    assert clustering_profile(a) == clustering_profile(
        replace(b, spec=GraphSpec("grid", rows=2, cols=2), seed=17)
    )


def test_immutable_pure_result():
    graph = _graph(nx.path_graph(5))
    before = graph_passport(graph).to_dict()
    py_rng = random.getstate()
    np_rng = np.random.get_state()
    p = clustering_profile(graph)
    assert isinstance(p, ClusteringProfile) and p.topology_hash == graph.topology_hash
    assert p == clustering_profile(graph) and random.getstate() == py_rng
    new = np.random.get_state()
    assert np_rng[0] == new[0] and np.array_equal(np_rng[1], new[1]) and np_rng[2:] == new[2:]
    assert before == graph_passport(graph).to_dict() and "clustering" not in before
    for level in ("standard", "extended"):
        with pytest.raises(ValueError, match="basic"):
            graph_passport(graph, level=level)
    with pytest.raises(FrozenInstanceError):
        p.girth = 0
    with pytest.raises(FrozenInstanceError):
        p.four_cycles.count = 0
    with pytest.raises(TypeError):
        p.triangles.per_node[0] = 0
    data = p.to_dict()
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    data["triangles"]["per_node"].clear()
    assert p.to_dict()["triangles"]["per_node"]


def test_rejected_inputs():
    graph = _graph(nx.cycle_graph(6))
    with pytest.raises(TypeError):
        clustering_profile(None)
    for change in (
        dict(head=graph.tail),
        dict(x=graph.x[::-1]),
        dict(topology_hash="a" * 64),
        dict(metrics=replace(graph.metrics, bridges=((0, 1),))),
    ):
        with pytest.raises(ValueError):
            clustering_profile(replace(graph, **change))


@pytest.mark.parametrize("g", [nx.path_graph(5), nx.cycle_graph(3), nx.cycle_graph(4)])
def test_fast_path(g, monkeypatch):
    graph = _graph(g)
    calls = []
    validate = clustering._validated_inputs

    def counted(graph):
        calls.append(1)
        return validate(graph)

    def unexpected(*args):
        pytest.fail("unexpected traversal")

    monkeypatch.setattr(clustering, "_validated_inputs", counted)
    monkeypatch.setattr(clustering, "_long_girth", unexpected)
    monkeypatch.setattr(distances, "_bfs", unexpected)
    monkeypatch.setattr(centrality, "_forward", unexpected)
    clustering_profile(graph)
    assert calls == [1]
