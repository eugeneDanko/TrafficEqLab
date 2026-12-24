"""Independent references use dense distances only on small test graphs."""

import json
import random
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
from itertools import combinations
from math import ceil
from statistics import mean, median, pstdev

import pytest

nx = pytest.importorskip("networkx")
np = pytest.importorskip("numpy")
from transport_equilibrium.core.hashing import content_hash
from transport_equilibrium.generation.hashes import frozen, topology_hash
from transport_equilibrium.generation.topology import (
    ClosenessProfile,
    DistanceProfile,
    GraphSpec,
    generate_graph,
    graph_passport,
    make_graph,
    distance_profile,
)
from transport_equilibrium.generation.topology.metrics import distances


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


def check_reference(g, graph):
    n = len(g)
    result = distance_profile(graph)
    dist = nx.floyd_warshall(g)
    pairs = sorted(int(dist[i][j]) for i, j in combinations(range(n), 2))
    sums = tuple(int(sum(dist[i].values())) for i in range(n))
    ecc = tuple(int(max(dist[i].values())) for i in range(n))
    assert result.topology_hash == graph.topology_hash
    assert (result.pair_count, result.distance_sum) == (len(pairs), sum(pairs))
    assert result.histogram == tuple(sorted(Counter(pairs).items()))
    assert result.mean == approx(mean(pairs))
    assert result.median == median(pairs)
    assert result.std == approx(pstdev(pairs))
    assert result.cv == approx(pstdev(pairs) / mean(pairs))
    assert result.p90 == pairs[ceil(Fraction(9, 10) * len(pairs)) - 1]
    assert result.p95 == pairs[ceil(Fraction(19, 20) * len(pairs)) - 1]
    assert result.distance_sums == sums and result.eccentricities == ecc
    assert (result.radius, result.diameter) == (min(ecc), max(ecc))
    assert result.center_ids == tuple(i for i, v in enumerate(ecc) if v == min(ecc))
    assert result.periphery_ids == tuple(i for i, v in enumerate(ecc) if v == max(ecc))
    assert result.global_efficiency == approx(float(mean(Fraction(1, d) for d in pairs)))
    values = tuple(Fraction(n - 1, s) for s in sums)
    c = result.closeness
    assert c.values == approx(tuple(map(float, values)))
    assert (c.minimum, c.maximum, c.mean, c.std) == approx(
        (float(min(values)), float(max(values)), float(mean(values)), pstdev(values))
    )
    assert c.maximizer_ids == tuple(i for i, v in enumerate(values) if v == max(values))


def test_small_connected_graphs():
    for g in nx.graph_atlas_g():
        if 2 <= len(g) <= 6 and nx.is_connected(g):
            check_reference(g, _graph(g))


@pytest.mark.parametrize("planar", [None, True, False])
def test_random(planar):
    graph = generate_graph(GraphSpec("random", n=8, connections=13, planar=planar), seed=42)
    g = nx.Graph(list(zip(graph.tail.tolist(), graph.head.tolist())))
    check_reference(g, graph)


@pytest.mark.parametrize(
    "spec,m,total,med,q90,q95,radius,diameter,efficiency",
    [
        (GraphSpec("grid", rows=4, cols=4), 24, 320, 3, 4, 5, 4, 6, 293 / 600),
        (GraphSpec("grid", rows=2, cols=8), 22, 400, 3, 6, 7, 5, 8, 7337 / 16800),
        (GraphSpec("radial", rings=3, spokes=5), 30, 265, 2, 3, 4, 3, 4, 5 / 9),
        (GraphSpec("clustered", cluster_sizes=(8, 8)), 17, 448, 3, 7, 7, 5, 9, 29329 / 75600),
    ],
)
def test_specification(spec, m, total, med, q90, q95, radius, diameter, efficiency):
    graph = generate_graph(spec, seed=42)
    p = distance_profile(graph)
    assert p.histogram[0] == (1, m) and sum(h for _, h in p.histogram) == p.pair_count == 120
    assert sum(p.distance_sums) == 2 * total == 2 * p.distance_sum
    assert (p.median, p.p90, p.p95, p.radius, p.diameter) == (med, q90, q95, radius, diameter)
    assert p.mean == approx(total / 120) and p.global_efficiency == approx(efficiency)
    check_reference(nx.Graph(list(zip(graph.tail.tolist(), graph.head.tolist()))), graph)


def test_path():
    p = distance_profile(_graph(nx.path_graph(5)))
    assert p.histogram == ((1, 4), (2, 3), (3, 2), (4, 1))
    assert p.distance_sums == (10, 7, 6, 7, 10) and p.eccentricities == (4, 3, 2, 3, 4)
    assert (p.mean, p.median, p.std, p.cv, p.p90, p.p95) == (2, 2, 1, 0.5, 3, 4)
    assert p.center_ids == p.closeness.maximizer_ids == (2,) and p.periphery_ids == (0, 4)
    assert p.closeness.values == approx((2 / 5, 4 / 7, 2 / 3, 4 / 7, 2 / 5))
    assert p.global_efficiency == approx(77 / 120)


def test_ties_and_quantiles():
    for n in (2, 5):
        p = distance_profile(_graph(nx.complete_graph(n)))
        assert p.std == p.cv == p.closeness.std == 0
        assert p.center_ids == p.periphery_ids == p.closeness.maximizer_ids == tuple(range(n))
        assert p.global_efficiency == p.p90 == p.p95 == 1
    assert distance_profile(_graph(nx.star_graph(3))).median == 1.5
    star = distance_profile(_graph(nx.star_graph(4)))
    assert star.global_efficiency == approx(0.7) and star.distance_sum == 16
    cycle = distance_profile(_graph(nx.cycle_graph(4)))
    assert cycle.histogram == ((1, 4), (2, 2)) and cycle.global_efficiency == approx(5 / 6)


def test_center_is_not_always_closest_on_average():
    g = nx.Graph([(0, 1), (1, 2), (1, 3), (1, 4), (2, 5), (5, 6)])
    p = distance_profile(_graph(g))
    assert p.center_ids == (2,) and p.closeness.maximizer_ids == (1,)
    permutation = (6, 4, 3, 0, 1, 2, 5)
    renamed = nx.relabel_nodes(g, dict(enumerate(permutation)))
    q = distance_profile(_graph(renamed))
    assert p.histogram == q.histogram and p.topology_hash != q.topology_hash
    for i, j in enumerate(permutation):
        assert q.distance_sums[j] == p.distance_sums[i]
        assert q.eccentricities[j] == p.eccentricities[i]
        assert q.closeness.values[j] == p.closeness.values[i]
    check_reference(renamed, _graph(renamed))


def test_origin_and_layout_do_not_affect_result():
    g = nx.cycle_graph(4)
    a = _graph(g)
    b = _graph(g, [(0, 0), (2, 2), (2, 0), (0, 2)])
    assert a.geometry_hash != b.geometry_hash
    assert distance_profile(a) == distance_profile(
        replace(b, spec=GraphSpec("grid", rows=2, cols=2), seed=17)
    )


def test_immutable_pure_result():
    graph = _graph(nx.path_graph(5))
    before = graph_passport(graph).to_dict()
    py_rng = random.getstate()
    np_rng = np.random.get_state()
    p = distance_profile(graph)
    assert isinstance(p, DistanceProfile) and isinstance(p.closeness, ClosenessProfile)
    assert p == distance_profile(graph) and random.getstate() == py_rng
    new = np.random.get_state()
    assert np_rng[0] == new[0] and np.array_equal(np_rng[1], new[1]) and np_rng[2:] == new[2:]
    assert before == graph_passport(graph).to_dict() and "distances" not in before
    for level in ("standard", "extended"):
        with pytest.raises(ValueError, match="basic"):
            graph_passport(graph, level=level)
    with pytest.raises(FrozenInstanceError):
        p.mean = 0
    with pytest.raises(FrozenInstanceError):
        p.closeness.minimum = 0
    with pytest.raises(TypeError):
        p.closeness.values[0] = 0
    data = p.to_dict()
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    data["closeness"]["values"].clear()
    assert p.to_dict()["closeness"]["values"]


def test_rejected_inputs():
    graph = _graph(nx.cycle_graph(6))
    with pytest.raises(TypeError):
        distance_profile(None)
    for change in (
        dict(head=graph.tail),
        dict(x=graph.x[::-1]),
        dict(topology_hash="a" * 64),
        dict(metrics=replace(graph.metrics, bridges=((0, 1),))),
    ):
        with pytest.raises(ValueError):
            distance_profile(replace(graph, **change))
    with pytest.raises(ValueError, match="diameter"):
        distance_profile(replace(graph, metrics=replace(graph.metrics, diameter=2)))
    tail, head = _arcs(nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3)))
    th = topology_hash(graph.node_id, graph.edge_id, tail, head)
    gh = content_hash("graph", {"topology": th, "geometry": graph.geometry_hash})
    with pytest.raises(ValueError, match="Disconnected"):
        distance_profile(replace(graph, tail=tail, head=head, topology_hash=th, graph_hash=gh))


def test_one_bfs_per_source(monkeypatch):
    graph = _graph(nx.path_graph(11))
    calls = []
    original = distances._bfs

    def counted(adj, source, counts):
        calls.append(source)
        return original(adj, source, counts)

    monkeypatch.setattr(distances, "_bfs", counted)
    for name in ("closeness_centrality", "all_pairs_shortest_path_length", "diameter", "eccentricity"):
        monkeypatch.setattr(nx, name, lambda *a, **k: pytest.fail("repeated traversal"))
    graph_passport(graph)
    assert not calls
    p = distance_profile(graph)
    assert p.closeness.maximizer_ids == (5,) and p.distance_sums[-1] == 55
    assert calls == list(range(11))
