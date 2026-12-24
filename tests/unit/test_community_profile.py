"""Cross-check every partition of small physical graphs with NetworkX."""

import json
from dataclasses import FrozenInstanceError, replace
from itertools import product
from statistics import pstdev

import pytest

nx = pytest.importorskip("networkx")
np = pytest.importorskip("numpy")
from transport_equilibrium.generation.topology import (
    CommunityConnection, CommunityDetail, CommunityProfile, CommunitySummary,
    GraphSpec, community_profile, generate_graph, make_partition, planted_partition,
)
from transport_equilibrium.generation.topology.metrics import communities


def grid(rows=2, cols=2):
    return generate_graph(GraphSpec("grid", rows=rows, cols=cols), seed=42)


def approx(x):
    return pytest.approx(x, rel=1e-12, abs=1e-12)


def check(g, groups):
    part = make_partition(g, groups=groups)
    p = community_profile(g, part)
    graph = nx.Graph(zip(g.tail.tolist(), g.head.tolist()))
    m, n = graph.number_of_edges(), len(graph)
    sets = list(map(set, part.groups))
    bridges = {tuple(sorted(e)) for e in nx.bridges(graph)}
    ext = tuple(sum(part.labels[u] != part.labels[v] for v in graph[u]) for u in range(n))
    assert p.external_degrees == ext
    expected = {}
    for i, nodes in enumerate(sets):
        d = p.groups[i]
        sub = graph.subgraph(nodes)
        cut = sorted(tuple(sorted(e)) for e in nx.edge_boundary(graph, nodes))
        exits = tuple(sorted(v for v in nodes if ext[v]))
        assert d.group_id == i and d.node_ids == tuple(sorted(nodes))
        assert d.size == len(nodes)
        assert d.internal_edges == sub.number_of_edges() == p.diagonal[i]
        assert d.boundary_edges == len(cut) == sum(ext[v] for v in nodes)
        assert d.degree_sum == nx.volume(graph, nodes)
        assert d.mean_internal_degree == approx(2 * sub.number_of_edges() / len(nodes))
        assert d.external_fraction == approx(len(cut) / d.degree_sum)
        assert d.connected == nx.is_connected(sub)
        assert d.component_count == nx.number_connected_components(sub)
        assert d.boundary_nodes == exits and d.boundary_node_count == len(exits)
        assert d.boundary_node_fraction == approx(len(exits) / len(nodes))
        assert d.boundary_bridges == tuple(e for e in cut if e in bridges)
        assert d.boundary_bridge_count == len(d.boundary_bridges)
        if len(nodes) == 1:
            assert d.internal_density is None and d.internal_density_reason == "singleton"
        else:
            assert d.internal_density == approx(nx.density(sub)) and d.internal_density_reason is None
        if cut:
            assert d.conductance == approx(nx.conductance(graph, nodes))
            assert d.exit_concentration == approx(max(ext[v] for v in nodes) / len(cut))
            assert d.conductance_reason is d.exit_concentration_reason is None
        else:
            assert d.exit_concentration is d.conductance is None
            assert d.exit_concentration_reason == "no_boundary_edges"
            assert d.conductance_reason == "zero_denominator"
        neighbors = []
        for j, other in enumerate(sets):
            if j == i:
                continue
            links = sorted(tuple(sorted(e)) for e in nx.edge_boundary(graph, nodes, other))
            if links:
                neighbors.append(j)
                if i < j:
                    expected[i, j] = tuple(links)
        assert d.neighbors == tuple(neighbors)
    assert [(c.source, c.target) for c in p.connections] == sorted(expected)
    for c in p.connections:
        assert c.roads == expected[c.source, c.target] and c.road_count == len(c.roads)
        assert c.bridges == tuple(e for e in c.roads if e in bridges)
    s = p.summary
    sizes = list(map(len, sets))
    assert s.group_count == len(sets)
    assert (s.min_size, s.max_size, s.singleton_count) == (min(sizes), max(sizes), sizes.count(1))
    assert s.disconnected_count == sum(not nx.is_connected(graph.subgraph(a)) for a in sets)
    assert s.mean_size == approx(n / len(sets)) and s.std_size == approx(pstdev(sizes))
    assert s.cv_size == approx(pstdev(sizes) / s.mean_size)
    assert s.largest_fraction == approx(max(sizes) / n)
    assert sum(p.diagonal) == s.intra_edges == m - s.inter_edges
    assert s.inter_edges == sum(map(len, expected.values())) == sum(ext) // 2
    assert sum(d.degree_sum for d in p.groups) == 2 * m
    assert s.inter_fraction == approx(s.inter_edges / m)
    assert s.inter_bridge_count == sum(e in bridges for edges in expected.values() for e in edges)
    for gamma in (0.25, 1, 3):
        q = community_profile(g, part, resolution=gamma)
        target = nx.community.modularity(graph, sets, weight=None, resolution=gamma)
        assert q.modularity == approx(target)
        assert q == replace(p, resolution=gamma, modularity=q.modularity)
        if len(sets) == 1:
            assert q.modularity == 1 - gamma and s.inter_edges == 0
        if len(sets) == n:
            assert q.modularity < 0 and s.inter_edges == m
    return p


@pytest.mark.parametrize("g,count", [(grid(1, 4), 15), (grid(), 15), (grid(1, 5), 52)])
def test_all_partitions(g, count):
    n = len(g.node_id)
    total = 0
    for labels in product(range(n), repeat=n):
        if all(x <= 1 + max(labels[:i], default=-1) for i, x in enumerate(labels)):
            check(g, [[v for v in range(n) if labels[v] == i] for i in range(max(labels) + 1)])
            total += 1
    assert total == count


def test_boundaries():
    p = check(grid(), [[0, 3], [1, 2]])
    assert p.summary.disconnected_count == 2
    assert p.connections[0].road_count == 4 and not p.connections[0].bridges
    assert p.summary.inter_bridge_count == 0
    p = check(grid(1, 5), [[0, 1, 3, 4], [2]])
    assert p.groups[1].exit_concentration == 1 and p.groups[1].boundary_edges == 2
    assert p.summary.inter_bridge_count == 2


def test_rings_and_json():
    g = generate_graph(GraphSpec("clustered", cluster_sizes=(8, 8)), seed=42)
    part = planted_partition(g)
    p = community_profile(g, part)
    assert isinstance(p, CommunityProfile)
    assert p.kind == "planted" and p.partition_hash == part.partition_hash
    assert p.topology_hash == g.topology_hash
    assert replace(p, kind="custom") == check(g, part.groups)
    assert p.diagonal == (8, 8) and p.connections[0].bridges == ((0, 12),)
    assert p.modularity == approx(15 / 34)
    assert all(d.conductance == approx(1 / 17) for d in p.groups)
    assert isinstance(p.summary, CommunitySummary)
    assert isinstance(p.groups[0], CommunityDetail)
    assert isinstance(p.connections[0], CommunityConnection)
    for obj, field in ((p, "kind"), (p.groups[0], "size"), (p.summary, "group_count"),
                       (p.connections[0], "roads")):
        data = obj.to_dict()
        assert json.loads(json.dumps(data, allow_nan=False)) == data
        with pytest.raises(FrozenInstanceError):
            setattr(obj, field, None)
    data = p.to_dict()
    data["connections"][0]["roads"][0].clear()
    assert p.to_dict()["connections"][0]["roads"] == [[0, 12]]


@pytest.mark.parametrize("gamma", [0, -1, float("inf"), float("nan"), 10**400, True, "1", None])
def test_resolution(gamma):
    g = grid()
    with pytest.raises((ValueError, TypeError)):
        community_profile(g, make_partition(g, groups=[[0, 1, 2, 3]]), resolution=gamma)


def test_integrity():
    g = grid()
    p = make_partition(g, groups=[[0, 1], [2, 3]])
    with pytest.raises(TypeError):
        community_profile(g, None)
    with pytest.raises(ValueError, match="topology"):
        community_profile(grid(1, 4), p)
    with pytest.raises(ValueError):
        community_profile(replace(g, metrics=replace(g.metrics, bridges=((0, 1),))), p)
    for field, value in (("labels", (False, 0, 1, 1)), ("labels", (0, 1, 0, 1)),
                         ("partition_hash", "0" * 64), ("kind", "other"),
                         ("groups", ((1, 0), (2, 3))), ("groups", ((0, 1), (1, 3)))):
        bad = make_partition(g, groups=p.groups)
        object.__setattr__(bad, field, value)
        with pytest.raises(ValueError):
            community_profile(g, bad)


def test_single_validation(monkeypatch):
    g = grid(10, 10)
    p = make_partition(g, groups=[[i] for i in range(100)])
    calls = []
    original = communities._validated_inputs

    def counted(graph):
        calls.append(1)
        return original(graph)

    monkeypatch.setattr(communities, "_validated_inputs", counted)
    monkeypatch.setattr(nx, "bridges", lambda *_: pytest.fail("extra bridge search"))
    result = community_profile(g, p)
    assert calls == [1]
    assert len(result.connections) == 180 and result.diagonal == (0,) * 100
