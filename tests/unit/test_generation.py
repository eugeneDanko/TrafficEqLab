import random

import pytest

np = pytest.importorskip("numpy")
nx = pytest.importorskip("networkx")

from transport_equilibrium.generation import BprSpec, GraphSpec, generate_bpr, generate_graph, generate_unique
from transport_equilibrium.generation.hashes import fingerprint
from transport_equilibrium.generation.topology import validate_geometry, validate_topology


def test_vectors():
    graph = generate_graph(GraphSpec("grid", rows=1, cols=2), seed=42)
    profile = generate_bpr(graph, BprSpec(), seed=42)
    assert (graph.topology_hash, graph.geometry_hash, graph.graph_hash, profile.bpr_hash,
            profile.network_hash) == (
        "499b2ed742d68d08d93b96658acae5df6e3d715b86791501ab7a67f6bec370a6",
        "1c2d855fdec82b60b787af70009969826a2eea6bfd6967fb88fb7fdfce010eb7",
        "fe5139d19cf9c1271c6a07fe6df5f34537f934b51766540c3a9300e0c15e0287",
        "1ae30ceb8473d3e98f03e7fd6fec66f8e3924c0f2a0216e39b6f0178f8778415",
        "eb9c130ba9fb6ba7fbf04749e4b76962e8bee3f18402342330c94a1b66271cec",
    )
    for array in (graph.x, graph.tail, profile.t0, profile.capacity):
        with pytest.raises(ValueError):
            array.flags.writeable = True


def test_layout():
    a = np.arange(12, dtype="<i8").reshape(3, 4)
    def f(value):
        return fingerprint("v", value, "index")
    assert f(a) == f(a.astype(">i8")) == f(np.asfortranarray(a))
    assert f(a) != f(a.reshape(4, 3)) != f(a.astype("<i4"))
    assert f(a) != fingerprint("v", a, "min")


@pytest.mark.parametrize("spec,n,m,bridges", [
    (GraphSpec("grid", rows=3, cols=4), 12, 17, 0),
    (GraphSpec("grid", rows=1, cols=2), 2, 1, 1),
    (GraphSpec("radial", rings=2, spokes=5), 11, 20, 0),
    (GraphSpec("clustered", cluster_sizes=(4, 5, 4)), 13, 15, 2),
])
def test_fixed(spec, n, m, bridges):
    g = generate_graph(spec, seed=0)
    assert g.graph_hash == generate_graph(spec, seed=9, candidate=123).graph_hash
    stats = g.metrics
    assert (stats.num_nodes, stats.num_undirected_pairs, stats.num_directed_edges) == (n, m, 2*m)
    assert len(stats.bridges) == bridges
    assert sum(stats.degrees) == 2*m and stats.density == 2*m/(n*(n-1))
    assert stats.strongly_connected and stats.planar_underlying_graph
    assert stats.geometric_crossings == 0
    assert stats.diameter == nx.diameter(nx.Graph(list(zip(g.tail.tolist(), g.head.tolist()))))
    assert g.tail[::2].tolist() == g.head[1::2].tolist()
    with pytest.raises(ValueError):
        generate_unique(spec, count=2, seed=0)


@pytest.mark.parametrize("n,m,requirement", [
    (2, 1, True), (2, 1, None), (3, 3, True), (4, 6, True),
    (20, 19, True), (20, 27, True), (20, 54, True),
    (5, 10, False), (6, 9, False), (11, 14, False), (10, 45, None),
])
def test_random(n, m, requirement):
    spec = GraphSpec("random", n=n, connections=m, planar=requirement)
    for seed in range(3):
        g = generate_graph(spec, seed=seed)
        assert len(g.edge_id) == 2*m
        if requirement is not None:
            assert g.metrics.planar_underlying_graph is requirement
        if requirement:
            assert g.metrics.geometric_crossings == 0


@pytest.mark.parametrize("params", [
    dict(n=1, connections=0), dict(n=2, connections=2), dict(n=3, connections=1),
    dict(n=4, connections=6, planar=False), dict(n=5, connections=9, planar=False),
    dict(n=6, connections=8, planar=False), dict(n=7, connections=9, planar=False),
    dict(n=20, planar=True, connections=55), dict(n=3, connections=True),
    dict(n=4, range_fraction=-1), dict(n=4, maximum_fraction=0.1), dict(n=2, planar=1, connections=1),
    dict(n=4, connections=3, maximum_fraction=1), dict(n=3, range_fraction=float("nan")), dict(n=3),
    dict(n=4, range_fraction=1, max_attempts=0),
])
def test_reject(params):
    with pytest.raises(ValueError):
        GraphSpec("random", **params)


def test_rounding_and_attempts():
    assert GraphSpec("random", n=20, planar=True, maximum_fraction=.5).target() == 27
    assert GraphSpec("random", n=4, range_fraction=.5).target() == 5
    assert GraphSpec("random", n=3, maximum_fraction=0.5).target() == 2
    assert GraphSpec("random", n=5, range_fraction=0).target() == 4
    spec = GraphSpec("random", n=2, connections=1, max_attempts=2)
    with pytest.raises(ValueError):
        generate_unique(spec, count=2, seed=1)
    with pytest.raises(ValueError):
        generate_graph(spec, seed=1, attempt=2)


def test_structure_and_geometry_are_separate():
    g = generate_graph(GraphSpec("grid", rows=2, cols=2), seed=0)
    base = validate_topology(g.node_id, g.edge_id, g.tail, g.head)
    assert nx.check_planarity(base)[0]
    assert validate_geometry(base, g.x, np.array([0., 1., 1., 0.])) == 1
    with pytest.raises(ValueError):
        validate_topology(g.node_id, g.edge_id[::-1], g.tail, g.head)
    with pytest.raises(ValueError):
        validate_topology(g.node_id, g.edge_id, g.head, g.tail)
    for y in (np.zeros(4), np.full(4, np.inf)):
        with pytest.raises(ValueError):
            validate_geometry(base, g.x, y)


def test_candidate_addresses():
    spec = GraphSpec("random", n=12, range_fraction=0.6)
    py, numpy = random.getstate(), np.random.get_state()
    def sample(index, seed=2**64-1):
        g = generate_graph(spec, seed=seed, candidate=index)
        p = generate_bpr(g, BprSpec("random"), seed=seed, candidate=index)
        return g.topology_hash, g.geometry_hash, p.bpr_hash
    a = {i: sample(i) for i in [3, 1, 2]}
    assert a == {i: sample(i) for i in [1, 2, 3]}
    assert a[1][0] != sample(1, 3)[0]
    assert len({v[0] for v in a.values()}) == 3
    assert random.getstate() == py
    for old, new in zip(numpy, np.random.get_state()):
        assert np.array_equal(old, new)


@pytest.mark.parametrize("scenario", ["constant", "road_classes", "random", "bottleneck"])
def test_bpr(scenario):
    g = generate_graph(GraphSpec("grid", rows=3, cols=2), seed=0)
    for sym in (True, False):
        spec = BprSpec(scenario, symmetric=sym, bottleneck_edges=(2,) if scenario == "bottleneck" else ())
        p = generate_bpr(g, spec, seed=7)
        assert len(p.t0) == len(g.head)
        assert np.all(p.t0 > 0) and np.all(p.capacity > 0)
        assert np.all(p.alpha >= 0) and np.all(p.beta >= 1)
        assert np.array_equal(p.capacity[::2], p.capacity[1::2]) == sym
        if scenario == "bottleneck":
            assert p.selected_edges == ((2, 3) if sym else (2,))
            assert p.capacity[2] == 480


@pytest.mark.parametrize("params", [
    dict(t0=0), dict(capacity=-1), dict(alpha=-0.1), dict(beta=0.9), dict(beta=float("inf")),
    dict(t0=True), dict(variation=float("nan")), dict(classes=((1, 1, 1, 0),)),
    dict(scenario="bottleneck"), dict(scenario="bottleneck", bottleneck_edges=(1, 1)),
])
def test_bad_bpr(params):
    with pytest.raises(ValueError):
        BprSpec(**params)
