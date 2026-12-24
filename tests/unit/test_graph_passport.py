"""Independent small-graph checks for the derived basic passport."""

import json
import random
import sys
from dataclasses import FrozenInstanceError, replace
from itertools import combinations

import pytest

nx = pytest.importorskip("networkx")
np = pytest.importorskip("numpy")
from transport_equilibrium.core.hashing import content_hash
from transport_equilibrium.generation.hashes import frozen, geometry_hash, topology_hash
from transport_equilibrium.generation.topology import (
    Graph,
    GraphSpec,
    GraphPassport,
    Metrics,
    generate_graph,
    graph_passport,
    make_graph,
)


def graph_of(g, coords=None):
    n = len(g)
    coords = coords if coords is not None else [(i, i * i) for i in range(n)]
    roads = sorted(tuple(sorted(e)) for e in g.edges)
    arcs = [a for u, v in roads for a in ((u, v), (v, u))]
    tail, head = zip(*arcs)
    x, y = zip(*coords)
    return make_graph(
        GraphSpec("random", n=n, connections=len(roads)),
        42,
        0,
        0,
        *(frozen(a, "<i8") for a in (range(n), range(len(arcs)), tail, head)),
        frozen(x, "<f8"),
        frozen(y, "<f8"),
    )


def test_single():
    p = graph_passport(graph_of(nx.path_graph(2)))
    assert isinstance(p, GraphPassport) and (p.passport_version, p.level) == (1, "basic")
    assert p.general_fill == p.planar_fill
    assert (p.general_fill.lower, p.general_fill.upper, p.general_fill.fraction, p.general_fill.reason) == (
        1,
        1,
        None,
        "zero_range",
    )
    assert p.bridge_details[0].impact == 1 and p.bridge_fraction == 1
    assert p.articulation_points == () and p.r2 == 0 and p.degree_stats.fraction_2 == 0


def test_chain():
    p = graph_passport(graph_of(nx.path_graph(5), [(i, 0) for i in range(5)]))
    assert p.bridge_count == 4 and p.articulation_count == 3
    assert p.bridge_free_component_sizes == (1,) * 5 and p.protected_pairs == 0
    assert p.max_bridge_impact == 0.6 and p.cyclic_vertex_fraction == p.cyclic_road_fraction == 0
    assert p.geometry.height == p.geometry.area == 0 and p.geometry.width == 4
    assert p.geometry.aspect_ratio is p.geometry.nodes_per_area is None
    assert dict(p.geometry.undefined_reasons) == {
        "aspect_ratio": "zero_height",
        "nodes_per_area": "zero_area",
    }


@pytest.mark.parametrize("center", [0, 3])
def test_star(center):
    g = nx.relabel_nodes(nx.star_graph(4), {0: center, center: 0})
    p = graph_passport(graph_of(g))
    (point,) = p.articulation_points
    assert (point.node_id, point.component_count) == (center, 4)
    assert p.max_bridge_impact == 0.4 and p.articulation_fraction == 0.2
    s = p.degree_stats
    assert (s.fraction_1, s.fraction_ge4, s.histogram) == (0.8, 0.2, ((1, 4), (4, 1)))
    assert s.mean == 1.6 and s.std == pytest.approx(1.2) and s.cv == pytest.approx(0.75)


def test_cycle_and_cut_vertex_without_bridge():
    p = graph_passport(graph_of(nx.cycle_graph(4)))
    assert p.cycle_rank == 1 and p.degree_stats.cv == 0 and p.protected_pairs == p.total_pairs == 6
    assert p.cyclic_road_fraction == p.cyclic_vertex_fraction == 1
    assert not p.articulation_points and not p.bridge_details and p.max_bridge_impact == 0
    p = graph_passport(graph_of(nx.windmill_graph(2, 3)))
    (point,) = p.articulation_points
    assert p.r2 == 1 and not p.bridge_count and point.component_count == 2


def test_even_median_and_fill():
    p = graph_passport(graph_of(nx.path_graph(4)))
    assert p.degree_stats.median == 1.5
    p = graph_passport(graph_of(nx.complete_graph(5)))
    assert p.general_fill.fraction == 1
    scale = p.planar_fill
    assert scale.lower is scale.upper is scale.fraction is None and scale.reason == "nonplanar"
    p = graph_passport(graph_of(nx.cycle_graph(5)))
    assert (p.general_fill.lower, p.general_fill.upper, p.general_fill.fraction) == (4, 10, 1 / 6)
    assert (p.planar_fill.lower, p.planar_fill.upper, p.planar_fill.fraction) == (4, 9, 1 / 5)


def test_spec_examples():
    def case(edges):
        g = nx.Graph()
        g.add_edges_from(tuple(map(int, p)) for p in edges.split())
        return graph_passport(graph_of(g))

    a = case("01 05 15 14 23 24 34")
    b = case("01 12 23 04 45 35 14")
    for p in (a, b):
        m = p.metrics
        assert m.degrees == (2, 3, 2, 2, 3, 2)
        assert (m.num_nodes, m.num_undirected_pairs, m.num_directed_edges, m.density) == (6, 7, 14, 7 / 15)
        assert m.diameter == 3 and p.cycle_rank == 2 and p.total_pairs == 15
        assert (p.component_count, p.isolated_count, p.unreachable_pairs) == (1, 0, 0)
    assert [v.node_id for v in a.articulation_points] == [1, 4] and b.articulation_count == 0
    assert a.metrics.bridges == ((1, 4),) and b.metrics.bridges == ()
    assert a.bridge_free_component_sizes == (3, 3) and b.bridge_free_component_sizes == (6,)
    assert (a.r2, b.r2, a.max_bridge_impact, b.max_bridge_impact) == (0.4, 1, 0.6, 0)
    assert a.cyclic_road_fraction == pytest.approx(6 / 7) and a.cyclic_vertex_fraction == 1


def test_independent_removal_and_unit_edge_cuts():
    graphs = [g for g in nx.graph_atlas_g() if 2 <= len(g) <= 5 and nx.is_connected(g)]
    graphs.extend([nx.barbell_graph(3, 2), nx.balanced_tree(2, 2), nx.windmill_graph(3, 3)])
    for g in graphs:
        p = graph_passport(graph_of(g))
        bridges = {}
        for u, v in g.edges:
            h = g.copy()
            h.remove_edge(u, v)
            sizes = sorted(map(len, nx.connected_components(h)))
            if len(sizes) > 1:
                bridges[min(u, v), max(u, v)] = sizes
        assert tuple(sorted(bridges)) == p.metrics.bridges
        for b in p.bridge_details:
            small, big = bridges[b.u, b.v]
            assert (b.smaller_size, b.larger_size, b.separated_pairs) == (small, big, small * big)
            assert b.impact == small * big / p.total_pairs
        cuts = {}
        for u in g.nodes:
            h = g.copy()
            h.remove_node(u)
            count = nx.number_connected_components(h)
            if count > 1:
                cuts[u] = count
        assert {a.node_id: a.component_count for a in p.articulation_points} == cuts
        h = g.copy()
        h.remove_edges_from(bridges)
        assert p.bridge_free_component_sizes == tuple(
            sorted(map(len, nx.connected_components(h)), reverse=True)
        )
        assert p.cyclic_vertex_fraction == sum(h.degree(u) > 0 for u in h) / len(g)
        assert p.bridge_fraction == len(bridges) / g.number_of_edges()
        nx.set_edge_attributes(g, 1, "capacity")
        k = sum(nx.minimum_cut_value(g, u, v) >= 2 for u, v in combinations(g, 2))
        assert p.protected_pairs == k and p.r2 == k / p.total_pairs


def test_layout():
    g = nx.cycle_graph(4)
    a = graph_passport(graph_of(g, [(0, 0), (3, 0), (3, 4), (0, 4)]))
    b = graph_passport(graph_of(g, [(0, 0), (3, 4), (3, 0), (0, 4)]))
    assert (a.metrics.geometric_crossings, b.metrics.geometric_crossings) == (0, 1)
    assert a.metrics.planar_underlying_graph and b.metrics.planar_underlying_graph
    assert a.topology_hash == b.topology_hash and a.graph_hash != b.graph_hash
    assert (
        replace(
            a,
            geometry=b.geometry,
            metrics=replace(a.metrics, geometric_crossings=1),
            geometry_hash=b.geometry_hash,
            graph_hash=b.graph_hash,
        )
        == b
    )
    s = a.geometry
    assert s.coordinate_unit == "synthetic" and (s.width, s.height, s.area, s.aspect_ratio) == (
        3,
        4,
        12,
        0.75,
    )
    assert s.nodes_per_area == 4 / 12 and s.mean_length == 3.5 and s.max_length == 4
    assert s.length_cv == pytest.approx(1 / 7)


@pytest.mark.parametrize("scale", [1e-250, 1e250, 5e-324, 5e307])
def test_extreme_lengths(scale):
    g = graph_of(nx.path_graph(3), [(0, 0), (scale, 0), (3 * scale, 0)])
    s = graph_passport(g).geometry
    assert s.length_cv == pytest.approx(1 / 3)
    assert s.max_length / scale == pytest.approx(2)
    assert s.mean_length > 0


@pytest.mark.parametrize(
    "coords,field",
    [
        ([(-1e308, 0), (1e308, 0)], "width"),
        ([(0, 0), (1e200, 1e200)], "area"),
        ([(0, 0), (1e-200, 1e-200)], "area"),
        ([(0, 0), (1, 1e-308)], "nodes_per_area"),
        ([(0, 0), (1e250, 1e-200)], "aspect_ratio"),
    ],
)
def test_geometry_diagnostic(coords, field):
    with pytest.raises(ValueError, match=field):
        graph_passport(graph_of(nx.path_graph(2), coords))


def test_nearly_equal_lengths():
    longer = float(np.nextafter(1.0, 2.0))
    g = graph_of(nx.path_graph(3), [(-1.0, 0), (0, 0), (longer, 0)])
    cv = graph_passport(g).geometry.length_cv
    assert cv > 0 and cv == pytest.approx((longer - 1) / (longer + 1), abs=0, rel=1e-14)


def test_immutable_and_pure():
    g = generate_graph(GraphSpec("clustered", cluster_sizes=(4, 5, 4)), seed=42)
    arrays = (g.node_id, g.edge_id, g.tail, g.head, g.x, g.y)
    before = [a.tobytes() for a in arrays]
    state = random.getstate()
    numpy_state = np.random.get_state()
    p = graph_passport(g)
    assert p == graph_passport(g) and state == random.getstate()
    after = np.random.get_state()
    assert (
        after[0] == numpy_state[0]
        and np.array_equal(after[1], numpy_state[1])
        and after[2:] == numpy_state[2:]
    )
    assert before == [a.tobytes() for a in arrays] and all(not a.flags.writeable for a in arrays)
    with pytest.raises(FrozenInstanceError):
        p.level = "other"
    with pytest.raises(FrozenInstanceError):
        p.bridge_details[0].u = 7
    with pytest.raises(TypeError):
        p.metrics.degrees[0] = 0
    record = p.to_dict()
    assert json.loads(json.dumps(record, allow_nan=False)) == record
    record["degree_stats"]["histogram"].clear()
    assert p.to_dict()["degree_stats"]["histogram"]


@pytest.mark.parametrize("level", ["standard", "extended", "unknown", None, True])
def test_level(level):
    with pytest.raises(ValueError, match="basic"):
        graph_passport(graph_of(nx.path_graph(2)), level=level)


def test_invalid_input():
    g = graph_of(nx.path_graph(4))
    with pytest.raises(TypeError):
        graph_passport(None)
    for changes in (
        dict(x=g.x[:-1]),
        dict(x=np.full(4, np.nan)),
        dict(x=g.x[::-1]),
        dict(edge_id=g.edge_id.astype("i4")),
        dict(head=g.tail),
        dict(graph_hash="a" * 64),
        dict(topology_hash="c" * 64),
        dict(geometry_hash="d" * 64),
        dict(metrics=replace(g.metrics, bridges=())),
        dict(metrics=replace(g.metrics, degrees=(1,) * 4)),
        dict(metrics=replace(g.metrics, diameter=0)),
        dict(metrics=replace(g.metrics, strongly_connected=False)),
    ):
        with pytest.raises(ValueError):
            graph_passport(replace(g, **changes))


def test_no_recursion_or_expensive_revalidation(monkeypatch):
    # Construct a known path directly so the legacy diameter/crossing routines aren't benchmarked.
    n = 4096
    e = 2 * (n - 1)
    node = frozen(range(n), "<i8")
    edge = frozen(range(e), "<i8")
    tail = frozen((np.arange(e) + 1) // 2, "<i8")
    head = frozen(tail[np.arange(e) ^ 1], "<i8")
    x = frozen(range(n), "<f8")
    y = frozen(np.zeros(n), "<f8")
    th = topology_hash(node, edge, tail, head)
    gh = geometry_hash(node, x, y)
    metrics = Metrics(
        n,
        n - 1,
        e,
        2 / n,
        (1,) + (2,) * (n - 2) + (1,),
        tuple((i, i + 1) for i in range(n - 1)),
        n - 1,
        True,
        True,
        0,
    )
    g = Graph(
        GraphSpec("grid", rows=1, cols=n),
        42,
        0,
        0,
        node,
        edge,
        tail,
        head,
        x,
        y,
        metrics,
        th,
        gh,
        content_hash("graph", {"topology": th, "geometry": gh}),
    )
    import transport_equilibrium.generation.topology as topology

    for module, name in (
        (nx, "diameter"),
        (nx, "check_planarity"),
        (nx, "all_pairs_shortest_path_length"),
        (topology, "validate_geometry"),
        (topology, "generate_graph"),
        (topology, "make_graph"),
    ):
        monkeypatch.setattr(module, name, lambda *a, **kw: pytest.fail("expensive recalculation"))
    limit = sys.getrecursionlimit()
    p = graph_passport(g)
    assert sys.getrecursionlimit() == limit
    assert p.bridge_count == n - 1 and p.articulation_count == n - 2 and p.r2 == 0
