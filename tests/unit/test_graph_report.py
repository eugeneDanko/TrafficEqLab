"""Report composition is lazy and preserves each public profile."""

import json
from dataclasses import FrozenInstanceError, replace
from itertools import product
from unittest.mock import Mock

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("networkx")
from transport_equilibrium.generation.topology import (
    GraphReport, GraphSpec, centrality_profile, clustering_profile, community_profile,
    describe_graph, distance_profile, generate_graph, graph_passport, make_partition,
    planted_partition, report,
)

FLAGS = ("distances", "centrality", "clustering", "communities")
ALL = dict.fromkeys(FLAGS, True)
RINGS = GraphSpec("clustered", cluster_sizes=(8, 8))
GRID = GraphSpec("grid", rows=4, cols=4)


@pytest.mark.parametrize("spec", [
    GRID, RINGS, GraphSpec("radial", rings=2, spokes=5),
    GraphSpec("random", n=8, connections=13), GraphSpec("grid", rows=1, cols=2),
])
def test_direct_profiles(spec):
    g = generate_graph(spec, seed=42)
    p = describe_graph(g, **ALL)
    part = planted_partition(g)
    expected = dict(
        basic=graph_passport(g), distances=distance_profile(g), centrality=centrality_profile(g),
        clustering=clustering_profile(g), communities=community_profile(g, part) if part else None,
    )
    for name, value in expected.items():
        assert getattr(p, name) == value
    data = p.to_dict()
    assert data == {
        **{name: value.to_dict() if value is not None else None for name, value in expected.items()},
        "communities_reason": None if part else "no_partition",
    }
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    data["basic"]["metrics"]["degrees"].clear()
    data["centrality"]["edges"]["road_endpoints"][0].clear()
    assert p.to_dict()["basic"]["metrics"]["degrees"]
    assert len(p.to_dict()["centrality"]["edges"]["road_endpoints"][0]) == 2
    if len(g.node_id) == 2:
        assert p.centrality.nodes.normalization_reason == "zero_denominator"
        assert p.clustering.girth_reason == "acyclic"
    with pytest.raises(FrozenInstanceError):
        p.basic = None
    with pytest.raises(ValueError, match="basic"):
        graph_passport(g, level="standard")


def test_switches(monkeypatch):
    g = generate_graph(RINGS, seed=42)
    functions = ("distance_profile", "centrality_profile", "clustering_profile",
                 "community_profile", "planted_partition", "graph_passport")
    spies = [Mock(wraps=getattr(report, name)) for name in functions]
    for name, spy in zip(functions, spies):
        monkeypatch.setattr(report, name, spy)
    for flags in product((False, True), repeat=4):
        for spy in spies:
            spy.reset_mock()
        p = describe_graph(g, **dict(zip(FLAGS, flags)))
        assert isinstance(p, GraphReport)
        assert [s.call_count for s in spies] == [*map(int, flags), int(flags[-1]), 1]
        assert tuple(getattr(p, key) is not None for key in FLAGS) == flags
        assert p.communities_reason == (None if flags[-1] else "disabled")
    basic = describe_graph(g)
    assert basic.communities_reason == "disabled"
    assert all(basic.to_dict()[key] is None for key in FLAGS)


@pytest.mark.parametrize("flag", FLAGS)
@pytest.mark.parametrize("bad", [0, 1, None, "true", np.bool_(True)])
def test_bad_flags(flag, bad):
    with pytest.raises(TypeError, match=flag):
        describe_graph(generate_graph(GRID, seed=42), **{flag: bad})


def test_areas(monkeypatch):
    g = generate_graph(RINGS, seed=42)
    p = describe_graph(g, communities=True)
    assert p.basic.metrics.num_nodes == 16 and p.basic.metrics.num_undirected_pairs == 17
    assert p.basic.bridge_count == p.communities.summary.inter_bridge_count == 1
    assert p.communities.modularity == pytest.approx(15 / 34)
    grid = generate_graph(GRID, seed=42)
    assert describe_graph(grid, communities=True).communities_reason == "no_partition"
    monkeypatch.setattr(report, "planted_partition", lambda *_: pytest.fail("unused fallback"))
    for graph in (g, grid):
        part = make_partition(graph, groups=[list(range(16))])
        custom = describe_graph(graph, communities=True, partition=part)
        assert custom.communities.kind == "custom"
        assert custom.communities.summary.group_count == 1
        with pytest.raises(ValueError, match="communities"):
            describe_graph(graph, partition=part)
    with pytest.raises(ValueError, match="topology"):
        describe_graph(g, communities=True, partition=part)
    object.__setattr__(part, "partition_hash", "bad")
    with pytest.raises(ValueError):
        describe_graph(grid, communities=True, partition=part)


def test_errors():
    g = generate_graph(RINGS, seed=42)
    with pytest.raises(ValueError):
        describe_graph(replace(g, graph_hash="bad"))
    wrong = replace(g, spec=GraphSpec("clustered", cluster_sizes=(7, 9)))
    assert describe_graph(wrong).communities_reason == "disabled"
    with pytest.raises(ValueError, match="recipe"):
        describe_graph(wrong, communities=True)
