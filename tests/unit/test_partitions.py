"""Canonical node assignments and factory invariants."""

import json
import random
from dataclasses import FrozenInstanceError, replace
from itertools import permutations, product

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("networkx")
from transport_equilibrium.generation.topology import (
    GraphPartition, GraphSpec, generate_graph, make_graph, make_partition, planted_partition,
    graph_passport, distance_profile, centrality_profile, clustering_profile,
)


@pytest.fixture
def graph():
    return generate_graph(GraphSpec("grid", rows=2, cols=2), seed=42)


def test_all_four_node_partitions(graph):
    # Restricted growth strings independently encode canonical memberships.
    hashes = set()
    for labels in product(range(4), repeat=4):
        if any(x > 1 + max(labels[:i], default=-1) for i, x in enumerate(labels)):
            continue
        groups = tuple(tuple(i for i, x in enumerate(labels) if x == j)
                       for j in range(max(labels) + 1))
        expected = make_partition(graph, groups=groups)
        assert expected.groups == groups and expected.labels == labels
        hashes.add(expected.partition_hash)
        for order in permutations(groups):
            for variant in product(*(permutations(group) for group in order)):
                assert make_partition(graph, groups=variant) == expected
    assert len(hashes) == 15


@pytest.mark.parametrize("bad", [
    None, {0, 1}, iter([]), "abc", [range(4)], [{0, 1}], [np.arange(4)],
    [[True, 0, 2, 3]], [[0.0]], [["0"]], [[np.int64(0)]],
])
def test_type(graph, bad):
    with pytest.raises(TypeError):
        make_partition(graph, groups=bad)


@pytest.mark.parametrize("bad", [
    [], [()], [(0, 1, 2, 3), []], [[-1]], [[4]], [[0, 1, 2, 3, 0]],
    [[0, 1], [1, 2, 3]], [[0, 2, 3]],
])
def test_coverage(graph, bad):
    with pytest.raises(ValueError):
        make_partition(graph, groups=bad)


def test_immutable(graph):
    groups = [(2, 1), [3, 0]]
    p = make_partition(graph, groups=groups)
    groups[1].clear()
    assert p.groups == ((0, 3), (1, 2)) and p.labels == (0, 1, 1, 0)
    data = p.to_dict()
    assert data == dict(topology_hash=graph.topology_hash, partition_hash=p.partition_hash,
                        kind="custom", groups=[[0, 3], [1, 2]], labels=[0, 1, 1, 0], group_count=2)
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    data["groups"][0].clear()
    data["labels"].clear()
    assert p.to_dict()["groups"][0] == [0, 3] and p.to_dict()["labels"] == [0, 1, 1, 0]
    with pytest.raises(FrozenInstanceError):
        p.labels = ()
    with pytest.raises(TypeError):
        p.groups[0][0] = 9
    with pytest.raises(TypeError):
        GraphPartition()
    with pytest.raises(TypeError):
        GraphPartition(**data)
    for field in ("groups", "labels", "kind", "partition_hash", "topology_hash"):
        with pytest.raises(TypeError):
            replace(p, **{field: None})


@pytest.mark.parametrize("factory", [
    planted_partition, lambda g: make_partition(g, groups=None),
])
def test_graph_first(graph, factory):
    with pytest.raises(TypeError, match="Graph"):
        factory(None)
    for field in ("topology_hash", "geometry_hash", "graph_hash"):
        with pytest.raises(ValueError, match="hash"):
            factory(replace(graph, **{field: "0" * 64}))
    for change in (dict(degrees=(1,) * 4), dict(bridges=((0, 1),))):
        with pytest.raises(ValueError):
            factory(replace(graph, metrics=replace(graph.metrics, **change)))


@pytest.mark.parametrize("spec", [
    GraphSpec("grid", rows=2, cols=3), GraphSpec("radial", rings=2, spokes=5),
    *(GraphSpec("random", n=8, connections=13, planar=p) for p in (True, False, None)),
])
def test_no_planted(spec):
    assert planted_partition(generate_graph(spec, seed=42)) is None


def test_recipe():
    g = generate_graph(GraphSpec("clustered", cluster_sizes=(3, 4, 5)), seed=42)
    assert planted_partition(g).groups == ((0, 1, 2), (3, 4, 5, 6), (7, 8, 9, 10, 11))
    for sizes in ((4, 3, 5), (3, 4), (3, 2**50)):
        other = replace(g, spec=GraphSpec("clustered", cluster_sizes=sizes))
        with pytest.raises(ValueError):
            planted_partition(other)
        assert make_partition(other, groups=[list(range(12))]).group_count == 1
    with pytest.raises(ValueError):
        planted_partition(replace(g, spec=None))
    for bad in ((12,), (2, 10), (True, 11)):
        spec = replace(g.spec)
        object.__setattr__(spec, "cluster_sizes", bad)
        with pytest.raises(ValueError):
            planted_partition(replace(g, spec=spec))


def test_identity_and_purity():
    spec = GraphSpec("clustered", cluster_sizes=(8, 8))
    g = generate_graph(spec, seed=42)
    other = generate_graph(spec, seed=12)
    moved = make_graph(spec, 42, 0, 0, g.node_id, g.edge_id, g.tail, g.head, g.y, g.x)
    assert moved.geometry_hash != g.geometry_hash
    profiles = (graph_passport, distance_profile, centrality_profile, clustering_profile)
    before = [f(g).to_dict() for f in profiles]
    state, rng = random.getstate(), np.random.get_state()
    p = planted_partition(g)
    assert p.kind == "planted" and p.group_count == 2
    assert p.topology_hash == "01c3c607f7ee71db41deb089b33f9c68a268ff875e3c9551785d456a250af3d0"
    assert p.partition_hash == "283b3b19c5ea4a7d95cce28866b7501f40ad7d84d95238d6ad5bf5c7e4e8ae51"
    assert p.labels == (0,) * 8 + (1,) * 8
    assert planted_partition(other) == planted_partition(moved) == p
    assert make_partition(g, groups=[list(range(7)), list(range(7, 16))]).partition_hash != p.partition_hash
    assert random.getstate() == state
    new = np.random.get_state()
    assert rng[0] == new[0] and np.array_equal(rng[1], new[1]) and rng[2:] == new[2:]
    assert before == [f(g).to_dict() for f in profiles]
    with pytest.raises(ValueError, match="basic"):
        graph_passport(g, level="standard")
