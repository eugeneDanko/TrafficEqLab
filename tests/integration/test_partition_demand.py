"""Intercluster demand consumes canonical groups after a topology check."""

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("networkx")
from transport_equilibrium.generation.demand import DemandSpec, generate_demand
from transport_equilibrium.generation.topology import (
    GraphSpec, generate_graph, make_partition, planted_partition,
)


def _spec(groups):
    return DemandSpec("intercluster", q=4800, active_pairs=240, strength=3, clusters=groups)


def _demand(graph, partition):
    if partition.topology_hash != graph.topology_hash or partition.group_count < 2:
        raise ValueError("Incompatible partition")
    return generate_demand(graph, _spec(partition.groups), seed=42)


def test_intercluster():
    graph = generate_graph(GraphSpec("clustered", cluster_sizes=(8, 8)), seed=42)
    planted = planted_partition(graph)
    manual = make_partition(graph, groups=[list(range(15, 7, -1)), list(range(8))])
    assert planted.partition_hash == manual.partition_hash and manual.kind == "custom"
    reference = generate_demand(graph, _spec((tuple(range(8)), tuple(range(8, 16)))), seed=42)
    for p in (manual, planted):
        demand = _demand(graph, p)
        assert np.array_equal(demand.matrix, reference.matrix)
        assert demand.demand_hash == reference.demand_hash
        assert abs(demand.matrix[:8, 8:].sum() - 2299.811726784686) < 1e-8
    other = generate_graph(GraphSpec("grid", rows=4, cols=4), seed=42)
    assert make_partition(other, groups=planted.groups).partition_hash != planted.partition_hash
    with pytest.raises(ValueError, match="Incompatible"):
        _demand(other, planted)
    one = make_partition(graph, groups=[list(range(16))])
    with pytest.raises(ValueError, match="Incompatible"):
        _demand(graph, one)
    with pytest.raises(ValueError, match="Intercluster"):
        _spec(one.groups)
