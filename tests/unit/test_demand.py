import random

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("networkx")

from transport_equilibrium.generation import GraphSpec, generate_graph
from transport_equilibrium.generation.demand import (
    DemandSpec, demand_from_matrix, generate_demand, generate_pair,
)


@pytest.fixture
def graph():
    return generate_graph(GraphSpec("grid", rows=3, cols=3), seed=1)


def test_weighting(graph):
    def demand(pattern, **options):
        spec = DemandSpec(pattern, 720, active_fraction=1, **options)
        return generate_demand(graph, spec, seed=10)

    uniform = demand("uniform")
    assert uniform.metrics.active_pairs == 72 and uniform.metrics.active_fraction == 1
    assert uniform.metrics.concentration == pytest.approx(1/72)
    assert uniform.metrics.asymmetry == 0
    assert uniform.metrics.departures == uniform.metrics.arrivals == (80.,)*9
    inward = demand("to_center")
    outward = demand("from_center", center=4)
    assert inward.metrics.arrivals[4] > 4*uniform.metrics.arrivals[4]
    assert np.allclose(inward.matrix.T, outward.matrix)
    assert outward.metrics.asymmetry > 0
    short = demand("distance_decay")
    assert short.metrics.mean_distance < uniform.metrics.mean_distance
    groups = ((0, 1, 2), (3, 4, 5), (6, 7, 8))
    clusters = demand("intercluster", clusters=groups)
    assert clusters.matrix[0, 4] > 15*clusters.matrix[0, 1]
    assert clusters.metrics.concentration > uniform.metrics.concentration
    assert demand("uniform", spread=1).metrics.concentration > uniform.metrics.concentration


def test_support_bias_and_pair(graph):
    spec = DemandSpec("to_center", 100, active_pairs=8, strength=100, center=4)
    result = generate_pair(graph, spec, seed=4, evening_q=250)
    a, b = result.morning, result.evening
    assert np.count_nonzero(a.matrix[:, 4]) == 8
    assert a.q == pytest.approx(100) and b.q == pytest.approx(250)
    assert np.allclose(b.matrix, 2.5*a.matrix.T)
    assert b.transpose_of == a.demand_hash
    same = generate_pair(graph, spec, seed=4, evening_q=100)
    assert np.array_equal(same.evening.matrix, a.matrix.T)
    with pytest.raises(ValueError):
        generate_pair(graph, spec, seed=1, evening_q=0)


def test_addresses_and_scaling(graph):
    def make(i, q, spread=0.4):
        spec = DemandSpec("uniform", q, active_fraction=.25, spread=spread)
        return generate_demand(graph, spec, seed=2**64-1, candidate=i)
    py, numpy = random.getstate(), np.random.get_state()
    values = {i: make(i, 100) for i in [3, 1, 2]}
    assert len({d.demand_hash for d in values.values()}) == 3
    for i in [2, 1, 3]:
        a, b = values[i], make(i, 530)
        assert a.metrics.active_pairs == 18
        assert np.array_equal(a.matrix > 0, make(i, 100, 2).matrix > 0)
        assert np.allclose(a.matrix/100, b.matrix/530)
        assert a.demand_hash != b.demand_hash
        assert a.demand_hash == make(i, 100).demand_hash
        assert not a.matrix.diagonal().any()
        assert a.matrix.dtype == np.dtype("<f8")
        with pytest.raises(ValueError):
            a.matrix.flags.writeable = True
    assert py == random.getstate()
    for before, after in zip(numpy, np.random.get_state()):
        assert np.array_equal(before, after)


def test_zero_and_half_up(graph):
    zero = generate_demand(graph, DemandSpec("uniform", 0, active_pairs=0), seed=1)
    assert not zero.matrix.any() and zero.metrics.mean_distance == 0
    assert demand_from_matrix(graph, np.zeros((9, 9))).demand_hash == zero.demand_hash
    assert DemandSpec("uniform", 1, active_fraction=0.25).count(3) == 2


@pytest.mark.parametrize("kwargs", [
    dict(active_pairs=-1), dict(active_pairs=True), dict(active_pairs=73), dict(active_fraction=1.1),
    dict(active_pairs=0), dict(active_fraction=.001), dict(active_pairs=1, active_fraction=1), {},
    dict(active_pairs=2, spread=float("nan")), dict(active_pairs=2, strength=-1), dict(active_pairs=1, center=0),
])
def test_bad_specs(graph, kwargs):
    with pytest.raises(ValueError):
        generate_demand(graph, DemandSpec("uniform", 20, **kwargs), seed=0)


@pytest.mark.parametrize("groups", [(), ((0,), (1,)), ((0, 0), tuple(range(1, 9))), ((0,), tuple(range(1, 10)))])
def test_clusters(graph, groups):
    with pytest.raises(ValueError):
        generate_demand(graph, DemandSpec("intercluster", 10, active_pairs=2, clusters=groups), seed=1)


@pytest.mark.parametrize("q", [0, -1, True, float("nan"), float("inf")])
def test_bad_totals(q):
    with pytest.raises(ValueError):
        DemandSpec("uniform", q, active_pairs=1)


def test_explicit_matrix(graph):
    m = np.zeros((9, 9))
    m[0, 1] = 100
    d = demand_from_matrix(graph, m)
    m[0, 1] = 5
    assert d.q == 100 and d.matrix[0, 1] == 100
    for bad in (np.eye(9), np.ones((8, 8)), m < 0, -m, np.full_like(m, np.nan), np.full_like(m, np.inf)):
        with pytest.raises(ValueError):
            demand_from_matrix(graph, bad)
