"""Named numerical controls from the model evaluation specification."""

from math import sqrt
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("networkx")

from transport_equilibrium.metrics import aggregate_errors, flow_errors, physical_metrics
from transport_equilibrium.generation import GraphSpec, BprSpec, generate_graph, generate_bpr
from transport_equilibrium.generation.demand import demand_from_matrix
from transport_equilibrium.equilibrium import solve, SolverSettings


def test_two_weightings():
    a = flow_errors([10, 0], [13, 1], [10, 20])
    b = flow_errors([6, 0, 6, 0], [6, 0, 10, 0], [10]*4)
    m = aggregate_errors([a, b])
    assert (m.samples, m.edges) == (2, 6)
    assert (m.mae_smp, m.rmse_smp, m.mae_edge, m.rmse_edge, m.mae_load_smp) == pytest.approx(
        (1.5, (sqrt(5)+2)/2, 4/3, sqrt(26/6), .1375))
    assert m == aggregate_errors(iter([b, a]))
    m = aggregate_errors([flow_errors([0]*n, [v]*n, [1]*n) for n, v in ((2, 1), (6, 3))])
    assert (m.mae_smp, m.rmse_smp, m.mae_edge, m.rmse_edge) == pytest.approx((2, 2, 2.5, sqrt(7)))
    assert flow_errors([0], [-1], [10]).mae == 1
    with pytest.raises(ValueError):
        aggregate_errors([])


def test_wrong_vectors():
    for value in ([], 1, None, [[1]], [[1, 2]], [np.inf, 1], [1, np.nan], [1, True], [1, 2j]):
        for i in range(3):
            args = [[1, 2]]*3
            args[i] = value
            with pytest.raises(ValueError):
                flow_errors(*args)
    with pytest.raises(ValueError):
        flow_errors([1], [1], [0])


def network(rows=1, cols=4):
    graph = generate_graph(GraphSpec("grid", rows=rows, cols=cols), seed=42)
    return graph, generate_bpr(graph, BprSpec(t0=5, alpha=0), seed=42)


def test_no_gap_from_balance_alone():
    g, p = network()
    q = np.zeros((4, 4))
    q[0, 3] = q[3, 0] = 100
    y = [300, 300, 0, 0, 0, 0]
    for witness in (None, [-1], np.zeros((4, 6)), np.full((4, 6), -1), np.full((4, 6), np.nan)):
        report = physical_metrics(g, p, q, y, by_source=witness)
        assert report.status == "unknown" and report.max_abs_residual == 0
        assert report.relative_gap is None and report.gap_reason
    # Correct per-road sum alone does not establish source feasibility.
    report = physical_metrics(g, p, q, y, by_source=np.array([y, *([[0]*6]*3)]))
    assert report.status == "unknown" and "source_balance" in report.reason
    report = physical_metrics(g, p, q, np.zeros(6))
    assert report.status == "violated" and report.reason == "zero_flow_with_demand"
    bad = physical_metrics(g, p, q, [-1, 0, 1, 0, 0, 0])
    assert bad.status == "violated" and bad.negatives == 1 and bad.minimum == -1
    assert physical_metrics(g, p, q, [1, 0, 0, 0, 0, 0]).reason == "node_balance"
    assert physical_metrics(g, p, q*0, y).status == "violated"
    zero = physical_metrics(g, p, q*0, [0]*6)
    assert zero.status == "confirmed" and zero.relative_gap is zero.relative_imbalance is None
    assert zero.gap_reason == zero.imbalance_reason == "zero_demand"


def test_detour_and_solver_witness():
    g, p = network(2, 2)
    q = np.zeros((4, 4))
    q[0, 1] = 100
    arcs = list(zip(g.tail, g.head))
    y = np.zeros(8)
    for pair in ((0, 2), (2, 3), (3, 1)):
        y[arcs.index(pair)] = 100
    witness = np.zeros((4, 8))
    witness[0] = y
    r = physical_metrics(g, p, q, y, by_source=witness)
    assert (r.status, r.total_cost, r.shortest_cost) == ("confirmed", 1500., 500.)
    assert r.relative_gap == pytest.approx(2/3)
    p = generate_bpr(g, BprSpec(capacity=100, symmetric=False), seed=42)
    q[3, 0] = q[0, 3] = 150
    demand = demand_from_matrix(g, q)
    solution = solve(g, p, demand, settings=SolverSettings(max_iterations=10000))
    assert solution.accepted
    report = physical_metrics(g, p, demand, solution.flow, by_source=solution.by_source)
    assert report.status == "confirmed" and report.relative_gap == pytest.approx(solution.relative_gap)
    assert flow_errors(solution.flow, solution.flow, p.capacity).mae == 0
    print("Solver RG", report.relative_gap)


def test_light_import():
    subprocess.run([sys.executable, "-I", "-B", "-c",
                    "import sys, transport_equilibrium.metrics; assert 'torch' not in sys.modules"], check=True)
