from dataclasses import replace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("networkx")

from transport_equilibrium.equilibrium import SolverSettings, solve, validate_solution
from transport_equilibrium.equilibrium.solvers import frank_wolfe as fw
from transport_equilibrium.generation import GraphSpec, BprSpec, generate_graph, generate_bpr
from transport_equilibrium.generation.demand import demand_from_matrix


@pytest.fixture
def square():
    g = generate_graph(GraphSpec("grid", rows=2, cols=2), seed=42)
    p = generate_bpr(g, BprSpec(), seed=42)
    d = demand_from_matrix(g, [[0, 0, 0, 2400], [0]*4, [0]*4, [0]*4])
    return g, p, d


def test_square(square):
    g, p, d = square
    r = solve(g, p, d)
    assert r.accepted and r.validation.ok and r.iterations == 1
    assert r.flow.tolist() == [1200., 0.]*4
    assert r.objective == 24720 and r.total_cost == r.shortest_cost == 27600
    assert r.max_load == 1 and r.mean_load == .5 and r.mean_delay == 1.5
    assert r.relative_gap == r.source_residual == r.balance_residual == 0
    assert (d.demand_hash, r.problem_hash, r.solution_hash, r.sample_hash, r.computation_key) == (
        "b31a313b2f73c8ae6880f16b8634276de50c244bcf634aa2eb2c796ed52713b1",
        "095ec29bd9a603a987820459000604132e7dd1014a6c64413e560002b103965b",
        "5f523524feb8131f373d23fda2fe3773832d7dba1e8209251902c67c41ddfe2d",
        "2415071ad866853df5c8be06bdd4a1f19e73dab7b09c218788fdf4f20e803c5f",
        "eb0fe0fb7e33d1f7d988d64dd133030068d4bf809cad0cedbb5e7e2d16fa998f",
    )
    for array in (r.flow, r.by_source):
        with pytest.raises(ValueError):
            array.flags.writeable = True
    precise = solve(g, p, d, settings=SolverSettings(relative_gap=1e-8))
    assert precise.solution_hash == r.solution_hash and precise.sample_hash == r.sample_hash
    assert precise.computation_key != r.computation_key


def test_asymmetric_square(square):
    graph, profile, d = square
    p = generate_bpr(graph, BprSpec("bottleneck", bottleneck_edges=(0,), capacity_factor=.5), seed=7)
    r = solve(graph, p, d)
    x = 2400/(1 + (17/2)**.25)
    assert r.flow[0] == pytest.approx(x, abs=1e-8)
    assert r.flow[2] == pytest.approx(2400-x, abs=1e-8)
    assert r.accepted and r.relative_gap < 1e-10
    assert r.problem_hash != solve(graph, profile, d).problem_hash


def test_tree_and_opposite_demand():
    g = generate_graph(GraphSpec("grid", rows=1, cols=3), seed=0)
    p = generate_bpr(g, BprSpec(symmetric=False), seed=0)
    d = demand_from_matrix(g, [[0, 0, 80], [0, 0, 0], [80, 0, 0]])
    r = solve(g, p, d)
    assert r.accepted and r.flow.tolist() == [80]*4 and r.iterations == 0
    assert r.by_source.tolist() == [[80, 0, 80, 0], [0]*4, [0, 80, 0, 80]]
    fake = replace(r, flow=np.zeros(4), by_source=np.zeros((3, 4)))
    report = validate_solution(g, p, d, fake)
    assert not fake.accepted and not report.ok and "source_balance" in report.issues
    assert report.balance_residual == 0 and report.source_residual == 80
    wrong = replace(r, by_source=r.by_source[::-1])
    assert "source_balance" in validate_solution(g, p, d, wrong).issues


def test_ties_and_zero(square):
    g, _, d = square
    p = generate_bpr(g, BprSpec(alpha=0), seed=3)
    r = solve(g, p, d)
    assert r.flow.tolist() == [2400, 0, 0, 0, 2400, 0, 0, 0]
    assert r.accepted and r.relative_gap == 0 and r.mean_delay == 0
    zero = demand_from_matrix(g, np.zeros((4, 4)))
    result = solve(g, p, zero)
    assert result.accepted and result.reason == "zero_demand" and not result.flow.any()
    assert result.relative_gap == result.objective == result.mean_delay == 0


def test_limit_and_fresh_gap(square):
    r = solve(*square, settings=SolverSettings(max_iterations=0))
    assert not r.accepted and r.reason == "iteration_limit" and r.detail
    assert r.relative_gap == pytest.approx((3.4-1)/3.4)
    assert r.validation.relative_gap == pytest.approx(r.relative_gap)
    assert r.objective > 0 and r.flow.sum() == 4800 and r.total_cost > r.shortest_cost
    assert r.solution_hash != solve(*square).solution_hash
    assert solve(*square, settings=SolverSettings(max_iterations=1)).accepted


def test_negative_gap(square, monkeypatch):
    r = solve(*square)
    bad = replace(r, flow=r.flow/2, by_source=r.by_source/2)
    audit = validate_solution(*square, bad)
    assert audit.relative_gap < 0 and "gap" in audit.issues
    evaluate = fw._evaluate

    def negative(*args):
        assignment, target, info = evaluate(*args)
        return assignment, target, (*info[:3], -0.02, *info[4:])

    monkeypatch.setattr(fw, "_evaluate", negative)
    result = solve(*square)
    assert result.reason == "negative_gap" and result.relative_gap == -.02
    assert result.detail and not result.accepted


def test_no_progress(square, monkeypatch):
    monkeypatch.setattr(fw, "_step", lambda *args: 0.)
    r = solve(*square)
    assert not r.accepted and r.reason == "no_progress" and r.relative_gap > .1 and r.detail


def test_overflow(square):
    g, _, d = square
    p = generate_bpr(g, BprSpec(capacity=1e-100, beta=8), seed=0)
    r = solve(g, p, d)
    assert not r.accepted and r.reason == "numerical_error" and r.detail
    assert r.relative_gap is None and r.flow.sum() == 4800 and r.validation.issues
    p = generate_bpr(g, BprSpec(capacity=1e-100, beta=8, alpha=0), seed=0)
    assert solve(g, p, d).accepted


def test_unreachable_and_step_ends(square):
    with pytest.raises(ValueError, match="Unreachable"):
        fw._assign([[], []], np.zeros(0), np.array([[0., 1.], [0., 0.]]))
    _, p, _ = square
    assert fw._step(p, np.ones(8), np.zeros(8), 1e-12) == 1
    assert fw._step(p, np.zeros(8), np.ones(8), 1e-12) == 0


@pytest.mark.parametrize("key,value", [
    ("method", "other"), ("version", "2.0.0"), ("sample_hash", "bad"), ("solution_hash", "bad"),
    ("problem_hash", "bad"), ("computation_key", "bad"), ("relative_gap", -.1),
    ("shortest_cost", 0), ("total_cost", 1), ("mean_delay", 0), ("max_load", 0),
    ("objective", 1), ("iterations", -1), ("elapsed_seconds", -1),
    ("balance_residual", .1), ("source_residual", .5), ("mean_load", 100),
    ("flow", np.full(8, np.nan)), ("flow", -np.ones(8)), ("by_source", np.ones((4, 7))),
])
def test_bad_result(square, key, value):
    bad = replace(solve(*square), **{key: value})
    assert not bad.accepted and not validate_solution(*square, bad).ok


@pytest.mark.parametrize("options", [
    dict(max_iterations=True), dict(max_iterations=-1), dict(relative_gap=-1), dict(relative_gap=1),
    dict(balance_atol=float("inf")), dict(balance_rtol=float("nan")), dict(line_search_tolerance=0),
])
def test_bad_settings(options):
    with pytest.raises(ValueError):
        SolverSettings(**options)


def test_wrong_data(square):
    g, p, d = square
    with pytest.raises(ValueError):
        solve(g, replace(p, capacity=p.capacity/2), d)
    with pytest.raises(ValueError):
        solve(g, replace(p, edge_id=p.edge_id[::-1]), d)
    with pytest.raises(ValueError):
        solve(g, p, replace(d, matrix=d.matrix.T))
    with pytest.raises(ValueError):
        solve(g, p, replace(d, topology_hash="bad"))
