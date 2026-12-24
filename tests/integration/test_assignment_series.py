"""Run directly to print the complete in-memory GEN-002 control matrix."""

from itertools import product


def run_series():
    from transport_equilibrium.equilibrium import SolverSettings, solve, validate_solution
    from transport_equilibrium.generation import BprSpec, GraphSpec, generate_bpr, generate_graph
    from transport_equilibrium.generation.demand import DemandSpec, generate_demand, generate_pair

    settings = SolverSettings(relative_gap=1e-4, max_iterations=1000, line_search_tolerance=1e-12,
                              balance_atol=1e-8, balance_rtol=1e-10)
    families = (GraphSpec("grid", rows=3, cols=4), GraphSpec("radial", rings=2, spokes=5),
                GraphSpec("clustered", cluster_sizes=(4, 5, 4)))
    roads = (BprSpec(), BprSpec("bottleneck", bottleneck_edges=(0,)))
    results = []
    print("family roads pattern Q reason accepted gap steps max_load source_residual")
    for spec in families:
        graph = generate_graph(spec, seed=42)
        profiles = [generate_bpr(graph, config, seed=42) for config in roads]
        for pattern, q in product(("uniform", "to_center"), (2000, 8000)):
            demand = generate_demand(graph, DemandSpec(pattern, q, active_fraction=.25), seed=42)
            for profile in profiles:
                r = solve(graph, profile, demand, settings=settings)
                audit = validate_solution(graph, profile, demand, r)
                assert audit.ok == r.accepted
                assert r.accepted or (r.detail and audit.issues)
                print(spec.family, profile.spec.scenario, pattern, q, r.reason, r.accepted,
                      r.relative_gap, r.iterations, r.max_load, r.source_residual)
                results.append(r)
    assert len({r.problem_hash for r in results}) == 24
    print("accepted", sum(r.accepted for r in results), "of", len(results))
    for field in ("relative_gap", "iterations", "max_load", "source_residual", "mean_delay"):
        values = [getattr(r, field) for r in results if getattr(r, field) is not None]
        if values:
            print(field, min(values), max(values))
    pair = generate_pair(graph, DemandSpec("to_center", 2000, active_fraction=.25),
                         evening_q=3000, seed=42)
    for name, d in (("morning", pair.morning), ("evening", pair.evening)):
        r = solve(graph, profiles[0], d, settings=settings)
        print(name, d.q, r.reason, r.accepted, r.relative_gap, r.iterations, r.max_load)
        assert r.accepted == validate_solution(graph, profiles[0], d, r).ok
    return results


def test_series():
    import pytest
    pytest.importorskip("numpy")
    pytest.importorskip("networkx")
    results = run_series()
    assert len(results) == 24
    assert all(r.reason in ("converged", "iteration_limit") for r in results)
    assert all(r.relative_gap is not None and r.source_residual <= 1e-8 for r in results)


if __name__ == "__main__":
    run_series()
