"""Audit an assignment without using the solver's routing, BPR or gap routines."""

from math import fsum, isclose, isfinite

import networkx as nx
import numpy as np

from .model import METHOD, VERSION, Solution, SolverSettings, ValidationReport, check_inputs, hashes


def _feasibility(graph, d, x, witness, settings, issues):
    n = len(d)
    source_error = 0.
    aggregate = []
    for node in range(n):
        outgoing, incoming = graph.tail == node, graph.head == node
        actual = fsum(x[outgoing]) - fsum(x[incoming])
        expected = fsum(d[node]) - fsum(d[:, node])
        aggregate.append(abs(actual-expected))
        for s in range(n):
            net = fsum(witness[s, outgoing]) - fsum(witness[s, incoming])
            rhs = fsum(d[s]) if node == s else -d[s, node]
            err = abs(net-rhs)
            source_error = max(source_error, err)
            if err > settings.balance_atol + settings.balance_rtol*abs(rhs) or (rhs and not net):
                issues.add("source_balance")
    balance = max(aggregate)
    if balance > settings.balance_atol + settings.balance_rtol*fsum(d.flat):
        issues.add("node_balance")
    if not np.allclose(witness.sum(axis=0), x, rtol=settings.balance_rtol, atol=settings.balance_atol):
        issues.add("source_sum")
    return balance, source_error


def _costs(graph, profile, demand, flow):
    network = nx.DiGraph()
    network.add_nodes_from(range(len(graph.node_id)))
    costs, potentials, delays, loads = [], [], [], []
    for e, value in enumerate(flow.tolist()):
        t, c, a, b = (float(field[e]) for field in
                      (profile.free_time, profile.capacity, profile.alpha, profile.beta))
        ratio = value/c
        delta = t*a*pow(ratio, b) if a else 0.
        cost = t + delta
        costs.append(value*cost)
        potentials.append(value*(t + delta/(b+1)))
        delays.append(value*delta)
        loads.append(ratio)
        network.add_edge(int(graph.tail[e]), int(graph.head[e]), weight=cost)
    minimum = []
    for s, row in enumerate(demand.matrix):
        if row.any():
            distances = nx.single_source_dijkstra_path_length(network, s)
            minimum.extend(float(row[j])*distances[j] for j in np.flatnonzero(row))
    total, shortest = fsum(costs), fsum(minimum)
    if demand.q and (total <= 0 or shortest <= 0):
        raise ArithmeticError("Nonpositive cost with positive demand")
    values = dict(total_cost=total, shortest_cost=shortest, objective=fsum(potentials),
                  relative_gap=(total-shortest)/total if total else 0.,
                  max_load=max(loads), mean_load=fsum(loads)/len(loads),
                  mean_delay=fsum(delays)/demand.q if demand.q else 0.)
    if not all(map(isfinite, values.values())):
        raise ArithmeticError("Nonfinite costs")
    return values


def validate_solution(graph, profile, demand, result: Solution) -> ValidationReport:
    check_inputs(graph, profile, demand)
    if not isinstance(result, Solution) or not isinstance(result.settings, SolverSettings):
        raise TypeError("Expected solution and settings")
    x, witness = result.flow, result.by_source
    n, e = len(graph.node_id), len(graph.edge_id)
    for name, array, shape in (("flow", x, (e,)), ("by_source", witness, (n, e))):
        if (not isinstance(array, np.ndarray) or array.dtype != np.dtype("<f8") or array.shape != shape
                or not np.isfinite(array).all() or np.any(array < 0)):
            return ValidationReport((f"invalid_{name}",))
    issues = set()
    settings = result.settings
    if (result.method, result.version) != (METHOD, VERSION):
        issues.add("method")
    if (type(result.iterations) is not int or not 0 <= result.iterations <= settings.max_iterations
            or not isfinite(result.elapsed_seconds) or result.elapsed_seconds < 0):
        issues.add("iteration_or_time")
    if result.reason != ("converged" if demand.q else "zero_demand"):
        issues.add("stop:" + str(result.reason))
    if (result.problem_hash, result.solution_hash, result.sample_hash, result.computation_key) != hashes(
            profile, demand, x, settings):
        issues.add("identity")
    if not demand.q and (x.any() or witness.any()):
        issues.add("zero_demand_flow")
    gap = balance = source = None
    try:
        with np.errstate(over="raise", invalid="raise"):
            balance, source = _feasibility(graph, demand.matrix, x, witness, settings, issues)
            values = _costs(graph, profile, demand, x)
        gap = values["relative_gap"]
        rounding = 64*np.finfo(float).eps*n
        if (gap < -rounding or gap > settings.relative_gap + rounding
                or (type(result.relative_gap) in (int, float) and result.relative_gap < -rounding)):
            issues.add("gap")
        for field, value in values.items():
            stored = getattr(result, field)
            if type(stored) not in (int, float) or not isclose(stored, value, rel_tol=1e-12, abs_tol=rounding):
                issues.add(field)
        tolerance = 64*np.finfo(float).eps*max(1., demand.q)*n
        for field, actual in (("balance_residual", balance), ("source_residual", source)):
            saved = getattr(result, field)
            if type(saved) not in (int, float) or saved < 0 or abs(saved-actual) > tolerance or not isfinite(saved):
                issues.add(field)
    except (ArithmeticError, KeyError) as exc:
        issues.add(f"numerical:{exc}")
    return ValidationReport(tuple(sorted(issues)), gap, balance, source)
