"""All-or-nothing assignments and Frank-Wolfe on the Beckmann objective."""

from dataclasses import replace
from heapq import heappop, heappush
from math import fsum, isfinite
from time import perf_counter

import numpy as np

from ...generation.hashes import frozen
from ..model import Solution, SolverSettings, check_inputs, hashes


def _adjacency(graph):
    edges = [[] for _ in graph.node_id]
    for e, (u, v) in enumerate(zip(graph.tail.tolist(), graph.head.tolist())):
        edges[u].append((v, e))
    return edges


def _assign(adj, times, d):
    n = len(adj)
    witness = np.zeros((n, len(times)))
    costs = times.tolist()
    for s in range(n):
        if not d[s].any():
            continue
        dist = [float("inf")]*n
        dist[s] = 0.
        parent = [None]*n
        queue = [(0., s)]
        order = []
        while queue:
            cost, u = heappop(queue)
            if dist[u] != cost:
                continue
            order.append(u)
            for v, e in adj[u]:
                trial = cost + costs[e]
                if not isfinite(trial):
                    raise FloatingPointError("Path cost overflow")
                if trial < dist[v]:
                    dist[v] = trial
                    parent[v] = (u, e)
                    heappush(queue, (trial, v))
        # Fold all destinations back through the same shortest-path tree.
        volume = d[s].copy()
        if any(volume[v] and not isfinite(dist[v]) for v in range(n)):
            raise ValueError(f"Unreachable demand from {s}")
        for v in reversed(order):
            if v != s:
                u, e = parent[v]
                witness[s, e] = volume[v]
                volume[u] += volume[v]
    return witness


def _extra(p, x):
    extra = np.zeros_like(x)
    mask = p.alpha > 0
    extra[mask] = p.free_time[mask] * p.alpha[mask] * (x[mask]/p.capacity[mask])**p.beta[mask]
    return extra


def _step(p, x, target, tolerance):
    direction = target - x

    def derivative(step):
        y = (1-step)*x + step*target
        value = fsum((p.free_time + _extra(p, y))*direction)
        if not isfinite(value):
            raise FloatingPointError("Nonfinite derivative")
        return value

    if derivative(0.) >= 0:
        return 0.
    if derivative(1.) <= 0:
        return 1.
    lo, hi = 0., 1.
    while hi-lo > tolerance:
        mid = (lo+hi)/2
        if mid in (lo, hi):
            break
        slope = derivative(mid)
        if slope == 0:
            return mid
        if slope < 0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def _residuals(g, d, witness):
    balance = d.copy()
    np.fill_diagonal(balance, -d.sum(axis=1))
    for e, (u, v) in enumerate(zip(g.tail, g.head)):
        balance[:, u] += witness[:, e]
        balance[:, v] -= witness[:, e]
    return float(np.abs(balance.sum(axis=0)).max()), float(np.abs(balance).max())


def _evaluate(p, x, adj, demand):
    extra = _extra(p, x)
    times = p.free_time + extra
    assignment = _assign(adj, times, demand.matrix)
    target = assignment.sum(axis=0)
    total = fsum(times*x)
    shortest = fsum(times*target)
    if demand.q and (total <= 0 or shortest <= 0):
        raise FloatingPointError("Unrepresentable positive travel cost")
    gap = (total-shortest)/total if total else 0.
    objective = fsum(x*(p.free_time + extra/(p.beta+1)))
    load = x/p.capacity
    delay = fsum(x*extra)/demand.q if demand.q else 0.
    metrics = (objective, total, shortest, gap, float(load.max()), float(load.mean()), delay)
    if not all(map(isfinite, metrics)):
        raise FloatingPointError("Nonfinite assignment diagnostics")
    return assignment, target, metrics


def solve(graph, profile, demand, *, settings=SolverSettings()) -> Solution:
    from ..validation import validate_solution

    if not isinstance(settings, SolverSettings):
        raise TypeError("Expected SolverSettings")
    check_inputs(graph, profile, demand)
    start = perf_counter()
    adj = _adjacency(graph)
    witness = np.zeros((len(adj), len(graph.edge_id)))
    iterations = 0
    diagnostics = (None,)*7
    detail = ""
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            witness = _assign(adj, profile.free_time, demand.matrix)
            while True:
                x = witness.sum(axis=0)
                diagnostics = (None,)*7
                assignment, target, diagnostics = _evaluate(profile, x, adj, demand)
                gap = diagnostics[3]
                if not demand.q:
                    reason = "zero_demand"
                    break
                if gap < -64*np.finfo(float).eps*len(adj):
                    reason, detail = "negative_gap", f"gap={gap}"
                    break
                if gap <= settings.relative_gap:
                    reason = "converged"
                    break
                if iterations >= settings.max_iterations:
                    reason, detail = "iteration_limit", f"gap={gap}, target={settings.relative_gap}"
                    break
                step = _step(profile, x, target, settings.line_search_tolerance)
                updated = (1-step)*witness + step*assignment
                if not step or np.array_equal(updated.sum(axis=0), x):
                    reason, detail = "no_progress", f"gap={gap}, step={step}"
                    break
                witness = updated
                iterations += 1
        except (FloatingPointError, OverflowError) as exc:
            reason, detail = "numerical_error", str(exc)
    x = frozen(witness.sum(axis=0), "<f8")
    balance, source = _residuals(graph, demand.matrix, witness)
    objective, total, shortest, gap, peak, mean, delay = diagnostics
    result = Solution(x, frozen(witness, "<f8"), settings, iterations, perf_counter()-start,
                      reason, detail, objective, total, shortest, gap, balance, source, peak, mean, delay,
                      *hashes(profile, demand, x, settings))
    report = validate_solution(graph, profile, demand, result)
    if not report.ok and reason in ("converged", "zero_demand"):
        result = replace(result, reason="validation_failed", detail=", ".join(report.issues))
    # A copy made with dataclasses.replace must go through a fresh audit.
    object.__setattr__(result, "validation", report)
    return result
