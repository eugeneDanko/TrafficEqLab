from dataclasses import replace
from itertools import product

from test_split_allocation import build
from test_split_construction import small_cases, direct_score
from transport_equilibrium.splitting.allocation import AllocationState
from transport_equilibrium.splitting.candidates import _find, find_candidate
from transport_equilibrium.splitting.construction import construct
from transport_equilibrium.splitting.search import Limits, _Index, refine, rank
from transport_equilibrium.splitting.specification import PARTS


def start(a, parts):
    state = AllocationState(a)
    state.load_complete(zip((g.min_sample_id for g in a.groups), parts, strict=True))
    return replace(construct(a), snapshot=state.snapshot(), path="general")


def test_repair_move_and_empty():
    a = build([1]*6, (2,)*3)
    for count in (3, 4):
        initial = start(a, ["train"]*count+["val"]*2+["test"]*(4-count))
        assert rank(initial.snapshot.score)[0] == int(count == 4)
        shot, stats = refine(initial, Limits(100), 100, 100)
        assert stats.moves and stats.stop == "ZERO_OBJECTIVE"
        assert shot.score.feasible and shot.score.j == 0


def test_repair_and_improve_by_swap():
    for tol in (0, 50):
        a = build([1]*6, (2,)*3, {"regime": "aaabbb"}, allocation_tolerance_pp=tol)
        init = start(a, ["train"]*2+["val"]*2+["test"]*2)
        assert init.snapshot.score.feasible == bool(tol)
        shot, stats = refine(init, Limits(100), 100, 100)
        assert stats.swaps and stats.repair_exact == (0 if tol else stats.exact)
        assert shot.score.feasible and shot.score.j == 0


def test_proofs():
    for a, code in ((build([4]*3, (5,4,3)), "INFEASIBLE_INTERVALS"),
                    (build([5,1,1], (3,2,2)), "GROUP_TOO_LARGE")):
        result = find_candidate(a)
        assert result.status == "infeasible" and result.issues[0].code == code
        assert result.snapshot is None
    r = find_candidate(build([2]*6, fractions=dict(train=.5,val=.25,test=.25),size_tolerance_pp=9))
    assert r.stop == "EQUAL_OPTIMUM" and not r.attempts[0].exact


def test_limits_and_empty_rounds(monkeypatch):
    a = build([3,3,2], (4,2,2))
    r = _find(a, Limits(8, attempts=1))
    assert r.status == "no_candidate_found" and r.snapshot is None and r.stop == "BUDGET_EXHAUSTED"
    assert r.attempts[0].exact == 8 and r.score.complete
    r = _find(a, Limits(12, attempts=1, stagnation=3))
    assert r.attempts[0].stop == "STAGNATION"
    monkeypatch.setattr(_Index, "proposals", lambda *args: iter(()))
    r = _find(a, Limits(100, attempts=1))
    assert r.attempts[0].rounds == 32 and r.attempts[0].exact == 0


def test_small_oracle_and_budgets():
    recovered = []
    for i, a in enumerate(small_cases()):
        r = find_candidate(a)
        assert sum(t.exact for t in r.attempts) <= r.limits.budget
        assert sum(t.rounds for t in r.attempts) <= r.limits.budget
        assert all(t.fast <= 32*t.rounds and t.exact <= 4*t.rounds for t in r.attempts)
        assert all(t.moves+t.swaps <= t.exact for t in r.attempts)
        assert r.snapshot and r.snapshot.score is r.score
        assert direct_score(a, list(r.snapshot.assignments.values())) == (True, r.score.j)
        values = (direct_score(a, xs) for xs in product(PARTS, repeat=a.group_count))
        optimum = min(j for ok, j in values if ok)
        assert optimum <= r.score.j
        assert (rank(r.score), r.best_attempt) == min((t.final, t.number) for t in r.attempts)
        if i < 8:
            assert optimum == r.score.j
        if not construct(a).snapshot.score.feasible:
            recovered.append(i)
        if i == 18:
            assert r.stop == "BUDGET_EXHAUSTED" and r == find_candidate(a)
    assert recovered == [9,17,25,27]
