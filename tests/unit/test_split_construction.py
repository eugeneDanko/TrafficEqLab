"""Direct formulas, exhaustive small cases and invariants of grouped_greedy_v1."""

from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import product
from random import Random, getstate

import pytest

from test_split_allocation import build, smp
from transport_equilibrium.splitting import construction as c
from transport_equilibrium.splitting.allocation import (
    AllocationState, AllocationError, InfeasibleAnalysisError, InvalidAnalysisError,
)
from transport_equilibrium.splitting.specification import PARTS


def test_rejections_before_priority(monkeypatch):
    def forbidden(*args):
        pytest.fail("unexpected start")

    monkeypatch.setattr(c, "child_seed", forbidden)
    bad = build([5, 1, 1], (3, 2, 2))
    with pytest.raises(InfeasibleAnalysisError) as exc:
        c.construct(bad)
    assert exc.value.issues is bad.issues
    a = build([1]*3, (1, 1, 1))
    with pytest.raises(InvalidAnalysisError):
        c.construct(replace(a, sample_count=4))
    for value in (True, False, -1, 2**63, 1.0, "0"):
        with pytest.raises(ValueError, match="attempt"):
            c.construct(a, attempt=value)


def test_capacity_rarity_and_concentration():
    a = build([5, 2, 1, 1, 1], size_tolerance_pp=20)
    p = c._Problem(a)
    assert p.upper == (9, 3, 3) and p.effective == (8, 3, 3)
    assert p.priority(0, 0)[:3] == (1, 0, 0)
    assert p.ordered(Random(1))[0] == 0
    a = build([1000]+[500]*4, (1000,)*3,
              {"family": [dict(a=800, b=200)]+[dict(a=50, b=450)]*4})
    p = c._Problem(a)
    assert p.priority(0, 42)[:3] == (3, -F(1, 5), -F(4, 5))
    assert p.ordered(Random(2))[0] == 0


def test_three_carriers_and_zero_entries():
    a = build([1]*6, (2,)*3, {"regime": [{"a": 1, "b": 0}]*3+["b"]*3})
    p = c._Problem(a)
    assert p.carriers == [3, 3]
    run = c._Pass(p)
    it = run.place(range(6), Random(0))
    assert len({next(it)[1] for _ in range(3)}) == 3
    assert run.carriers == [0, 3] and run.samples == [0, 3]
    assert c.construct(a).snapshot.score.feasible


def test_strict_carrier_boundary():
    for eps, required in [(10, (1,)), (Decimal("9.999999999999999999"), (0, 1))]:
        a = build([1]*30, (10,)*3, {"regime": "aaa"+"b"*27}, allocation_tolerance_pp=eps)
        p = c._Problem(a)
        assert p.required == required
        run = c._Pass(p)
        first = next(run.place([0], Random(0)))[1]
        args = run._take(1)
        assert run._probe(PARTS.index(first), *args)[2] == int(eps < 10)


def test_isolated_deficits_and_equality():
    p = c._Problem(build([1]*6, (2,)*3))
    run = c._Pass(p)
    run.free, run.remaining = 1, 4
    assert run._probe(0, 2, {})[:4] == (1, 0, 0, 0)
    run.free, run.remaining = 2, 4
    assert run._probe(0, 2, {})[:4] == (0, 0, 0, 0)
    run.remaining = 3
    assert run._probe(0, 3, {})[:4] == (0, 2, 0, 0)

    a = build([1]*12, (4,)*3, {"family": "a"*6+"b"*6}, allocation_tolerance_pp=0)
    run = c._Pass(c._Problem(a))
    run.free = run.remaining = 9
    run.samples = run.carriers = [3, 6]
    assert run._probe(0, 3, {0: 3})[:4] == (0, 0, 0, 1)
    run.samples = run.carriers = [4, 5]
    assert run._probe(0, 3, {0: 2, 1: 1})[:4] == (0, 0, 0, 0)


def direct_d(a, choices):
    k = a.sample_count
    pairs = list(zip(a.groups, choices))
    assigned = sum(g.size for g, _ in pairs)
    cost = F(0)
    for part in PARTS:
        groups = [g for g, p in pairs if p == part]
        n = sum(g.size for g in groups)
        share = F(a.spec.counts[part], k) if a.spec.counts else F(a.spec.fractions[part])
        cost += (n-assigned*share)**2
        for axis in a.spec.stratify_by:
            for name, total in a.statistics["category_counts"][axis].items():
                actual = sum(g.category_counts[axis].get(name, 0) for g in groups)
                cost += (actual-F(n*total, k))**2
    return cost/k**2


def test_partial_distance_and_precision():
    a = build([1]*6, (2,)*3, {"family": "ababab"})
    assert direct_d(a, ["train", "train"]) == F(2, 27)
    assert direct_d(a, ["train", "val"]) == F(5, 108)
    b = build([1]*6, axes={"family": "ababab", "regime": "aabbab"}, size_tolerance_pp=30)
    for analysis in (a, b):
        with localcontext() as ctx:
            ctx.prec = 1
            p = c._Problem(analysis)
            run = c._Pass(p)
            chosen = []
            for i in range(6):
                args = run._take(i)
                for dst, part in enumerate(PARTS):
                    num = run._probe(dst, *args)[-1]
                    assert F(num, p.k**4*p.scale**2) == direct_d(analysis, chosen+[part])
                chosen.append("train")
                run.sizes[0] += 1
                for index, n in args[1].items():
                    run.counts[index][0] += n
            result = c.construct(analysis)
        assert c.construct(analysis) == result


def test_unselected_axis_and_seed_paths(monkeypatch):
    a = build([1]*6, (2,)*3, {"regime": "ababab", "pattern": "aabbab"})
    groups = [replace(g, category_counts=dict(g.category_counts, family={"extra": 1}))
              for g in a.groups]
    calls = []
    seed = c.child_seed

    def observe(parent, path):
        calls.append((parent, path))
        return seed(parent, path)

    monkeypatch.setattr(c, "child_seed", observe)
    before = getstate()
    attempt = 2**63-1
    r = c.construct(a, attempt=attempt)
    assert r.attempt == attempt and r.version == "grouped_greedy_v1"
    assert calls == [(42, [r.version, attempt, stage]) for stage in ("priority", "construction")]
    other = c.construct(replace(a, groups=groups), attempt=attempt)
    assert r.snapshot.assignments == other.snapshot.assignments
    assert r.snapshot.score == other.snapshot.score
    assert r.deadlock_examples == other.deadlock_examples
    assert getstate() == before


def test_manual_general_and_equal_cases():
    a = build([40, 30, 15, 10, 5], (70, 15, 15))
    r = c.construct(a)
    assert r.path == "general" and r.snapshot.score.feasible and r.snapshot.score.j == 0
    assert r.assignments_count == 5 and r.probes == 15 and not r.deadlocks
    a = build([1]*10, (6, 2, 2))
    r = c.construct(a)
    assert r == c.construct(a) and r.path == "equal_size"
    assert r.snapshot.score.feasible and r.snapshot.score.j == r.probes == 0
    a = build([2]*6, fractions=dict(train=.5, val=.25, test=.25), size_tolerance_pp=9)
    r = c.construct(a)
    assert r.path == "equal_size" and r.increment_probes == 2
    assert r.snapshot.score.j == F(1, 72) and r.snapshot.score.feasible
    assert sorted(p.actual_count for p in r.snapshot.score.partitions.values()) == [2, 4, 6]


def test_evidence_and_deadlocks():
    a = build([4]*3, (5, 4, 3))
    r = c.construct(a)
    proof = r.equal_size_evidence
    assert r.path == "equal_size_fallback" and proof.group_size == 4
    assert proof.intervals == (("train", 2, 1), ("val", 1, 1), ("test", 1, 0))
    assert proof.lower_sum == 4 and proof.upper_sum == 2
    assert "LOWER_SUM" in proof.reasons and "UPPER_SUM" in proof.reasons
    assert r.snapshot.score.complete and not r.snapshot.score.feasible
    r = c.construct(build([3, 3, 2], (4, 2, 2)))
    assert r.path == "general" and r.equal_size_evidence is None
    assert r.deadlocks == 2 and r.deadlock_examples[0].step == 2
    assert all("SIZE" in reasons for _, reasons in r.deadlock_examples[0].reasons)
    assert r.snapshot.score.complete and not r.snapshot.score.feasible
    r = c.construct(build([30]+[1]*90, (40,)*3, {"family": ["a"*30]+list("aa"+"b"*88)}))
    assert r.deadlocks > 20 and len(r.deadlock_examples) == 20
    assert r.snapshot.score.complete


def test_load_atomic_and_frozen():
    a = build([1]*3, (1,)*3)
    s = AllocationState(a)
    initial = s.snapshot()
    pairs = list(zip((smp(1), smp(2), smp(3)), PARTS))
    for invalid in (pairs[:-1], pairs+pairs[:1], pairs+[(smp(5), "test")],
                    pairs[:2]+[(smp(3), "x")], [(a.dataset_id, "train")]):
        with pytest.raises(AllocationError):
            s.load_complete(invalid)
        assert s.snapshot() == initial

    def interrupted():
        yield from pairs
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        s.load_complete(interrupted())
    assert s.snapshot() == initial
    assert s.load_complete(iter(pairs)).feasible
    with pytest.raises(AllocationError, match="fresh"):
        s.load_complete(pairs)
    r = c.construct(a)
    with pytest.raises(TypeError):
        r.snapshot.assignments[smp(1)] = "train"
    with pytest.raises(AttributeError):
        r.probes = 0


def test_bulk_matches_incremental_after_actions():
    a = build([1, 2, 3, 1, 2], (4, 3, 2), {"family": ["a", "ab", "bab", "b", "ab"]})
    r = c.construct(a)
    s, t = AllocationState(a), AllocationState(a)
    s.load_complete(reversed(list(r.snapshot.assignments.items())))
    for label, p in r.snapshot.assignments.items():
        t.assign(label, p)
    assert s.snapshot() == t.snapshot() == r.snapshot
    x = smp(1)
    y = next(k for k, p in r.snapshot.assignments.items() if p != r.snapshot.assignments[x])
    assert s.swap(x, y) == t.swap(x, y)
    assert s.move(x, r.snapshot.assignments[x]) == t.move(x, r.snapshot.assignments[x])
    assert s.snapshot() == t.snapshot()


def direct_score(a, choices):
    k = sum(g.size for g in a.groups)
    eligible = True
    j = F(0)
    for p in PARTS:
        groups = [g for g, dst in zip(a.groups, choices, strict=True) if p == dst]
        if not groups:
            return False, None
        n = sum(g.size for g in groups)
        spec = a.spec
        target = F(spec.counts[p], k) if spec.counts else F(spec.fractions[p])
        delta = F(n, k)-target
        eligible &= abs(delta)*100 <= spec.size_tolerance_pp
        j += delta**2
        for axis in spec.stratify_by:
            keys = set().union(*(g.category_counts[axis] for g in a.groups))
            for key in keys:
                total = sum(g.category_counts[axis].get(key, 0) for g in a.groups)
                local = sum(g.category_counts[axis].get(key, 0) for g in groups)
                delta = F(local, n)-F(total, k)
                eligible &= abs(delta)*100 <= spec.allocation_tolerance_pp
                j += delta**2
    return eligible, j


def small_cases():
    for m in (3, 4, 5, 6):
        for size in (1, 2):
            yield build([size]*m, fractions=dict(train=.5, val=.25, test=.25),
                        size_tolerance_pp=20)
    rng = Random(23)
    for i in range(30):
        sizes = [rng.randint(1, 3) for _ in range(5)] + [4]
        goals = [sum(sizes[j::3]) for j in range(3)]
        if i < 10:
            yield build(sizes, goals)
        else:
            axes = {axis: ["".join(rng.choices("ab", k=n)) for n in sizes]
                    for axis in ("pattern", "regime")}
            if i < 20:
                yield build(sizes, goals, axes, allocation_tolerance_pp=50)
            else:
                yield build(sizes, axes=axes, size_tolerance_pp=30, allocation_tolerance_pp=50)


def compare_small():
    for a in small_cases():
        assert a.status == "precheck_passed"
        r = c.construct(a)
        v = r.snapshot.score
        assert v.complete and v.free_groups == v.free_samples == 0
        actual = [r.snapshot.assignments[g.min_sample_id] for g in a.groups]
        assert direct_score(a, actual) == (v.feasible, v.j)
        values = (direct_score(a, choices) for choices in product(PARTS, repeat=a.group_count))
        optimum = min((j for ok, j in values if ok), default=None)
        if r.path == "equal_size":
            assert v.feasible and v.j == optimum
        if v.feasible:
            assert optimum is not None and v.j >= optimum
        yield r.path, optimum, v.j if v.feasible else None


def test_exhaustive_small():
    results = list(compare_small())
    assert len(results) == 38
    assert sum(path == "equal_size" for path, _, _ in results) == 8


def test_one_ordering_and_bounded_probes(monkeypatch):
    calls = []
    order = c._Problem.ordered

    def counted(self, rng):
        calls.append(len(self.groups))
        return order(self, rng)

    def forbidden(*args):
        pytest.fail("sequential trial in construction")

    monkeypatch.setattr(c._Problem, "ordered", counted)
    monkeypatch.setattr(AllocationState, "trial_assign", forbidden)
    a = build([1, 2]*500)
    r = c.construct(a)
    assert calls == [1000] and r.probes == 3000 and r.assignments_count == 1000
