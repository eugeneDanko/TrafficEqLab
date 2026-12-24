"""Direct sums serve as an independent oracle for incremental allocation."""

from collections import Counter
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import product
from random import Random
from uuid import UUID

import pytest

from transport_equilibrium.core.identifiers import ObjectId, ObjectType
from transport_equilibrium.splitting import SplitAnalysis, SplitGroup, SplitSpec
from transport_equilibrium.splitting.allocation import (
    AllocationError, AllocationState, InfeasibleAnalysisError, InvalidAnalysisError,
)
from transport_equilibrium.splitting.feasibility import check
from transport_equilibrium.splitting.specification import PARTS
from transport_equilibrium.splitting.statistics import category


def smp(i):
    return ObjectId(ObjectType.SAMPLE, i)


def build(sizes, counts=None, axes=None, **options):
    axes = axes or {}
    spec = SplitSpec("test", "DS-0001", "random_problem", 42, stratify_by=tuple(axes),
                     counts=dict(zip(PARTS, counts, strict=True)) if counts else None, **options)
    groups = []
    start = 1
    totals = {axis: Counter() for axis in axes}
    for i, size in enumerate(sizes):
        ids = tuple(map(smp, range(start, start+size)))
        start += size
        local = {axis: Counter(values[i]) for axis, values in axes.items()}
        for axis, values in local.items():
            totals[axis].update(values)
        groups.append(SplitGroup(ids[0], ids, size, local))
    stats = dict(category_counts=totals, shares={})
    bounds, issues = check(spec, start-1, groups, stats)
    return SplitAnalysis(spec, UUID(int=1), spec.dataset_id, "a"*64, "b"*64, "c"*64,
                         start-1, len(groups), max(sizes), groups, bounds, stats,
                         "infeasible" if issues else "precheck_passed",
                         "INFEASIBLE_CONSTRAINTS" if issues else None, issues)


def act(state, action, *args):
    before = state.snapshot()
    trial = getattr(state, "trial_"+action)(*args)
    assert state.snapshot() == before
    for p in set(PARTS).difference(trial.affected):
        assert trial.score.partitions[p] is before.score.partitions[p]
    assert getattr(state, action)(*args) == trial
    assert state.evaluate() == trial.score
    return trial.score


def filled(analysis, parts=PARTS):
    state = AllocationState(analysis)
    for g, p in zip(analysis.groups, parts, strict=True):
        act(state, "assign", g.min_sample_id, p)
    return state


def test_precheck_failure_preserved():
    a = build([5, 1, 1], (3, 2, 2))
    with pytest.raises(InfeasibleAnalysisError) as exc:
        AllocationState(a)
    assert exc.value.analysis is a and exc.value.issues is a.issues
    assert a.issues[0].code == "GROUP_TOO_LARGE"


def test_corrupt_inputs_and_interleaving():
    a = build([3, 2, 2], (3, 2, 2), {"family": ["aaa", "aa", "aa"]})
    x, y, z = (replace(g, min_sample_id=smp(ids[0]), sample_ids=tuple(map(smp, ids)))
               for g, ids in zip(a.groups, ((1, 4, 7), (2, 5), (3, 6))))
    a = replace(a, groups=(x, y, z))
    assert filled(a).evaluate().feasible
    for bad in (
        None, replace(a, status="invalid"), replace(a, dataset_id=smp(1)),
        replace(a, sample_count=6), replace(a, group_count=True), replace(a, largest_group=2),
        replace(a, bounds={"train": a.bounds["train"]}),
        replace(a, bounds=dict(a.bounds, val=dict(a.bounds["val"], effective_upper=1))),
        replace(a, groups=(y, x, z)), replace(a, groups=(x, x, z)),
        replace(a, statistics={"category_counts": {"family": {"a": 6, "b": 1}}}),
        replace(a, statistics={}),
    ):
        with pytest.raises(InvalidAnalysisError):
            AllocationState(bad)
    for invalid in (
        dict(min_sample_id=smp(4)), dict(size=0, sample_ids=()), dict(size=True), dict(size=2),
        dict(sample_ids=(smp(1), smp(7), smp(4))), dict(sample_ids=(smp(1), smp(4), smp(5))),
        dict(sample_ids=(smp(1), smp(4), a.dataset_id)), dict(category_counts={}),
        dict(category_counts={"family": {"a": True, "b": 2}}),
        dict(category_counts={"family": {"a": 4, "b": -1}}),
        dict(category_counts={"family": {"a": 2}}),
        dict(category_counts={"family": {"a": 3, "foreign": 0}}),
    ):
        with pytest.raises(InvalidAnalysisError):
            AllocationState(replace(a, groups=(replace(x, **invalid), y, z)))


def test_empty_first_complete_and_refill():
    a = build([4, 1, 1], (4, 1, 1))
    original = a.to_dict()
    s = AllocationState(a)
    v = s.evaluate()
    assert (v.free_groups, v.free_samples) == (3, 6)
    assert v.j is v.j_size is v.j_by_axis is None and not v.complete and not v.feasible
    assert v.issues[0].code == "INCOMPLETE_ASSIGNMENT"
    v = act(s, "assign", smp(1), "train")
    assert (v.free_groups, v.free_samples, v.j, v.feasible) == (2, 2, None, False)
    act(s, "assign", smp(5), "val")
    ok = act(s, "assign", smp(6), "test")
    assert ok.complete and ok.feasible and ok.j == ok.j_size == 0 and ok.j_by_axis == {}
    empty = act(s, "move", smp(5), "train")
    assert empty.complete and not empty.feasible and empty.j is None
    assert any(i.code == "EMPTY_PARTITION" and i.partition == "val" for i in empty.issues)
    assert act(s, "move", smp(5), "val") == ok
    assert a.to_dict() == original


def test_size_and_axis_penalties():
    parts = ("train", "train", "val", "val", "test", "test")
    a = build([1]*6, (2, 2, 2))
    v = filled(a, ("train", "train", "train", "val", "val", "test")).evaluate()
    assert v.j_size == v.j == F(1, 18) and not v.feasible
    assert v.partitions["train"].delta_count == v.partitions["train"].excess_count == 1
    assert v.partitions["test"].delta_pp == -F(100, 6)
    a = build([1]*6, (2, 2, 2), {"regime": "aaabbb", "pattern": "010101"})
    s = filled(a, parts)
    v = s.evaluate()
    assert v.j_size == 0 and v.j_by_axis == {"regime": 1, "pattern": 0} and v.j == 1
    assert not v.feasible
    q = v.partitions["test"].categories["regime"]["a"]
    assert (q.actual_count, q.target_count, q.delta_pp, q.excess_pp) == (0, 1, -50, 49)
    assert any((i.code, i.partition, i.axis, i.category) ==
               ("CATEGORY_OUT_OF_BOUNDS", "test", "regime", "a") for i in v.issues)
    assert act(s, "swap", smp(1), smp(5)).feasible
    assert act(s, "swap", smp(1), smp(5)) == v


def test_reference_table():
    rows = [(1400, 2800, 2100, 700), (300, 600, 450, 150), (300, 600, 450, 150)]
    values = [dict(zip(("low", "medium", "high", "stress"), row)) for row in rows]
    a = build([7000, 1500, 1500], axes={"regime": values})
    v = filled(a).evaluate()
    assert v.feasible and v.j == 0
    for p, counts in zip(PARTS, values):
        part = v.partitions[p]
        assert part.target_count == part.actual_count == sum(counts.values())
        assert (part.lower, part.upper) == (part.actual_count-100, part.actual_count+100)
        for key, n in counts.items():
            c = part.categories["regime"][key]
            assert c.actual_count == c.target_count == n and c.delta_pp == 0


@pytest.mark.parametrize("n,lo", [(1500, 135), (1505, 136)])
def test_inclusive(n, lo):
    for x in (lo-1, lo, 165, 166):
        c = category(n, x, F(1, 10), F(1, 100))
        assert (c.lower, c.upper) == (lo, 165)
        assert c.excess_count == int(x not in (lo, 165))
        assert (c.excess_pp > 0) == bool(c.excess_count)


def test_clipping_and_empty_interval():
    for eps, expected in ((F(1, 10), 0), (F(1, 10)-F(1, 10**30), 1)):
        assert category(10, 0, F(1, 10), eps).lower == expected
        assert category(10, 10, F(9, 10), eps).upper == 10-expected
    assert category(10, 10, F(9, 10), F(1, 5)).upper == 10
    a = build([1]*9, (2, 3, 4), {"regime": "aaabbbbbb"}, allocation_tolerance_pp=0)
    v = filled(a, ("train",)*2 + ("val",)*3 + ("test",)*4).evaluate()
    c = v.partitions["train"].categories["regime"]["a"]
    assert (c.lower, c.upper) == (1, 0) and not v.feasible
    assert any(i.code == "EMPTY_CATEGORY_INTERVAL" and i.category == "a"
               and i.partition == "train" for i in v.issues)


def test_fractional_target_and_effective_limit():
    with localcontext() as ctx:
        ctx.prec = 1
        a = build([5, 1, 1], size_tolerance_pp=Decimal("20.000000000000000001"))
        v = filled(a).evaluate()
        t = v.partitions["train"]
        assert t.target_count == F(49, 10) and (t.upper, t.effective_upper) == (6, 5)
        assert v.feasible and v.j == F(3, 9800)


def test_denominators_and_joint_swap():
    a = build([2, 1, 3, 3], (3, 3, 3), {"regime": ["ab", "b", "abb", "abb"]})
    s = filled(a, ("train", "train", "val", "test"))
    before = s.snapshot()
    changed = act(s, "move", smp(3), "val")
    for p, n in (("train", 2), ("val", 4)):
        c = changed.partitions[p].categories["regime"]["a"]
        assert c.actual_count == 1 and c.actual_share == F(1, n)
        assert c.lower > c.upper
    act(s, "move", smp(3), "train")
    assert s.snapshot() == before
    changed = act(s, "swap", smp(1), smp(4))
    assert not changed.feasible and changed.j_size == F(2, 81)
    act(s, "swap", smp(1), smp(4))
    assert s.snapshot() == before


def test_invalid_actions_and_frozen_views():
    a = build([1]*6, (2, 2, 2), {"family": "ababab"})
    s, other = AllocationState(a), AllocationState(a)
    s.assign(smp(1), "train")
    s.assign(smp(2), "train")
    shot = s.snapshot()
    for name, args, msg in (
        ("assign", (smp(1), "val"), "already"), ("move", (smp(1), "train"), "Same partition"),
        ("assign", (smp(3), "other"), "Unknown partition"), ("move", (smp(4), "test"), "Unassigned"),
        ("swap", (smp(1), smp(1)), "Same group"), ("swap", (smp(2), smp(3)), "Unassigned"),
        ("swap", (smp(1), smp(2)), "Same partition"), ("move", (smp(1), None), "Unknown partition"),
        ("swap", (smp(1), smp(9)), "Unknown group"), ("assign", (a.dataset_id, "val"), "Unknown group"),
    ):
        for prefix in ("trial_", ""):
            with pytest.raises(AllocationError, match=msg):
                getattr(s, prefix+name)(*args)
            assert s.snapshot() == shot
    with pytest.raises(TypeError):
        shot.assignments[smp(1)] = "val"
    with pytest.raises(TypeError):
        shot.score.partitions["train"].categories["family"]["a"] = None
    with pytest.raises(AttributeError):
        shot.score.partitions["train"].categories["family"]["a"].actual_count = 0
    with pytest.raises(TypeError):
        shot.analysis.groups[0].category_counts["family"]["a"] = 0
    stale = s.trial_assign(smp(3), "val")
    s.move(smp(2), "test")
    assert s.assign(smp(3), "val") != stale
    assert shot.assignments[smp(2)] == "train" and other.evaluate().free_groups == 6


def oracle(a, destinations, v):
    """No incremental counters, production intervals, rounded shares or scoring helpers."""
    k = sum(g.size for g in a.groups)
    selected = list(zip(a.groups, destinations, strict=True))
    assert v.free_groups == destinations.count(None)
    assert v.free_samples == sum(g.size for g, p in selected if p is None)
    complete = None not in destinations
    assert v.complete == complete
    ok = defined = complete
    size = F(0)
    axes = {axis: F(0) for axis in a.spec.stratify_by}
    eps = F(a.spec.allocation_tolerance_pp)/100
    for part in PARTS:
        groups = [g for g, p in selected if p == part]
        n = sum(g.size for g in groups)
        t = a.spec.counts[part]
        actual = v.partitions[part]
        assert actual.actual_count == n and actual.target_count == t
        assert actual.lower == actual.upper == t
        ok &= n == t
        defined &= n > 0
        size += F(n-t, k)**2
        for axis in axes:
            universe = set().union(*(g.category_counts[axis] for g in a.groups))
            local = actual.categories[axis]
            assert set(local) == universe and sum(c.actual_count for c in local.values()) == n
            for key, c in local.items():
                target = F(sum(g.category_counts[axis].get(key, 0) for g in a.groups), k)
                count = sum(g.category_counts[axis].get(key, 0) for g in groups)
                assert c.actual_count == count and c.target_count == n*target
                assert c.target_share == target and c.delta_count == count-n*target
                if n == 0:
                    assert c.lower is c.upper is c.actual_share is c.delta_pp is None
                    continue
                delta = F(count, n)-target
                lo = max(0, -((-n*(target-eps)) // 1))
                hi = min(n, (n*(target+eps)) // 1)
                assert (c.lower, c.upper, c.delta_pp) == (lo, hi, 100*delta)
                ok &= abs(delta) <= eps
                axes[axis] += delta**2
    assert v.feasible == ok and bool(v.issues) != ok
    if defined:
        assert (v.j_size, v.j_by_axis, v.j) == (size, axes, size+sum(axes.values()))
    else:
        assert v.j_size is v.j_by_axis is v.j is None


def example(m):
    sizes = [1+i%3 for i in range(m)]
    axes = {axis: [str((i//stride)%2)*n for i, n in enumerate(sizes)]
            for axis, stride in (("family", 1), ("pattern", 2))}
    k = sum(sizes)
    return build(sizes, (k//3, k//3, k-2*(k//3)), axes, allocation_tolerance_pp=40)


def test_all_assignments():
    a = example(6)
    for choices in product(PARTS, repeat=a.group_count):
        s = AllocationState(a)
        for g, p in zip(a.groups, choices):
            s.assign(g.min_sample_id, p)
        oracle(a, choices, s.evaluate())


@pytest.mark.parametrize("m", [6, 51])
def test_long_sequence(m):
    a = example(m)
    rng = Random(42)
    s = AllocationState(a)
    ids = [g.min_sample_id for g in a.groups]
    choices = [None]*m
    for i, label in enumerate(ids):
        choices[i] = rng.choice(PARTS)
        oracle(a, choices, act(s, "assign", label, choices[i]))
    for _ in range(300):
        i, j = rng.sample(range(m), 2)
        if choices[i] != choices[j] and rng.randrange(2):
            choices[i], choices[j] = choices[j], choices[i]
            v = act(s, "swap", ids[i], ids[j])
        else:
            choices[i] = rng.choice([p for p in PARTS if p != choices[i]])
            v = act(s, "move", ids[i], choices[i])
        assert tuple(s.snapshot().assignments.values()) == tuple(choices)
        oracle(a, choices, v)


def test_bounded_group_access():
    class IndexedOnly:
        def __init__(self, data):
            self.data = data
            self.reads = 0

        def __getitem__(self, index):
            assert not isinstance(index, slice)
            self.reads += 1
            return self.data[index]

        def __contains__(self, label):
            return label in self.data

        def __iter__(self):
            raise AssertionError("full scan")

    a = example(1000)
    s = AllocationState(a)
    x, y, z = (g.min_sample_id for g in a.groups[:3])
    s.assign(x, "train")
    s.assign(y, "test")
    object.__setattr__(a, "groups", IndexedOnly(a.groups))
    s._assignments = IndexedOnly(s._assignments)
    s._indices = IndexedOnly(s._indices)
    s.trial_assign(z, "val")
    s.trial_move(x, "val")
    s.trial_swap(x, y)
    assert a.groups.reads == s._assignments.reads == 4 and s._indices.reads <= 12
