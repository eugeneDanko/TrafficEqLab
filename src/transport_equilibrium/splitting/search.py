"""Bounded local steps on whole groups. Only exact trials may authorize changes."""

from dataclasses import dataclass
from fractions import Fraction
from random import Random

from ..core.randomness import child_seed
from .allocation import AllocationState
from .construction import VERSION
from .specification import PARTS


@dataclass(frozen=True, slots=True)
class Limits:
    budget: int
    attempts: int = 4
    width: int = 32
    exact_width: int = 4
    stagnation: int = 500
    empty_rounds: int = 32
    repair_percent: int = 60


@dataclass(frozen=True, slots=True)
class Attempt:
    number: int
    path: str
    assignments: int
    placements: int
    increments: int
    deadlocks: int
    initial: tuple
    final: tuple
    stop: str
    rounds: int = 0
    fast: int = 0
    exact: int = 0
    moves: int = 0
    swaps: int = 0
    repair_exact: int = 0


def rank(score):
    empty = 0
    violation = Fraction(0)
    for p in score.partitions.values():
        empty += not p.actual_count
        violation += p.excess_pp
        if p.actual_count:
            violation += sum(c.excess_pp for axis in p.categories.values() for c in axis.values())
    key = (empty, violation / 100)
    return key if empty else (*key, score.j)


class _Pool:
    """Dense slots with constant-time indexed sampling and swap deletion."""
    def __init__(self):
        self.items = []
        self.positions = {}

    def add(self, i):
        self.positions[i] = len(self.items)
        self.items.append(i)

    def remove(self, i):
        pos = self.positions.pop(i)
        last = self.items.pop()
        if last != i:
            self.items[pos] = last
            self.positions[last] = pos


class _Index:
    def __init__(self, snapshot):
        self.groups = snapshot.analysis.groups
        self.axes = snapshot.analysis.spec.stratify_by
        self.pools = {}
        for i, g in enumerate(self.groups):
            self.update(i, snapshot.assignments[g.min_sample_id], True)

    def update(self, i, p, add):
        g = self.groups[i]
        keys = [None, g.size]
        keys.extend((f, c) for f in self.axes for c, n in g.category_counts[f].items() if n)
        for key in keys:
            if (p, key) not in self.pools:
                self.pools[p, key] = _Pool()
            pool = self.pools[p, key]
            if add:
                pool.add(i)
            else:
                pool.remove(i)

    def items(self, p, key=None):
        pool = self.pools.get((p, key))
        return pool.items if pool else ()

    def proposals(self, score, rng, width):
        parts = score.partitions
        directions = [(a, b) for a in PARTS if self.items(a) for b in PARTS if b != a]
        rng.shuffle(directions)
        deficits = {}
        for p, stat in parts.items():
            deficits[p] = [(f, c) for f, axis in stat.categories.items()
                           for c, v in axis.items() if v.delta_count < 0]
        for j in range(width):
            a, b = directions[j % len(directions)]
            cycle = j // len(directions)
            source = self.items(a)
            if deficits[b] and cycle % 3 != 2:
                source = self.items(a, rng.choice(deficits[b])) or source
            i = rng.choice(source)
            other = self.items(b)
            if cycle % 2 and other:
                if cycle == 1:
                    other = self.items(b, self.groups[i].size) or other
                yield a, b, i, rng.choice(other)
            else:
                yield a, b, i, None

    def estimate(self, score, action):
        # Integer size violations, followed by a cheap squared-residual proxy.
        a, b, i, j = action
        x = self.groups[i]
        y = self.groups[j] if j is not None else None
        empty = overflow = residual = 0
        for p, stat in score.partitions.items():
            sign = int(p == b) - int(p == a)
            n = stat.actual_count + sign * (x.size - (y.size if y else 0))
            empty += not n
            overflow += max(0, stat.lower-n, n-stat.upper)
            residual += (n-stat.target_count)**2
            for f, axis in stat.categories.items():
                for c, v in axis.items():
                    delta = x.category_counts[f].get(c, 0) - (y.category_counts[f].get(c, 0) if y else 0)
                    residual += (v.actual_count + sign*delta - n*v.target_share)**2
        return empty, overflow, residual

    def args(self, action):
        _, b, i, j = action
        return self.groups[i].min_sample_id, b if j is None else self.groups[j].min_sample_id


def refine(built, limits, budget, round_limit):
    snap = built.snapshot
    initial = current = rank(snap.score)
    common = (built.attempt, built.path, built.assignments_count, built.probes,
              built.increment_probes, built.deadlocks, initial)
    if built.equal_size_evidence or built.path == "equal_size" or (snap.score.feasible and not snap.score.j):
        stop = ("INFEASIBLE_INTERVALS" if built.equal_size_evidence else
                "ZERO_OBJECTIVE" if not snap.score.j else "EQUAL_OPTIMUM")
        return snap, Attempt(*common, current, stop)

    state = AllocationState(snap.analysis)
    state.load_complete(snap.assignments.items())
    index = _Index(snap)
    streams = [Random(child_seed(snap.analysis.spec.seed, [VERSION, built.attempt, phase]))
               for phase in ("repair", "improvement")]
    rounds = fast = exact = moves = swaps = stalls = idle = repair = 0
    reserved = budget * limits.repair_percent // 100
    stop = "BUDGET_EXHAUSTED"
    while rounds < round_limit and exact < budget:
        rounds += 1
        score = state.evaluate()
        rng = streams[int(score.feasible)]
        options = {}
        for action in index.proposals(score, rng, limits.width):
            fast += 1
            if action not in options:
                options[action] = index.estimate(score, action)
        winner = None
        best = current
        # Unused repair capacity transfers immediately. If still infeasible at
        # the boundary, repair can borrow the improvement reserve.
        cap = reserved if not score.feasible and exact < reserved else budget
        width = min(limits.exact_width, cap-exact, limits.stagnation-stalls)
        for action in sorted(options, key=options.get)[:width]:
            trial = state.trial_move if action[3] is None else state.trial_swap
            candidate = trial(*index.args(action)).score
            exact += 1
            repair += not score.feasible
            stalls += 1
            key = rank(candidate)
            if key < best and (not score.feasible or candidate.feasible):
                winner, best = action, key
        idle = 0 if options else idle+1
        if winner is None:
            if stalls >= limits.stagnation or idle >= limits.empty_rounds:
                stop = "STAGNATION"
                break
            continue
        a, b, i, j = winner
        apply = state.move if j is None else state.swap
        new = apply(*index.args(winner)).score
        index.update(i, a, False)
        index.update(i, b, True)
        if j is None:
            moves += 1
        else:
            swaps += 1
            index.update(j, b, False)
            index.update(j, a, True)
        stalls = 0
        current = best
        if new.feasible and new.j == 0:
            stop = "ZERO_OBJECTIVE"
            break
    return state.snapshot(), Attempt(*common, current, stop, rounds, fast, exact, moves, swaps, repair)
