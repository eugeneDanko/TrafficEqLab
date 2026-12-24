"""One deterministic whole-group construction. No retries or local search."""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, lcm
from random import Random

from ..core.identifiers import ObjectId
from ..core.randomness import child_seed
from .allocation import AllocationSnapshot, AllocationState
from .records import SplitAnalysis
from .specification import PARTS

VERSION = "grouped_greedy_v1"
_EXAMPLE_LIMIT = 20
_REASONS = ("EMPTY_PARTITIONS", "SIZE", "CARRIERS", "CATEGORY_SAMPLES")
_INDICES = range(len(PARTS))


@dataclass(frozen=True, slots=True)
class DeadlockExample:
    step: int
    label: ObjectId
    reasons: tuple[tuple[str, tuple[str, ...]], ...]
    selected: str


@dataclass(frozen=True, slots=True)
class EqualSizeEvidence:
    group_size: int
    group_count: int
    intervals: tuple[tuple[str, int, int], ...]
    lower_sum: int
    upper_sum: int
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ConstructionResult:
    snapshot: AllocationSnapshot
    attempt: int
    path: str
    assignments_count: int
    probes: int
    increment_probes: int
    deadlocks: int
    deadlock_examples: tuple[DeadlockExample, ...]
    equal_size_evidence: EqualSizeEvidence | None
    version: str = VERSION


class _Problem:
    """Canonical integer coordinates for sizes, targets and selected categories."""

    def __init__(self, analysis):
        self.groups = analysis.groups
        self.k = k = analysis.sample_count
        spec = analysis.spec
        self.lower = tuple(analysis.bounds[p]["lower"] for p in PARTS)
        self.upper = tuple(analysis.bounds[p]["upper"] for p in PARTS)
        self.effective = tuple(analysis.bounds[p]["effective_upper"] for p in PARTS)
        targets = [Fraction(spec.counts[p]) if spec.counts is not None
                   else k * Fraction(spec.fractions[p]) for p in PARTS]
        self.scale = lcm(*(t.denominator for t in targets))
        self.targets = tuple(int(t*self.scale) for t in targets)

        counts = analysis.statistics["category_counts"]
        keys = [(axis, c) for axis in spec.stratify_by for c in sorted(counts[axis])]
        self.totals = tuple(counts[f][c] for f, c in keys)
        tolerance = Fraction(spec.allocation_tolerance_pp)/100
        minimum = [max(0, Fraction(n, k)-tolerance) for n in self.totals]
        self.required = tuple(i for i, q in enumerate(minimum) if q > 0)
        self.needs = tuple(tuple(ceil(lo*q) for lo in self.lower) for q in minimum)
        self.carriers = [0]*len(keys)
        self.local = []
        if keys:
            indices = {key: i for i, key in enumerate(keys)}
            for group in self.groups:
                local = {indices[f, c]: n for f in spec.stratify_by
                         for c, n in group.category_counts[f].items() if n > 0}
                self.local.append(local)
                for i in local:
                    self.carriers[i] += 1

    def priority(self, i, tie):
        group = self.groups[i]
        counts = self.local[i] if self.local else {}
        rare = max((Fraction(1, self.carriers[c]) for c in self.required if c in counts),
                   default=0)
        concentration = max((Fraction(n, self.totals[c]) for c, n in counts.items()), default=0)
        fits = sum(group.size <= u for u in self.effective)
        return fits, -rare, -concentration, -group.size, tie, group.min_sample_id.number

    def ordered(self, rng, variant=0):
        def key(i):
            fits, rare, concentration, size, tie, label = self.priority(i, rng.getrandbits(64))
            if variant == 1:
                return fits, rare, tie, label
            if variant == 2:
                return fits, size, rare, concentration, tie, label
            return fits, rare, concentration, size, tie, label
        return sorted(range(len(self.groups)), key=key)


def _equal_bounds(problem, size):
    m = len(problem.groups)
    bounds = tuple((p, (lo+size-1)//size, hi//size)
                   for p, lo, hi in zip(PARTS, problem.lower, problem.upper))
    low = sum(lo for _, lo, _ in bounds)
    high = sum(hi for _, _, hi in bounds)
    reasons = [f"EMPTY_INTERVAL:{p}" for p, lo, hi in bounds if lo > hi]
    if low > m:
        reasons.append("LOWER_SUM")
    if high < m:
        reasons.append("UPPER_SUM")
    return EqualSizeEvidence(size, m, bounds, low, high, tuple(reasons))


def _equal(problem, bounds, priority, construction):
    # The common positive factor s in the marginal cost can be dropped.
    step = bounds.group_size * problem.scale
    counts = [lo for _, lo, _ in bounds.intervals]
    probes = 0
    for _ in range(bounds.group_count - bounds.lower_sum):
        choices = []
        for p, (_, _, hi) in enumerate(bounds.intervals):
            if counts[p] < hi:
                cost = step*(2*counts[p]+1) - 2*problem.targets[p]
                choices.append((cost, construction.getrandbits(64), p))
        probes += len(choices)
        counts[min(choices)[2]] += 1

    labels = [g.min_sample_id for g in problem.groups]
    priority.shuffle(labels)
    destinations = (part for part, n in zip(PARTS, counts) for _ in range(n))
    return zip(labels, destinations, strict=True), probes


class _Pass:
    def __init__(self, problem):
        self.problem = problem
        self.remaining = problem.k
        self.free = len(problem.groups)
        self.samples = list(problem.totals)
        self.carriers = problem.carriers.copy()
        self.sizes = [0]*len(PARTS)
        self.counts = [[0]*len(PARTS) for _ in problem.totals]
        self.probes = self.deadlocks = 0
        self.examples = []

    def _take(self, i):
        # Remove exactly once, before comparing the three prospective destinations.
        size = self.problem.groups[i].size
        local = self.problem.local[i] if self.problem.local else {}
        self.remaining -= size
        self.free -= 1
        for c, n in local.items():
            self.samples[c] -= n
            self.carriers[c] -= 1
        return size, local

    def _probe(self, destination, size, local):
        """Return four nonnegative deficits and D scaled by K**4 * scale**2."""
        problem = self.problem
        k, scale = problem.k, problem.scale
        assigned = k - self.remaining
        sizes = self.sizes.copy()
        sizes[destination] += size
        empty = max(0, sizes.count(0)-self.free)
        over = sum(max(0, n-u) for n, u in zip(sizes, problem.effective))
        missing = sum(max(0, lo-n) for lo, n in zip(problem.lower, sizes))
        room = sum(problem.upper) - sum(sizes)
        capacity = over + max(0, missing-self.remaining) + max(0, self.remaining-room)
        lack_groups = lack_samples = balance = 0
        for c, total in enumerate(problem.totals):
            row = self.counts[c].copy()
            row[destination] += local.get(c, 0)
            needs = problem.needs[c]
            if needs[0]:  # L_p >= 1, so a positive lower share requires every partition.
                lack_groups += max(0, row.count(0)-self.carriers[c])
                need = sum(max(0, b-n) for b, n in zip(needs, row))
                lack_samples += max(0, need-self.samples[c])
            balance += sum((k*v-n*total)**2 for v, n in zip(row, sizes))
        distance = sum((k*scale*n-assigned*t)**2 for n, t in zip(sizes, problem.targets))
        return empty, capacity, lack_groups, lack_samples, distance + scale**2 * balance

    def place(self, order, rng, diversify=False):
        for step, i in enumerate(order, 1):
            label = self.problem.groups[i].min_sample_id
            size, local = self._take(i)
            options = [(*self._probe(p, size, local), rng.getrandbits(64), p) for p in _INDICES]
            self.probes += len(options)
            # Any admissible step has four zeros and outranks every rejected one.
            best = min(options)
            if diversify and not any(best[:4]):
                allowed = sorted(o for o in options if not any(o[:4]))
                best = rng.choice(allowed[:2])
            dst = best[-1]
            if any(best[:4]):
                self.deadlocks += 1
                if len(self.examples) < _EXAMPLE_LIMIT:
                    reasons = tuple((p, tuple(key for key, n in zip(_REASONS, option) if n))
                                    for p, option in zip(PARTS, options))
                    self.examples.append(DeadlockExample(step, label, reasons, PARTS[dst]))
            self.sizes[dst] += size
            for c, n in local.items():
                self.counts[c][dst] += n
            yield label, PARTS[dst]


def construct(analysis: SplitAnalysis, *, attempt: int = 0) -> ConstructionResult:
    """Build one complete assignment. Only snapshot.score determines feasibility."""
    if type(attempt) is not int or not 0 <= attempt < 2**63:
        raise ValueError("Expected a nonnegative int64 attempt")
    return _construct(analysis, attempt, 0)


def _construct(analysis, attempt, variant):
    state = AllocationState(analysis)
    problem = _Problem(analysis)
    priority = Random(child_seed(analysis.spec.seed, [VERSION, attempt, "priority"]))
    construction = Random(child_seed(analysis.spec.seed, [VERSION, attempt, "construction"]))
    evidence = None
    size = problem.groups[0].size
    if not analysis.spec.stratify_by and all(g.size == size for g in problem.groups):
        evidence = _equal_bounds(problem, size)
        if not evidence.reasons:
            pairs, increments = _equal(problem, evidence, priority, construction)
            state.load_complete(pairs)
            return ConstructionResult(state.snapshot(), attempt, "equal_size", analysis.group_count,
                                      0, increments, 0, (), None)

    run = _Pass(problem)
    state.load_complete(run.place((problem.ordered(priority, variant) if variant else problem.ordered(priority)), construction, variant == 3))
    path = "equal_size_fallback" if evidence else "general"
    return ConstructionResult(state.snapshot(), attempt, path, analysis.group_count,
                              run.probes, 0, run.deadlocks, tuple(run.examples), evidence)
