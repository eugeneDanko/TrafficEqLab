"""Internal whole-group allocation. The caller chooses every action."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..core.identifiers import ObjectId, ObjectType
from .feasibility import check
from .records import SplitAnalysis, SplitGroup
from .specification import PARTS, SplitSpec
from .statistics import AllocationScore, Targets, partition, score


class InvalidAnalysisError(ValueError):
    """The input is inconsistent with a successful analysis."""


class InfeasibleAnalysisError(ValueError):
    def __init__(self, analysis):
        self.analysis = analysis
        self.issues = analysis.issues
        super().__init__(analysis.reason_code)


class AllocationError(ValueError):
    """Invalid action. Constraint violations instead appear in the score."""


def _sample(label):
    return type(label) is ObjectId and label.object_type is ObjectType.SAMPLE


def _counts(data, axis, size):
    values = data.get(axis) if isinstance(data, Mapping) else None
    if (not isinstance(values, Mapping)
            or any(type(c) is not str or not c or type(n) is not int or n < 0
                   for c, n in values.items())
            or sum(values.values()) != size):
        raise InvalidAnalysisError(f"Invalid counts for {axis}")
    return values


def _validate(a):
    if type(a) is not SplitAnalysis:
        raise InvalidAnalysisError("Expected SplitAnalysis")
    if a.status == "infeasible":
        raise InfeasibleAnalysisError(a)
    if a.status != "precheck_passed" or a.reason_code is not None or a.issues != ():
        raise InvalidAnalysisError("Expected successful precheck")
    if type(a.spec) is not SplitSpec or a.dataset_id != a.spec.dataset_id:
        raise InvalidAnalysisError("Invalid dataset binding")
    if (any(type(n) is not int or n <= 0 for n in (a.sample_count, a.group_count, a.largest_group))
            or type(a.groups) is not tuple or len(a.groups) != a.group_count):
        raise InvalidAnalysisError("Invalid analysis dimensions")

    totals = {axis: Counter() for axis in a.spec.stratify_by}
    seen = set()
    last_label = 0
    for g in a.groups:
        if (type(g) is not SplitGroup or type(g.sample_ids) is not tuple
                or type(g.size) is not int or g.size <= 0 or len(g.sample_ids) != g.size):
            raise InvalidAnalysisError("Invalid group size")
        label = g.min_sample_id
        if not _sample(label) or label != g.sample_ids[0] or label.number <= last_label:
            raise InvalidAnalysisError("Invalid or unordered group label")
        last_label = label.number
        previous = 0
        for member in g.sample_ids:
            if not _sample(member) or member.number <= previous or member in seen:
                raise InvalidAnalysisError("Invalid, duplicate or unordered SMP")
            seen.add(member)
            previous = member.number
        for axis, total in totals.items():
            total.update(_counts(g.category_counts, axis, g.size))
    if len(seen) != a.sample_count or max(g.size for g in a.groups) != a.largest_group:
        raise InvalidAnalysisError("Inconsistent sample count or largest group")

    if not isinstance(a.statistics, Mapping):
        raise InvalidAnalysisError("Missing statistics")
    for axis, total in totals.items():
        values = _counts(a.statistics.get("category_counts"), axis, a.sample_count)
        if dict(total) != values or min(values.values()) <= 0:
            raise InvalidAnalysisError(f"Inconsistent dataset counts for {axis}")

    try:
        expected, issues = check(a.spec, a.sample_count, a.groups, a.statistics)
    except (KeyError, TypeError) as exc:
        raise InvalidAnalysisError("Invalid precheck statistics") from exc
    if (issues or a.bounds != expected
            or any(type(n) is not int for b in a.bounds.values() for n in b.values())):
        raise InvalidAnalysisError("Inconsistent bounds or precheck")


@dataclass(frozen=True, slots=True)
class AllocationSnapshot:
    analysis: SplitAnalysis
    assignments: Mapping[ObjectId, str | None]
    score: AllocationScore


@dataclass(frozen=True, slots=True)
class AllocationStep:
    changes: tuple[tuple[ObjectId, str | None, str], ...]
    affected: tuple[str, ...]
    score: AllocationScore


class AllocationState:
    def __init__(self, analysis: SplitAnalysis):
        _validate(analysis)
        self._analysis = analysis
        self._targets = Targets.from_analysis(analysis)
        self._indices = {g.min_sample_id: i for i, g in enumerate(analysis.groups)}
        self._assignments = [None] * analysis.group_count
        initial = {p: partition(self._targets, analysis.bounds[p], p) for p in PARTS}
        self._score = score(self._targets, initial, analysis.group_count, analysis.sample_count)

    @property
    def analysis(self):
        return self._analysis

    def snapshot(self) -> AllocationSnapshot:
        assignments = {label: self._assignments[i] for label, i in self._indices.items()}
        return AllocationSnapshot(self.analysis, MappingProxyType(assignments), self._score)

    def evaluate(self) -> AllocationScore:
        return self._score

    def load_complete(self, assignments) -> AllocationScore:
        """Load a single complete iterable of (group, part) pairs on a fresh state."""
        if self._score.free_groups != self.analysis.group_count:
            raise AllocationError("Expected a fresh state")
        pending = [None] * self.analysis.group_count
        contributions = {p: [] for p in PARTS}
        for label, dst in assignments:
            if not _sample(label) or label not in self._indices:
                raise AllocationError("Unknown group")
            i = self._indices[label]
            if pending[i] is not None:
                raise AllocationError("Duplicate group")
            if type(dst) is not str or dst not in PARTS:
                raise AllocationError("Unknown partition")
            pending[i] = dst
            contributions[dst].append((1, self.analysis.groups[i]))
        if None in pending:
            raise AllocationError("Missing group")

        parts = {p: partition(self._targets, self.analysis.bounds[p], p, changes=contributions[p])
                 for p in PARTS}
        result = score(self._targets, parts, 0, 0)
        self._assignments, self._score = pending, result
        return result

    def _source(self, label):
        if not _sample(label) or label not in self._indices:
            raise AllocationError("Unknown group")
        return self._assignments[self._indices[label]]

    def _trial(self, changes):
        contributions = {}
        free_groups, free_samples = self._score.free_groups, self._score.free_samples
        for label, src, dst in changes:
            if type(dst) is not str or dst not in PARTS:
                raise AllocationError("Unknown partition")
            group = self.analysis.groups[self._indices[label]]
            if src is None:
                free_groups -= 1
                free_samples -= group.size
            else:
                contributions.setdefault(src, []).append((-1, group))
            contributions.setdefault(dst, []).append((1, group))

        parts = dict(self._score.partitions)
        for p, signed in contributions.items():
            parts[p] = partition(self._targets, self.analysis.bounds[p], p, parts[p], signed)
        result = score(self._targets, parts, free_groups, free_samples)
        return AllocationStep(changes, tuple(contributions), result)

    def trial_assign(self, group_id: ObjectId, partition: str) -> AllocationStep:
        if self._source(group_id) is not None:
            raise AllocationError("Group already assigned")
        return self._trial(((group_id, None, partition),))

    def trial_move(self, group_id: ObjectId, partition: str) -> AllocationStep:
        src = self._source(group_id)
        if src is None:
            raise AllocationError("Unassigned source")
        if src == partition:
            raise AllocationError("Same partition")
        return self._trial(((group_id, src, partition),))

    def trial_swap(self, first_id: ObjectId, second_id: ObjectId) -> AllocationStep:
        a, b = self._source(first_id), self._source(second_id)
        if first_id == second_id:
            raise AllocationError("Same group")
        if a is None or b is None:
            raise AllocationError("Unassigned source")
        if a == b:
            raise AllocationError("Same partition")
        return self._trial(((first_id, a, b), (second_id, b, a)))

    def _apply(self, step):
        for label, _, dst in step.changes:
            self._assignments[self._indices[label]] = dst
        self._score = step.score
        return step

    def assign(self, group_id: ObjectId, partition: str) -> AllocationStep:
        return self._apply(self.trial_assign(group_id, partition))

    def move(self, group_id: ObjectId, partition: str) -> AllocationStep:
        return self._apply(self.trial_move(group_id, partition))

    def swap(self, first_id: ObjectId, second_id: ObjectId) -> AllocationStep:
        return self._apply(self.trial_swap(first_id, second_id))
