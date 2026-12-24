"""Read-only, portable preview of a grouped candidate."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from uuid import UUID

from ..core.identifiers import ObjectId
from .candidates import find_candidate
from .identity import assignment_hash, report_hash, source_hash, specification_hash, wire
from .records import SplitIssue, _Result
from .search import Attempt, Limits
from .specification import PARTS, SplitSpec
from .statistics import AllocationScore


@dataclass(frozen=True, slots=True, repr=False)
class SplitPreview(_Result):
    project_id: UUID
    dataset_id: ObjectId
    dataset_hash: str
    membership_hash: str
    publication_hash: str
    spec: SplitSpec
    sample_count: int
    group_count: int
    bounds: Mapping
    version: str
    limits: Limits
    attempts: tuple[Attempt, ...]
    best_attempt: int | None
    stop: str
    status: str
    reason_code: str | None
    issues: tuple[SplitIssue, ...]
    score: AllocationScore | None
    labels: tuple[ObjectId, ...]
    assignments: Mapping[ObjectId, str]
    partitions: Mapping[str, tuple[ObjectId, ...]]
    source_hash: str
    specification_hash: str
    assignment_hash: str | None
    preview_hash: str

    @property
    def can_publish(self):
        return False

    def summary(self):
        return dict(dataset_id=str(self.dataset_id), status=self.status, reason_code=self.reason_code,
                    samples=self.sample_count, groups=self.group_count, attempts=len(self.attempts),
                    best_attempt=self.best_attempt, stop=self.stop, can_publish=False,
                    moves=sum(t.moves for t in self.attempts), swaps=sum(t.swaps for t in self.attempts),
                    sizes={p: len(ids) for p, ids in self.partitions.items()},
                    j=wire(self.score.j) if self.score else None)

    def distribution(self, axis):
        if axis not in self.spec.stratify_by or self.score is None:
            raise ValueError("No statistics for this axis")
        return {p: wire(self.score.partitions[p].categories[axis]) for p in PARTS}

    def to_dict(self):
        return dict(wire(self), can_publish=False)

    def __repr__(self):
        return f"SplitPreview({self.dataset_id}, {self.status}, K={self.sample_count}, M={self.group_count})"


def make_preview(a, ids, rows):
    result = find_candidate(a)
    source = source_hash(a, rows)
    spec = specification_hash(a.spec, result.version, result.limits)
    labels = ()
    assignments = {}
    partitions = {}
    digest = None
    if result.snapshot is not None:
        assignments = result.snapshot.assignments
        by_member = {member: g.min_sample_id for g in a.groups for member in g.sample_ids}
        labels = tuple(by_member[member] for member in ids)
        partitions = {p: tuple(i for i, g in zip(ids, labels) if assignments[g] == p)
                      for p in PARTS}
        digest = assignment_hash(source, spec, labels, assignments, partitions)
    preview = SplitPreview(
        a.project_id, a.dataset_id, a.dataset_hash, a.membership_hash, a.publication_hash,
        a.spec, a.sample_count, a.group_count, a.bounds, result.version, result.limits,
        result.attempts, result.best_attempt, result.stop, result.status, result.reason_code,
        result.issues, result.score, labels, assignments, partitions, source, spec, digest, "",
    )
    return replace(preview, preview_hash=report_hash("split-preview", preview, "preview_hash"))
