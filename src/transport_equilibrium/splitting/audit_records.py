"""Immutable evidence for one independently verified candidate."""

from collections.abc import Mapping
from dataclasses import dataclass
from uuid import UUID

from ..core.identifiers import ObjectId
from .identity import report_hash, wire
from .records import _Result, SplitIssue
from .specification import SplitSpec


@dataclass(frozen=True, slots=True, repr=False)
class SplitAudit(_Result):
    project_id: UUID
    dataset_id: ObjectId
    dataset_hash: str
    membership_hash: str
    publication_hash: str
    spec: SplitSpec
    source_hash: str
    specification_hash: str
    assignment_hash: str | None
    preview_hash: str
    version: str
    status: str
    issues: tuple[SplitIssue, ...]
    issue_counts: Mapping[str, int]
    intersections: Mapping
    distributions: Mapping
    measurements: Mapping
    audit_hash: str

    @property
    def can_publish(self):
        return (self.status == "passed" and not self.issues and not self.issue_counts
                and self.assignment_hash is not None
                and self.audit_hash == report_hash("split-audit", self, "audit_hash"))

    def summary(self):
        return dict(status=self.status, dataset_id=str(self.dataset_id),
                    issues=sum(self.issue_counts.values()), can_publish=self.can_publish)

    def to_dict(self):
        return dict(wire(self), can_publish=self.can_publish)

    def __repr__(self):
        return f"SplitAudit({self.dataset_id}, {self.status}, issues={sum(self.issue_counts.values())})"
