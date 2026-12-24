"""A verified immutable split and its three sparse Dataset views."""

from dataclasses import dataclass
from uuid import UUID

from ..core.identifiers import ObjectId

from .audit_records import SplitAudit
from .preview import SplitPreview
from .records import _Result
from .view import DatasetView


@dataclass(frozen=True, slots=True)
class SplitPublicationResult(_Result):
    split_id: ObjectId
    project_id: UUID
    dataset_id: ObjectId
    dataset_hash: str
    membership_hash: str
    dataset_publication_hash: str
    sample_count: int
    source_hash: str
    specification_hash: str
    assignment_hash: str
    preview_hash: str
    audit_hash: str
    split_hash: str
    publication_hash: str
    manifest_sha256: str
    created_at: str
    reused: bool


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Split:
    registration: SplitPublicationResult
    preview: SplitPreview
    audit: SplitAudit
    train: DatasetView
    val: DatasetView
    test: DatasetView

    @property
    def split_id(self):
        return self.registration.split_id

    @property
    def dataset_id(self):
        return self.registration.dataset_id

    @property
    def project_id(self):
        return self.registration.project_id

    @property
    def split_hash(self):
        return self.registration.split_hash

    @property
    def publication_hash(self):
        return self.registration.publication_hash

    @property
    def spec(self):
        return self.preview.spec

    def __len__(self):
        return self.preview.sample_count

    def __repr__(self):
        return (f"Split({self.split_id}, {self.dataset_id}, train={len(self.train)}, "
                f"val={len(self.val)}, test={len(self.test)})")
