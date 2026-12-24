"""Project-bound dataset operations."""

from contextlib import closing
from uuid import UUID

from ..registry.repositories import runs
from .audit_records import DatasetAudit
from .dataset import Dataset
from .records import DatasetPreview, DatasetPublicationResult
from .selection import collect, finish
from .specification import DatasetSpec


class DatasetService:
    def __init__(self, project):
        self.project = project

    def preview(self, spec: DatasetSpec, *, batch_size=1000) -> DatasetPreview:
        if not isinstance(spec, DatasetSpec):
            raise TypeError("Expected DatasetSpec")
        if type(batch_size) is not int:
            raise TypeError("batch_size must be an integer")
        if not 1 <= batch_size <= 2**31 - 1:
            raise ValueError("batch_size outside SQLite fetchmany range")
        from ..generation.series.catalog import candidates

        with runs.catalog_session(self.project) as (db, uid):
            with closing(candidates(db, uid, spec.run_ids, spec.sample_ids, batch_size)) as rows:
                result = collect(spec, rows)
        return finish(spec, UUID(uid), *result)

    def load(self, dataset_id, *, verify="standard") -> Dataset:
        """Open an existing DS without recovery, migration or status changes."""
        from .access import load

        return load(self.project, dataset_id, verify)

    def audit(self, dataset_id, *, level="standard", max_issues=1000) -> DatasetAudit:
        """Check a Dataset without repair. Only full reads physical transport files."""
        from .audit import audit

        return audit(self.project, dataset_id, level, max_issues)

    def publish(self, preview: DatasetPreview, *, request_key: str) -> DatasetPublicationResult:
        """Register exactly the reviewed members using a durable request key."""
        from .publication import publish

        return publish(self.project, preview, request_key)

    def recover(self, *, request_key: str) -> DatasetPublicationResult:
        """Resume an existing DS publication by key without selecting again."""
        from .publication import recover

        return recover(self.project, request_key)
