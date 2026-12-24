"""Read-only precheck over one published Dataset."""

from contextlib import closing
from dataclasses import dataclass
from pathlib import PurePosixPath

from ..core.hashing import file_sha256
from ..registry.repositories import datasets as sql
from ..storage import CorruptPackage
from .audit import verify
from .audit_records import SplitAudit
from .feasibility import check
from .grouping import group
from .identity import metadata_hash
from . import access, export, publication
from .split import Split
from .preview import SplitPreview, make_preview
from .records import SplitAnalysis
from .specification import SplitSpec

_BATCH_SIZE = 1000


def _state(ds):
    from ..datasets.access import _registered

    with sql.session(ds._project) as (db, _, info):
        op, key = _registered(db, info.project_id, ds.dataset_id)
        if key != ds._binding or info.project_id != ds.project_id:
            raise CorruptPackage(f"{ds.dataset_id}: changed Dataset binding")
        sql.verify_index(db, op, ds._values, ds.sample_ids)
        return op, sql.audit_stamp(db, key[2])


def _confirm_files(project, op):
    store = project.storage
    m = op.manifest
    disk = store.read_manifest(m.root, m.address, expected_sha256=op.prepared.sha256)
    folder = PurePosixPath(m.address).parent
    if disk != m or {p.name for p in store.resolve(m.root, str(folder)).iterdir()} != {
            PurePosixPath(m.address).name, *(entry.path for entry in m.files)}:
        raise CorruptPackage(f"{op.object_id}: changed package")
    for entry in m.files:
        path = store.resolve(m.root, str(folder / entry.path))
        if path.stat().st_size != entry.size or file_sha256(path) != entry.sha256:
            raise CorruptPackage(f"{op.object_id}: changed {entry.path}")


@dataclass(frozen=True, slots=True)
class SplitService:
    project: object

    def analyze(self, spec: SplitSpec) -> SplitAnalysis:
        return self._analyze(spec, False)

    def preview(self, spec: SplitSpec) -> SplitPreview:
        return self._analyze(spec, True)

    def audit(self, preview: SplitPreview) -> SplitAudit:
        if type(preview) is not SplitPreview:
            raise TypeError("Expected SplitPreview")
        ds = self.project.datasets.load(preview.dataset_id, verify="standard")
        initial = _state(ds)
        with closing(ds.iter_metadata(batch_size=_BATCH_SIZE)) as stream:
            rows = tuple(stream)
        result = verify(ds, rows, preview)
        _confirm_files(self.project, initial[0])
        if _state(ds) != initial:
            raise CorruptPackage(f"{ds.dataset_id}: source changed during audit")
        return result

    def publish(self, preview: SplitPreview, *, audit: SplitAudit, request_key: str) -> publication.SplitPublicationResult:
        return publication.publish(self.project, preview, audit=audit, request_key=request_key)

    def recover(self, *, request_key: str) -> publication.SplitPublicationResult:
        return publication.recover(self.project, request_key=request_key)

    def export_attempt(self, preview, *, audit, attempt_key, render=True) -> export.SplitAttempt:
        return export.export_attempt(self.project, preview, audit=audit, attempt_key=attempt_key, render=render)

    def load_attempt(self, *, attempt_key) -> export.SplitAttempt:
        return export.load_attempt(self.project, attempt_key=attempt_key)

    def load(self, split_id) -> Split:
        return access.load(self.project, split_id)

    def _analyze(self, spec, preview):
        if type(spec) is not SplitSpec:
            raise TypeError("Expected SplitSpec")
        ds = self.project.datasets.load(spec.dataset_id, verify="standard")
        if ds.dataset_id != spec.dataset_id:
            raise CorruptPackage("Unexpected Dataset ID")
        initial = _state(ds)
        hashes = []

        def observe(rows):
            for row in rows:
                hashes.append(metadata_hash(row))
                yield row

        with closing(ds.iter_metadata(batch_size=_BATCH_SIZE)) as rows:
            groups, stats = group(spec, ds.sample_ids, ds.sample_hashes, observe(rows) if preview else rows)
        bounds, issues = check(spec, len(ds), groups, stats)
        result = SplitAnalysis(
            spec, ds.project_id, ds.dataset_id, ds.dataset_hash, ds.membership_hash,
            ds.publication_hash, len(ds), len(groups), max(g.size for g in groups),
            groups, bounds, stats, "infeasible" if issues else "precheck_passed",
            "INFEASIBLE_CONSTRAINTS" if issues else None, issues,
        )
        if preview:
            result = make_preview(result, ds.sample_ids, hashes)
        _confirm_files(self.project, initial[0])
        if _state(ds) != initial:
            raise CorruptPackage(f"{ds.dataset_id}: source changed during analysis")
        return result
