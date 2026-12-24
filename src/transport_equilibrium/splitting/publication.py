"""Split publication using the shared owner lock and the standard phases."""

from contextlib import closing
from pathlib import PurePosixPath

from ..core.identifiers import ObjectType as T
from ..datasets.access import _registered
from ..publication_service import PublicationHandler, PublicationRequest
from ..registry.exceptions import ObjectNotFoundError
from ..registry.repositories import datasets as source, splits as sql
from ..storage import PublicationConflict, Stage
from .audit import verify
from .audit_records import SplitAudit
from .files import read_package, write_package
from .plan import check_size, encode_plan, decode_plan, limit
from .preview import SplitPreview
from .snapshot import HANDLER, binding, check, make_snapshot
from .specification import PARTS
from .split import SplitPublicationResult


def _result(op, snap, audit, reused):
    v = snap.preview
    return SplitPublicationResult(op.object_id, v.project_id, v.dataset_id, v.dataset_hash,
                                  v.membership_hash, v.publication_hash, v.sample_count, v.source_hash,
                                  v.specification_hash, v.assignment_hash, v.preview_hash, audit.audit_hash,
                                  snap.split_hash, snap.publication_hash, op.prepared.sha256, op.created_at, reused)


def values(pk, snap, audit):
    v = snap.preview
    return (pk, v.spec.strategy, str(v.spec.seed), v.version, v.source_hash, v.specification_hash,
            v.assignment_hash, v.preview_hash, audit.audit_hash, snap.split_hash, snap.publication_hash,
            v.sample_count, v.group_count, *(len(v.partitions[p]) for p in PARTS))


def members(ds, v):
    offsets = dict.fromkeys(PARTS, 0)
    for i, (oid, g) in enumerate(zip(ds.sample_ids, v.labels, strict=True)):
        part = v.assignments[g]
        yield ds._binding[2], oid.number, i, g.number, part, offsets[part]
        offsets[part] += 1


def final(project, op, *, staging=False):
    binding(op)
    m = op.manifest
    folder = op.prepared.staging if staging else str(PurePosixPath(m.address).parent)
    stage = Stage(project.context.paths, m.root, m.address, m.object_id, m.schema_version, folder, m.project_id)
    return read_package(stage, m, op)


def confirm_source(db, ds, stamp):
    op, key = _registered(db, ds.project_id, ds.dataset_id)
    check(key == ds._binding and op == stamp[0], "source registration")
    source.verify_index(db, op, ds._values, ds.sample_ids)
    check(source.audit_stamp(db, key[2]) == stamp[1], "source membership or metadata changed")


def verified(project, snap, hashes=None):
    from .service import _state, _confirm_files, _BATCH_SIZE

    ds = project.datasets.load(snap.preview.dataset_id, verify="standard")
    stamp = _state(ds)
    with closing(ds.iter_metadata(batch_size=_BATCH_SIZE)) as stream:
        rows = tuple(stream)
    audit = verify(ds, rows, snap.preview)
    if hashes is not None:
        from .identity import metadata_hash
        hashes.extend(metadata_hash(r) for r in rows)
    check(audit.can_publish and make_snapshot(snap.preview, audit.to_dict()) == snap,
          "current audit differs from candidate")
    _confirm_files(project, stamp[0])
    check(_state(ds) == stamp, "source changed during verification")
    return ds, stamp, audit


class _Publisher:
    def __init__(self, project, request, snap):
        self.project = project
        self.request = request
        self.snap = snap
        self.expected = None
        self.checked = None

    def lookup(self, db, uid):
        op = source.lookup(db, uid, self.request.request_key)
        if uid != self.request.project_id or op and (op.request != self.request or op.handler != HANDLER):
            raise PublicationConflict("Different SPL request, handler or project")
        if self.expected:
            check(op and (sql.identity(db, op)[0], op.reservation_id, op.object_id, op.created_at)
                  == self.expected, "operation changed")
        if op:
            binding(op)
        return op

    def plan(self, db, op):
        pid, _ = sql.identity(db, op)
        row = sql.read_plan(db, pid, limit(db))
        snap = decode_plan(row, op, pid, db)
        check(self.snap is None or self.snap == snap, "changed plan")
        return row, snap

    def current(self, phase):
        with sql.session(self.project) as (db, _, info):
            op = self.lookup(db, info.project_id)
            check(op and op.phase == phase, phase)
            row, snap = self.plan(db, op)
        return op, row, snap

    def reserve(self, db, op):
        ds, stamp, _ = self.checked
        confirm_source(db, ds, stamp)
        pid, _ = sql.identity(db, op)
        sql.save_plan(db, encode_plan(self.snap, op, pid, db))

    def writer(self, stage):
        op, _, snap = self.current("Writing")
        return write_package(stage, snap, op)

    def validate(self, stage, manifest):
        op, _, snap = self.current("Writing")
        check(read_package(stage, manifest, op) == snap, "staged package")

    def before_publish(self, op):
        current, _, snap = self.current("Prepared")
        check(current == op, "prepared operation")
        target = self.project.storage.resolve(op.prepared.root, str(PurePosixPath(op.prepared.address).parent))
        try:
            target.lstat()
        except FileNotFoundError:
            package = final(self.project, op, staging=True)
        else:
            package = final(self.project, op)
        check(package == snap, "prepared package")
        verified(self.project, snap)

    def before_register(self, op):
        current, row, snap = self.current("Published")
        check(current == op and final(self.project, op) == snap, "published package")
        self.checked = verified(self.project, snap)
        self.published = op, row

    def register(self, db, record, manifest):
        prior, row = self.published
        ds, stamp, audit = self.checked
        op = self.lookup(db, self.request.project_id)
        check(op and op.phase == "Registered" and op.status == "available"
              and op.object_id == record.object_id == prior.object_id
              and op.reservation_id == record.reservation_id == prior.reservation_id
              and op.created_at == prior.created_at and op.prepared == prior.prepared
              and op.manifest == manifest == prior.manifest, "registration binding")
        pid, pk = sql.identity(db, op)
        check(sql.read_plan(db, pid, limit(db)) == row, "changed plan before commit")
        confirm_source(db, ds, stamp)
        header = values(ds._binding[2], self.snap, audit)
        sql.insert(db, pk, header, members(ds, self.snap.preview))
        sql.verify_index(db, op, header, members(ds, self.snap.preview), pending=True)
        sql.delete_plan(db, pid, row[-1])

    def handler(self):
        return PublicationHandler("split-v1", self.validate, self.register,
                                  self.reserve, self.before_register, self.before_publish)

    def finish(self, result):
        with sql.session(self.project) as (db, _, info):
            op = self.lookup(db, info.project_id)
            check(op and op.phase == "Registered" and op.status == "available"
                  and op.object_id == result.object_id and op.prepared.sha256 == result.manifest_sha256,
                  "registered SPL")
        snap = final(self.project, op)
        check(self.snap is None or self.snap == snap, "registered package changed")
        ds, stamp, audit = verified(self.project, snap)
        with sql.session(self.project) as (db, _, info):
            check(self.lookup(db, info.project_id) == op, "changed registered operation")
            confirm_source(db, ds, stamp)
            sql.verify_index(db, op, values(ds._binding[2], snap, audit), members(ds, snap.preview))
        return _result(op, snap, audit, result.reused)


def publish(project, preview, *, audit, request_key):
    if type(preview) is not SplitPreview or type(audit) is not SplitAudit:
        raise TypeError("Expected SplitPreview and SplitAudit")
    if not audit.can_publish or preview.status != "candidate_found":
        raise ValueError("A passed audit of this candidate is required")
    snap = make_snapshot(preview, audit.to_dict())
    req = PublicationRequest(preview.project_id, request_key, T.SPLIT, snap.publication_hash)
    publisher = _Publisher(project, req, snap)
    with sql.publication_session(project) as (db, _, info):
        check_size(snap, db)
        op = publisher.lookup(db, info.project_id)
        if op and op.phase != "Registered":
            publisher.plan(db, op)
    publisher.checked = verified(project, snap)
    result = project.publications.publish(req, writer=publisher.writer, validator=publisher.handler())
    return publisher.finish(result)


def recover(project, *, request_key):
    with sql.recovery_session(project) as (db, _, info):
        op = source.lookup(db, info.project_id, request_key)
        if op is None:
            raise ObjectNotFoundError("split", f"No publication for key {request_key!r}")
        if op.request.object_type is not T.SPLIT or op.handler != HANDLER:
            raise PublicationConflict("Expected split-v1 operation")
        binding(op)
        publisher = _Publisher(project, op.request, None)
        publisher.expected = (sql.identity(db, op)[0], op.reservation_id, op.object_id, op.created_at)
        if op.phase != "Registered":
            _, publisher.snap = publisher.plan(db, op)
    if publisher.snap is not None:
        publisher.checked = verified(project, publisher.snap)
    result = project.publications.recover(request_key, writer=publisher.writer, validator=publisher.handler())
    return publisher.finish(result)
