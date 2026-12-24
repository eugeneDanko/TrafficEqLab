"""Dataset v1 callbacks for the standard publication coordinator."""

from contextlib import contextmanager
from dataclasses import astuple
from pathlib import PurePosixPath

from ..core.identifiers import ObjectType
from ..publication_service import PublicationHandler, PublicationRequest
from ..registry.exceptions import ObjectNotFoundError
from ..registry.repositories import datasets as sql
from ..storage import CorruptPackage, PublicationConflict, Stage
from ..storage.manifest import NAME
from . import validation
from .files import read_package, write_package
from .plan import DatasetPlan, decode_plan, encode_plan
from .records import DatasetPublicationResult
from .snapshot import HANDLER, binding, make_snapshot


def _values(snapshot):
    p, s = snapshot.preview, snapshot.preview.statistics
    return (p.spec.name, p.spec.description, snapshot.specification_hash, snapshot.membership_hash,
            snapshot.dataset_hash, p.selection_version, p.selected_count, s.unique_graphs,
            s.unique_topologies, s.unique_networks, s.unique_demands, s.unique_problems, s.unique_samples)


def _require(ok, reason):
    if not ok:
        raise CorruptPackage(reason)


def _final(project, op, *, staging=False, indexed=False):
    # Read-only adapter for read_package. No staging directory is created here.
    m = op.manifest
    folder = op.prepared.staging if staging else str(PurePosixPath(m.address).parent)
    path = project.storage.resolve(m.root, folder)
    if {item.name for item in path.iterdir()} != {NAME, *(entry.path for entry in m.files)}:
        raise PublicationConflict(f"{op.object_id}: unexpected or incomplete package at {folder}")
    view = Stage(project.context.paths, m.root, m.address, m.object_id, m.schema_version, folder, m.project_id)
    return read_package(view, m, op, indexed=indexed)


class _Publisher:
    def __init__(self, project, request, snapshot):
        self.project = project
        self.request = request
        self.snapshot = snapshot
        self.key = request.request_key
        self.initial = None
        self.checked = None
        self.expected = None

    def _lookup(self, db, uid):
        op = sql.lookup(db, uid, self.key)
        if uid != self.request.project_id or (op and (op.request != self.request or op.handler != HANDLER)):
            raise PublicationConflict(f"{self.key}: changed project, request or handler")
        if self.expected is not None:
            _require(op and (sql.identity(db, op)[0], op.reservation_id, op.object_id, op.created_at)
                     == self.expected, "Dataset operation identity changed")
        return op

    def _plan(self, db, op):
        pid, _ = sql.identity(db, op)
        plan = DatasetPlan(*sql.read_plan(db, pid))
        snapshot = decode_plan(plan, op, publication_id=pid, db=db)
        if self.snapshot is not None:
            _require(snapshot == self.snapshot, f"{op.object_id}: different saved snapshot")
        return plan, snapshot

    def _current(self, phase):
        with sql.session(self.project) as (db, _, info):
            op = self._lookup(db, info.project_id)
            _require(op and op.phase == phase, f"{self.key}: expected {phase}")
            plan, snapshot = self._plan(db, op)
        return op, plan, snapshot

    def reserve(self, db, op):
        _require(self.initial is not None, "Missing pre-reservation verification")
        pid, _ = sql.identity(db, op)
        plan = encode_plan(self.snapshot, op, publication_id=pid, db=db)
        sql.save_plan(db, astuple(plan))

    def writer(self, stage):
        op, _, snapshot = self._current("Writing")
        return write_package(stage, snapshot, op)

    def validate(self, stage, manifest):
        op, _, snapshot = self._current("Writing")
        _require(read_package(stage, manifest, op) == snapshot, "Prepared package differs from plan")

    def before_publish(self, op):
        actual, _, snapshot = self._current("Prepared")
        _require(actual == op, "Prepared operation changed")
        target = self.project.storage.resolve(op.prepared.root, str(PurePosixPath(op.prepared.address).parent))
        try:
            target.lstat()
        except FileNotFoundError:
            package = _final(self.project, op, staging=True)
        else:
            package = _final(self.project, op)
        _require(package == snapshot, "Prepared package differs from saved plan")

    def before_register(self, op):
        actual, plan, snapshot = self._current("Published")
        _require(actual == op and _final(self.project, op) == snapshot, "Published package differs from plan")
        evidence = validation.sources(self.project, snapshot.preview, self.initial)
        self.checked = op, plan, evidence

    def register(self, db, record, manifest):
        # The coordinator has staged Registered, objects and files in this same transaction.
        prior, plan, evidence = self.checked
        op = self._lookup(db, self.request.project_id)
        _require(op and op.phase == "Registered" and op.status == "available"
                 and op.object_id == record.object_id == prior.object_id
                 and op.reservation_id == record.reservation_id == prior.reservation_id
                 and op.created_at == prior.created_at and op.prepared == prior.prepared
                 and op.manifest == manifest == prior.manifest, "Registration binding changed")
        pid, pk = sql.identity(db, op)
        _require(sql.read_plan(db, pid) == astuple(plan), "Plan changed during registration")
        p = self.snapshot.preview
        _require(validation.metadata(db, p) == evidence, "Source metadata changed before registration")
        values = _values(self.snapshot)
        sql.insert(db, pk, values, p.sample_ids)
        sql.verify_index(db, op, values, p.sample_ids, pending=True)
        sql.delete_plan(db, pid, plan.plan_hash)

    def handler(self):
        return PublicationHandler("dataset-v1", self.validate, self.register,
                                  self.reserve, self.before_register, self.before_publish)

    def run(self):
        with sql.session(self.project) as (db, _, info):
            old = self._lookup(db, info.project_id)
            if old and old.phase != "Registered":
                self._plan(db, old)
        if old is None:
            self.initial = validation.sources(self.project, self.snapshot.preview)
        result = self.project.publications.publish(self.request, writer=self.writer, validator=self.handler())
        return self.finish(result)

    def finish(self, result):
        # A concurrent owner may have committed between preflight and lock acquisition.
        with sql.session(self.project) as (db, _, info):
            op = self._lookup(db, info.project_id)
            _require(op and op.phase == "Registered" and op.status == "available"
                     and op.object_id == result.object_id and op.prepared.sha256 == result.manifest_sha256,
                     "Unavailable or changed registered DS")
        snapshot = _final(self.project, op) if result.reused else self.snapshot
        if self.snapshot is not None:
            _require(snapshot == self.snapshot, "Registered package differs from request")
        p = snapshot.preview
        with sql.session(self.project) as (db, _, info):
            _require(self._lookup(db, info.project_id) == op, "Registered operation changed")
            sql.verify_index(db, op, _values(snapshot), p.sample_ids)
        return DatasetPublicationResult(
            op.object_id, p.project_id, p.spec.name, p.selected_count, snapshot.specification_hash,
            snapshot.membership_hash, snapshot.dataset_hash, snapshot.publication_hash,
            op.prepared.sha256, op.created_at, result.reused,
        )


@contextmanager
def _diagnostics(project, request_key):
    try:
        yield
    except Exception as exc:
        phase = "preflight"
        try:
            op = project.publications.status(request_key)
            phase = f"{op.phase} {op.object_id}"
        except Exception:
            pass
        exc.add_note(f"Dataset {request_key}, {phase}: {exc}")
        raise


def publish(project, preview, request_key):
    with _diagnostics(project, request_key):
        with sql.publication_session(project) as (_, _, info):
            uid = info.project_id
        snapshot = make_snapshot(preview, project_id=uid)
        request = PublicationRequest(uid, request_key, ObjectType.DATASET, snapshot.publication_hash)
        return _Publisher(project, request, snapshot).run()


def recover(project, request_key):
    with _diagnostics(project, request_key):
        with sql.recovery_session(project) as (db, _, info):
            op = sql.lookup(db, info.project_id, request_key)
            if op is None:
                raise ObjectNotFoundError("dataset", f"No publication for key {request_key!r}")
            if op.request.object_type is not ObjectType.DATASET or op.handler != HANDLER:
                raise PublicationConflict(f"{request_key}: expected dataset-v1 operation")
            binding(op)
            publisher = _Publisher(project, op.request, None)
            publisher.expected = (sql.identity(db, op)[0], op.reservation_id, op.object_id, op.created_at)
            if op.phase != "Registered":
                _, publisher.snapshot = publisher._plan(db, op)
        result = project.publications.recover(request_key, writer=publisher.writer, validator=publisher.handler())
        return publisher.finish(result)
