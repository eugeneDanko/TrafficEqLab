"""A recoverable best-state publication, shared by manual and execution paths."""

from dataclasses import dataclass
import os
from pathlib import PurePosixPath
import shutil
import sqlite3
import tempfile
from uuid import UUID

from ...core.exceptions import ProjectError
from ...core.hashing import file_sha256
from ...core.identifiers import ObjectId
from ...pipelines.inference import encode
from ...publication_service import PublicationHandler
from ...registry.database import connection
from ...registry.exceptions import RegistryError
from ...registry.repositories import models as sql, publications
from ...storage import PublicationConflict
from ...storage.filesystem import ensure_directory
from ...storage.formats.json import encode as json_bytes, write_json
from ...storage.manifest import NAME
from ..references import PublicationRef
from .loading import SPECS, bundle, checked, document, request, sources, work_request
from .provenance import from_fit, key, require, training_uuid


@dataclass(frozen=True, slots=True)
class ModelPublication:
    model_id: ObjectId
    training_id: UUID
    model_hash: str
    reference: PublicationRef
    reused: bool


def _work(project, uid):
    return project.storage.resolve("data", f"work/models/{training_uuid(uid)}")


def _save_work(project, result, doc):
    target = _work(project, result.training_id)
    if not target.exists():
        base = ensure_directory(project.context.paths, "data", "work/models")
        candidate = tempfile.mkdtemp(prefix=".fit-", dir=base)
        folder = project.storage.resolve("data", "work/models/" + os.path.basename(candidate))
        result.save(folder/"bundle")
        write_json(folder/"provenance.json", doc)
        write_json(folder/"request.json", work_request(doc))
        bundle(folder, doc)
        # Exclusive directory rename on the supported Windows filesystem.
        if os.name != "nt":
            raise NotImplementedError("Exclusive model publication requires Windows")
        try:
            os.rename(folder, _work(project, result.training_id))
        except FileExistsError:
            pass  # The winner must have published exactly this snapshot.
    bundle(_work(project, result.training_id), doc)
    return target


def _existing(project, request_key):
    with sql.publication_session(project) as (db, _, info):
        return publications.load(db, info.project_id, key=request_key)


def _discard(project, info):
    """Best-effort after checked registration. Never traverse or delete unexpected contents."""
    try:
        uid = info.training_id
        work = _work(project, uid)
        if not work.is_dir():
            return
        marker = f"models/{info.model_id}/{NAME}"
        manifest = project.storage.read_manifest("artifacts", marker, expected_sha256=info.reference.manifest_sha256)
        if ({p.name for p in work.iterdir()} != {"bundle", "request.json", "provenance.json"}
                or {f.path for f in manifest.files} != set(SPECS)):
            return
        def local(name):
            return project.storage.resolve("data", f"work/models/{uid}/{name}")

        if {p.name for p in local("bundle").iterdir()} != {"model.json", "model.sha256", "weights.f64"}:
            return
        verified = {}
        for name in (*SPECS, "request.json"):
            file = local(name)
            state = file.lstat()
            if not file.is_file() or state.st_nlink != 1:
                return
            verified[name] = state
        request_bytes = json_bytes(work_request(info.provenance))
        if (verified["request.json"].st_size != len(request_bytes)
                or local("request.json").read_bytes() != request_bytes):
            return
        for f in manifest.files:
            if verified[f.path].st_size != f.size or file_sha256(local(f.path)) != f.sha256:
                return
        for name, state in verified.items():
            current = local(name).lstat()
            if (not os.path.samestat(state, current) or current.st_size != state.st_size
                    or current.st_mtime_ns != state.st_mtime_ns or current.st_nlink != 1):
                return
        for name, state in verified.items():
            path = local(name)
            if not os.path.samestat(state, path.lstat()):
                return
            path.unlink()
        local("bundle").rmdir()
        _work(project, uid).rmdir()
    except (OSError, ProjectError, ValueError):
        # A concurrent cleanup or unavailable work area cannot invalidate the checked MDL.
        return


def _result(project, oid, doc, reused):
    _, info = checked(project, oid)
    require(info._provenance == encode(doc), "different registered provenance")
    _discard(project, info)
    return ModelPublication(oid, info.training_id, info.model_hash, info.reference, reused)


def _folder(project, op):
    target = project.storage.resolve(op.prepared.root, op.prepared.address)
    if op.phase == "Prepared" and not target.exists():
        return project.storage.resolve(op.prepared.root, str(PurePosixPath(op.prepared.staging) / NAME)).parent
    return target.parent


def _publish(project, work, doc, attach):
    req = request(doc)
    source = None
    require((doc["origin"]["kind"] == "experiment") == callable(attach), "execution registration hook")

    def writer(stage):
        bundle(work, doc)
        ensure_directory(stage.paths, stage.root, stage.staging + "/bundle")
        for name in SPECS:
            with (work/name).open("rb") as src, stage.file(name).open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024*1024)
        return SPECS

    def validate(stage, manifest):
        bundle(stage.file(NAME).parent, doc, manifest)

    def verify(op):
        nonlocal source
        require(op.request == req and op.handler == sql.HANDLER, "changed operation")
        predictor = bundle(_folder(project, op), doc, op.manifest)
        source = sources(project, doc, predictor)

    def register(db, record, manifest):
        require(source is not None, "unchecked inputs")
        sql.register(db, record, manifest, req, doc, source, attach)

    handler = PublicationHandler("model-v1", validate, register, before_register=verify, before_publish=verify)
    saved = project.publications.publish(req, writer=writer, validator=handler)
    return _result(project, saved.object_id, doc, saved.reused)


def publish(project, result, *, origin=None, attach=None, checkpoint=None):
    # The execution path will provide its own attempt identity, work directory and SQL hook.
    origin = {"kind": "manual"} if origin is None else dict(origin)
    from ...training import TrainingResult
    if type(result) is not TrainingResult:
        raise TypeError("Expected TrainingResult")
    with sql.publication_session(project) as (db, _, _):
        # Even with a new request key a fit cannot acquire another best MDL.
        known = db.execute("SELECT provenance_json FROM trainings WHERE training_id=?",
                           (str(result.training_id),)).fetchone()
    doc = from_fit(project, result, origin)
    req = request(doc)
    old = _existing(project, req.request_key)
    if known and (not old or old.phase != "Registered" or known[0].encode() != encode(doc)):
        raise PublicationConflict("Different original training or model request")
    if old:
        if old.request != req or old.handler != sql.HANDLER:
            raise PublicationConflict("Different original training or model request")
        if old.phase == "Registered":
            return _result(project, old.object_id, doc, True)
    if checkpoint is not None:
        checkpoint(doc)
    work = _save_work(project, result, doc)
    return _publish(project, work, doc, attach)


def recover(project, training_id):
    uid = training_uuid(training_id)
    try:
        op = _existing(project, key(uid))
    except RegistryError as exc:
        if exc.sqlite_errorcode != sqlite3.SQLITE_READONLY_ROLLBACK:
            raise
        # Explicit recovery only. SQLite owns the rollback journal.
        with connection(project.registry.path, mode="rw") as db:
            db.execute("SELECT count(*) FROM sqlite_schema").fetchone()
        op = _existing(project, key(uid))
    work = _work(project, uid)
    if op and op.phase == "Registered":
        _, info = checked(project, op.object_id)
        require(info.training_id == uid and info.provenance["origin"] == {"kind": "manual"}, "foreign result")
        _discard(project, info)
        return ModelPublication(info.model_id, uid, info.model_hash, info.reference, True)
    prepared = op is not None and op.phase in ("Prepared", "Published")
    folder = _folder(project, op) if prepared else work
    doc = document(folder)
    require(doc["training_id"] == str(uid) and doc["origin"] == {"kind": "manual"}
            and doc["request_key"] == key(uid), "wrong recovery request")
    if op and (op.request != request(doc) or op.handler != sql.HANDLER):
        raise PublicationConflict("Different durable request")
    predictor = bundle(folder, doc, op.manifest if prepared else None)
    sources(project, doc, predictor)
    return _publish(project, work, doc, None)
