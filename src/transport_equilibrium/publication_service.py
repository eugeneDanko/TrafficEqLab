"""Durable coordination of one local object, without holding SQLite during file work."""

import hashlib
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from uuid import UUID

from .core.exceptions import ProjectError, ProjectPathError
from .core.identifiers import ObjectId
from .core.paths import ProjectPaths
from .registry.exceptions import ObjectNotFoundError, ObjectUnavailableError
from .registry.repositories import identifiers, objects, publications as repo
from .registry.repositories.publications import Operation, PublicationRequest
from .storage import CorruptPackage, PublicationConflict, Storage
from .storage.integrity import check_entry
from .storage.manifest import parse


class PublicationBusy(ProjectError):
    pass


class RecoveryRequired(ProjectError):
    pass


@dataclass(frozen=True, slots=True)
class PublicationHandler:
    """Versioned domain contract. Registration must use only the supplied transaction."""

    name: str
    validate: Callable
    register: Callable | None = None
    reserve: Callable | None = None
    before_register: Callable | None = None
    before_publish: Callable | None = None

    @property
    def identity(self):
        identifiers._check_key(self.name)
        if not callable(self.validate) or (self.register is not None and not callable(self.register)):
            raise TypeError("Invalid publication handler")
        if any(f is not None and not callable(f) for f in (self.reserve, self.before_register, self.before_publish)):
            raise TypeError("Invalid publication hook")
        roles = (":reserve" if self.reserve else "") + (":check" if self.before_register else "")
        return ("register:" if self.register is not None else "validate:") + self.name + roles


@dataclass(frozen=True, slots=True)
class PublicationResult:
    project_id: UUID
    object_id: ObjectId
    root: str
    address: str
    manifest_sha256: str
    content_hash: str
    status: str
    reused: bool


@contextmanager
def _owner(path, uid, key):
    # Never unlink the lock file: another process may already have it open.
    import msvcrt

    identifiers._check_key(key)
    token = hashlib.sha256(uid.bytes + key.encode()).hexdigest()
    lock = path.with_name(".publication-" + token + ".lock")
    if lock.is_symlink() or lock.is_junction():
        raise ProjectPathError(str(lock))
    with lock.open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise PublicationBusy(key) from exc
        try:
            yield
        finally:
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def _identity(handler):
    if handler is None:
        return None
    if not isinstance(handler, PublicationHandler):
        raise TypeError("Use a named PublicationHandler")
    return handler.identity


@dataclass(frozen=True, slots=True)
class PublicationService:
    paths: ProjectPaths

    @property
    def _db(self):
        return self.paths.registry_path

    def _lookup(self, *, key=None, oid=None):
        with repo.session(self._db) as (db, _, info):
            result = repo.load(db, info.project_id, key=key, oid=oid)
        if result is None:
            raise ObjectNotFoundError("publication", str(oid or key))
        return result

    def status(self, request_key: str) -> Operation:
        return self._lookup(key=request_key)

    def publish(self, request: PublicationRequest, *, writer=None, validator=None) -> PublicationResult:
        if not isinstance(request, PublicationRequest):
            raise TypeError("Expected PublicationRequest")
        handler = _identity(validator)
        with repo.session(self._db) as (_, _, info):
            if info.project_id != request.project_id:
                raise PublicationConflict("Foreign project")
        with _owner(self._db, request.project_id, request.request_key):
            op = repo.begin(self._db, request, handler, reserve=validator.reserve if validator else None)
            return self._continue(op, writer, validator)

    def recover(self, request_key: str, *, writer=None, validator=None) -> PublicationResult:
        uid = self.status(request_key).request.project_id
        with _owner(self._db, uid, request_key):
            op = self.status(request_key)
            if op.request.project_id != uid:
                raise PublicationConflict("Project changed")
            if op.phase != "Registered" and _identity(validator) != op.handler:
                raise RecoveryRequired(f"Expected handler {op.handler!r}")
            return self._continue(op, writer, validator)

    def _continue(self, op, writer, handler):
        if op.phase == "Registered":
            return self._read(op, "full", True)
        store = Storage(self.paths)
        request = op.request
        try:
            if op.phase in ("Reserved", "Writing"):
                if not callable(writer):
                    raise RecoveryRequired("Preparation requires a writer")
                op = repo.change(self._db, op, "Writing")
                root, target = request.destination(op.object_id)
                stage = store.prepare(root, str(PurePosixPath(target).parent), op.object_id,
                                      schema_version=request.schema_version, block_number=request.block_number)
                stage = replace(stage, project_id=str(request.project_id))
                specs = writer(stage)
                prepared = stage.build_manifest(specs)
                marker = stage.file(PurePosixPath(target).name)
                manifest = parse(marker.read_bytes(), prepared.sha256)
                if handler is not None:
                    verdict = handler.validate(stage, manifest)
                    if verdict is not None and verdict is not True:
                        raise ValueError(f"Domain validation failed: {handler.name}")
                op = repo.change(self._db, op, "Prepared", prepared=prepared, manifest=manifest)
            if op.phase == "Prepared":
                if handler is not None and handler.before_publish is not None:
                    handler.before_publish(op)
                store.publish(op.prepared, resume=True)
                op = repo.change(self._db, op, "Published")
            if op.phase != "Published":
                raise RecoveryRequired(op.phase)
            self._verify(op, "full")
            if handler is not None and handler.before_register is not None:
                handler.before_register(op)
            op = repo.change(self._db, op, "Registered", register=handler.register if handler else None)
        except Exception as exc:
            try:
                repo.change(self._db, op, op.phase, error=f"{type(exc).__name__}: {exc}")
            except Exception as note:
                exc.add_note(f"Could not record failure: {note}")
            raise
        return self._result(op, False)

    def _verify(self, op, mode):
        store = Storage(self.paths)
        item = op.prepared
        manifest = store.read_manifest(item.root, item.address, expected_sha256=item.sha256)
        if manifest != op.manifest:
            raise CorruptPackage("Different manifest")
        base = PurePosixPath(item.address).parent
        for entry in manifest.files:
            path = store.resolve(item.root, str(base / entry.path))
            path.stat()  # Keep permission failures distinct from missing files.
            check_entry(path, entry, full=mode == "full")

    def get(self, object_id, *, verify="quick") -> PublicationResult:
        if verify not in ("quick", "full"):
            raise ValueError(verify)
        op = self._lookup(oid=objects._id(object_id))
        if op.phase != "Registered":
            raise ObjectUnavailableError("publication", op.phase)
        return self._read(op, verify, True)

    def _read(self, op, mode, reused):
        if op.status != "available":
            raise ObjectUnavailableError("publication", str(op.status))
        try:
            self._verify(op, mode)
        except (FileNotFoundError, CorruptPackage, ProjectPathError, ValueError, IsADirectoryError) as exc:
            state = "missing" if isinstance(exc, FileNotFoundError) else "invalid"
            repo.change(self._db, op, op.phase, error=f"{type(exc).__name__}: {exc}", unavailable=state)
            raise CorruptPackage(f"{op.object_id}: {state}: {exc}") from exc
        if self.status(op.request.request_key) != op:
            raise PublicationConflict("Object changed during verification")
        return self._result(op, reused)

    @staticmethod
    def _result(op, reused):
        return PublicationResult(op.request.project_id, op.object_id, op.prepared.root, op.prepared.address,
                                 op.prepared.sha256, op.request.content_hash, op.status, reused)
