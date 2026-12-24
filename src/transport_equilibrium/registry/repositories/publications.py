"""SQL for one-object publications. Filesystem I/O belongs to the coordinator."""

import sqlite3
from dataclasses import dataclass
from pathlib import PurePosixPath
from uuid import UUID

from ...core.identifiers import ObjectId, ObjectType
from ...storage import Manifest, Prepared, PublicationConflict
from ...storage.filesystem import address
from ...storage.manifest import NAME, parse
from .. import schema
from ..exceptions import RegistryIntegrityError
from ..records import ObjectRegistration
from . import identifiers, objects

_FOLDERS = {
    "G": ("data", "graphs"), "NET": ("data", "networks"),
    "DS": ("data", "datasets"), "SPL": ("data", "splits"),
    "MDL": ("artifacts", "models"), "EVL": ("artifacts", "evaluations"),
    "EXP": ("artifacts", "experiments"), "SCH": ("artifacts", "schemes"),
}


@dataclass(frozen=True, slots=True)
class PublicationRequest:
    project_id: UUID
    request_key: str
    object_type: ObjectType
    content_hash: str
    schema_version: int = 1
    hash_protocol_version: int = 1
    content_version: int = 1
    network_id: str | None = None
    block_number: int | None = None
    run_id: str | None = None
    job_id: str | None = None

    def __post_init__(self):
        if not isinstance(self.project_id, UUID) or self.project_id.version != 4:
            raise ValueError("Expected project UUIDv4")
        identifiers._check_key(self.request_key)
        objects._kind(self.object_type)
        objects._positive(self.schema_version, "schema_version")
        objects._hash(self.content_hash, self.hash_protocol_version, self.content_version)
        if self.object_type is ObjectType.SAMPLE_BLOCK:
            ObjectId.parse(self.network_id, expected_type=ObjectType.NETWORK)
            objects._positive(self.block_number, "block_number")
        elif self.block_number is not None or self.network_id is not None:
            raise ValueError("Block fields require BLK")
        if self.run_id is not None:
            ObjectId.parse(self.run_id, expected_type=ObjectType.RUN)
        if self.job_id is not None:
            ObjectId.parse(self.job_id, expected_type=ObjectType.SOLVER_JOB)

    def destination(self, oid):
        if self.object_type is ObjectType.SAMPLE_BLOCK:
            return "data", f"networks/{self.network_id}/samples/block_{self.block_number:04d}.{NAME}"
        root, folder = _FOLDERS[self.object_type.prefix]
        return root, f"{folder}/{oid}/{NAME}"


@dataclass(frozen=True, slots=True)
class Operation:
    request: PublicationRequest
    object_id: ObjectId
    reservation_id: int
    phase: str
    handler: str | None
    created_at: str
    prepared: Prepared | None
    manifest: Manifest | None
    error: str | None
    status: str | None

    @property
    def registration(self):
        r = self.request
        return ObjectRegistration(self.object_id, r.schema_version, r.content_hash, r.hash_protocol_version,
                                  r.content_version, schema._timestamp(self.created_at))


def session(path, *, write=False):
    return identifiers._session(path, write=write, phase="publication", minimum_version=4)


def reference_session(path):
    """Read one registration snapshot without coordinator recovery or status changes."""
    return identifiers._session(path, phase="publication_reference", minimum_version=8)


def _files(manifest):
    return [(e.path, e.spec.role, e.size, e.sha256) for e in manifest.files]


def _decode(db, row, uid):
    key, rid = row["request_key"], row["reservation_id"]
    oid = ObjectId(objects._TYPES[row["object_type"]], row["object_number"])
    root, relative = row["root"], address(row["address"])
    marker = PurePosixPath(relative)
    block = oid.object_type is ObjectType.SAMPLE_BLOCK
    request = PublicationRequest(
        UUID(row["project_id"]), key, oid.object_type, row["content_hash"], row["schema_version"],
        row["hash_protocol_version"], row["content_version"], marker.parts[1] if block else None,
        int(marker.name.split(".")[0].removeprefix("block_")) if block else None, row["run_id"], row["job_id"],
    )
    if request.project_id != uid or (root, relative) != request.destination(oid):
        raise ValueError("Project UUID or destination mismatch")
    if schema._timestamp(row["updated_at"]) < schema._timestamp(row["created_at"]):
        raise ValueError("Inconsistent timestamps")
    if row["handler"] is not None:
        identifiers._check_key(row["handler"])
    phase = row["phase"]
    if phase not in ("Reserved", "Writing", "Prepared", "Published", "Registered"):
        raise ValueError("Invalid phase")
    registered = phase == "Registered"
    reservation = identifiers._by_id(db, rid)
    if (reservation.request_key != key or reservation.object_id != oid
            or reservation.status != ("committed" if registered else "reserved")):
        raise ValueError("Reservation mismatch")
    prepared = manifest = status = None
    if phase in ("Prepared", "Published", "Registered"):
        stage = PurePosixPath(address(row["staging"]))
        if stage.parent != (marker.parent if block else marker.parent.parent) or not stage.name.startswith(".prepare-"):
            raise ValueError("Invalid staging address")
        prepared = Prepared(root, relative, str(oid), row["manifest_sha256"], str(stage))
        manifest = parse(row["manifest_json"].encode(), prepared.sha256)
        if (manifest.project_id, manifest.object_id, manifest.root, manifest.address, manifest.schema_version) != (
                str(uid), str(oid), root, relative, request.schema_version):
            raise ValueError("Manifest binding mismatch")
    elif any(row[k] is not None for k in ("staging", "manifest_json", "manifest_sha256")):
        raise ValueError("Unexpected prepared data")
    files = db.execute(
        "SELECT path, role, size, sha256 FROM files WHERE publication_id=? ORDER BY path",
        (row["publication_id"],),
    ).fetchall()
    if registered:
        record = objects._lookup(db, oid)
        pk = db.execute("SELECT object_pk FROM objects WHERE reservation_id=?", (rid,)).fetchone()
        if (pk != (row["object_pk"],) or record.reservation_id != rid or files != _files(manifest)
                or (record.content_hash, record.schema_version, record.hash_protocol_version,
                    record.content_version, record.created_at) != (
                    request.content_hash, request.schema_version, request.hash_protocol_version,
                    request.content_version, schema._timestamp(row["created_at"]))):
            raise ValueError("Registered object or file index mismatch")
        status = record.status
    elif files or row["object_pk"] is not None:
        raise ValueError("Partial registration")
    return Operation(request, oid, rid, phase, row["handler"], row["created_at"], prepared,
                     manifest, row["error"], status)


def load(db, uid, *, key=None, oid=None):
    if oid is not None:
        where, values = "object_type=? AND object_number=?", (oid.object_type.prefix, oid.number)
    else:
        identifiers._check_key(key)
        where, values = "request_key=?", (key,)
    cursor = db.cursor()
    cursor.row_factory = sqlite3.Row
    row = cursor.execute("SELECT * FROM publications WHERE " + where, values).fetchone()
    if row is None:
        return None
    try:
        return _decode(db, row, uid)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise RegistryIntegrityError("publications", f"{row['publication_id']}: {exc}") from exc


def begin(path, request, handler, *, reserve=None):
    key, kind = request.request_key, request.object_type
    with session(path, write=True) as (db, counters, info):
        if request.project_id != info.project_id:
            raise PublicationConflict("Foreign project")
        old = load(db, info.project_id, key=key)
        if old is not None:
            if old.request != request or old.handler != handler:
                raise PublicationConflict("Changed request or required handler")
            return old
        if identifiers._by_key(db, key) is not None:
            raise PublicationConflict("Key already belongs to a standalone reservation")
        res = identifiers._allocate(db, kind, counters[kind], 1, key)
        root, target = request.destination(res.object_id)
        if db.execute("SELECT 1 FROM publications WHERE root=? AND address=? COLLATE NOCASE",
                      (root, target)).fetchone():
            raise PublicationConflict(target)
        stamp = objects._now()
        db.execute("""
            INSERT INTO publications
            (request_key, project_id, reservation_id, object_type, object_number, root, address,
             run_id, job_id, schema_version, content_hash, hash_protocol_version, content_version,
             handler, phase, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Reserved', ?, ?)
        """, (key, str(info.project_id), res.reservation_id, kind.prefix, res.first_number,
              root, target, request.run_id, request.job_id, request.schema_version, request.content_hash,
              request.hash_protocol_version, request.content_version, handler, stamp, stamp))
        op = load(db, info.project_id, key=key)
        if reserve is not None:
            reserve(db, op)
        return op


def change(path, op, phase, *, prepared=None, manifest=None, register=None, error=None, unavailable=None):
    key = op.request.request_key
    with session(path, write=True) as (db, _, info):
        if load(db, info.project_id, key=key) != op:
            raise PublicationConflict("Publication changed")
        stamp = objects._now()
        if error is not None:
            if unavailable and op.status == "available":
                db.execute("""
                    UPDATE objects SET status=?, status_reason=?, status_updated_at=?
                    WHERE reservation_id=? AND status='available'
                """, (unavailable, error, stamp, op.reservation_id))
            db.execute("UPDATE publications SET error=?, updated_at=? WHERE request_key=?", (error, stamp, key))
        elif phase == "Registered":
            if op.phase != "Published" or (op.handler is not None and op.handler.startswith("register:")) != (
                    register is not None):
                raise PublicationConflict("Missing registration handler or incorrect phase")
            record, = objects._register_many(db, op.reservation_id, (op.registration,))
            pk, = db.execute("SELECT object_pk FROM objects WHERE reservation_id=?", (op.reservation_id,)).fetchone()
            pid, = db.execute("SELECT publication_id FROM publications WHERE request_key=?", (key,)).fetchone()
            db.execute("""
                UPDATE publications SET phase='Registered', object_pk=?, updated_at=?, error=NULL
                WHERE publication_id=?
            """, (pk, stamp, pid))
            db.executemany("""
                INSERT INTO files(publication_id, object_pk, path, role, size, sha256)
                VALUES (?, ?, ?, ?, ?, ?)
            """, [(pid, pk, *row) for row in _files(op.manifest)])
            if register is not None:
                register(db, record, op.manifest)
        elif phase == "Prepared" and op.phase == "Writing":
            db.execute("""
                UPDATE publications SET phase='Prepared', staging=?, manifest_sha256=?,
                    manifest_json=?, updated_at=?, error=NULL WHERE request_key=?
            """, (prepared.staging, prepared.sha256, manifest.bytes().decode(), stamp, key))
        elif (op.phase, phase) in (("Reserved", "Writing"), ("Writing", "Writing"), ("Prepared", "Published")):
            db.execute("UPDATE publications SET phase=?, updated_at=?, error=NULL WHERE request_key=?",
                       (phase, stamp, key))
        else:
            raise PublicationConflict(f"Invalid phase transition: {op.phase} -> {phase}")
        return load(db, info.project_id, key=key)
