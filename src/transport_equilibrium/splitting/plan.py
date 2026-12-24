"""Bounded recovery payload, tied to the exact reservation and request."""

from hashlib import sha256
import sqlite3

from ..core.hashing import content_hash
from .snapshot import MAX_BYTES, binding, check, counts, document, restore


def limit(db):
    return min(MAX_BYTES, max(0, db.getlimit(sqlite3.SQLITE_LIMIT_LENGTH)-128))


def check_size(snap, db):
    size = len(snap.specification)+len(snap.audit)+sum(map(len, snap.arrays))
    check(size <= limit(db), "plan length")
    return size


def _digest(op, pid, count, spec, report, data):
    binding(op)
    return content_hash("split-plan", dict(
        publication_id=pid, reservation_id=op.reservation_id, split_id=str(op.object_id),
        project_id=str(op.request.project_id), request_key=op.request.request_key,
        handler=op.handler, publication_hash=op.request.content_hash, created_at=op.created_at,
        sample_count=count, sha256=[sha256(item).hexdigest() for item in (spec, report, data)]))


def encode_plan(snap, op, pid, db):
    check_size(snap, db)
    n = snap.preview.sample_count
    data = b"".join(snap.arrays)
    digest = _digest(op, pid, n, snap.specification, snap.audit, data)
    return pid, 1, n, snap.specification.decode(), snap.audit.decode(), data, digest


def decode_plan(row, op, pid, db):
    actual, version, n, spec, report, data, digest = row
    check(type(actual) is int and actual == pid and type(version) is int and version == 1
          and type(n) is int and n >= 3 and type(data) is bytes and len(data) == 8*n, "plan fields")
    spec, report = spec.encode(), report.encode()
    check(len(spec)+len(report)+len(data) <= limit(db), "plan length")
    check(digest == _digest(op, pid, n, spec, report, data), "plan checksum")
    sizes = counts(document(spec))
    check(sum(sizes) == n, "plan counts")
    offset, arrays = 0, []
    for size in sizes:
        arrays.append(data[offset:offset+8*size])
        offset += 8*size
    return restore(spec, report, tuple(arrays), op)
