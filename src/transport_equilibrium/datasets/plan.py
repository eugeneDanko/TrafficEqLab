"""Recovery row codec only. No publication or database writes."""

import sqlite3
import struct
from dataclasses import dataclass

from ..core.identifiers import ObjectId, ObjectType
from .hashes import plan_digest
from .snapshot import binding, check, checked_documents, documents, header_count, integer, restore

MAX_BYTES = 64 * 1024**2
# SQLite record header, version, count and the ASCII digest are not payload.
ROW_ALLOWANCE = 128


@dataclass(frozen=True, slots=True)
class DatasetPlan:
    publication_id: int
    plan_version: int
    sample_count: int
    specification_json: str
    statistics_json: str
    sample_ids: bytes
    sample_hashes: bytes
    plan_hash: str


def check_size(spec, stats, count, db=None):
    integer(count, "sample_count", 1)
    size = len(spec) + len(stats) + 40 * count
    limit = MAX_BYTES
    if db is not None:
        limit = min(limit, max(0, db.getlimit(sqlite3.SQLITE_LIMIT_LENGTH) - ROW_ALLOWANCE))
    if size > limit:
        raise ValueError(f"Dataset plan needs {size} bytes, limit {limit}")
    return size


def encode_plan(snapshot, operation, *, publication_id, db=None):
    integer(publication_id, "publication_id", 1)
    p = snapshot.preview
    count = len(p.sample_ids)
    if 40 * count > MAX_BYTES:
        # Report the full UTF-8 size without constructing the large members payload.
        check_size(*documents(snapshot, operation), count, db)
    spec, stats = checked_documents(snapshot, operation)
    check_size(spec, stats, count, db)
    ids, hashes = bytearray(8*count), bytearray(32*count)
    for i, (oid, h) in enumerate(zip(p.sample_ids, p.sample_hashes, strict=True)):
        struct.pack_into("<q", ids, 8*i, oid.number)
        hashes[32*i:32*i+32] = bytes.fromhex(h)
    digest = plan_digest(operation, publication_id, count, spec, stats, ids, hashes)
    return DatasetPlan(publication_id, 1, count, spec.decode(), stats.decode(), bytes(ids), bytes(hashes), digest)


def decode_plan(plan, operation, *, publication_id, db=None):
    binding(operation)
    check(type(plan) is DatasetPlan, "plan")
    integer(publication_id, "publication_id", 1)
    check(integer(plan.publication_id, "publication_id", 1) == publication_id
          and integer(plan.plan_version, "plan_version") == 1, "plan binding")
    count = integer(plan.sample_count, "sample_count", 1)
    ids, hashes = plan.sample_ids, plan.sample_hashes
    check(type(ids) is bytes and len(ids) == count*8 and type(hashes) is bytes
          and len(hashes) == count*32, "BLOB lengths")
    check(type(plan.specification_json) is str and type(plan.statistics_json) is str, "plan JSON")
    spec, stats = plan.specification_json.encode(), plan.statistics_json.encode()
    check_size(spec, stats, count, db)
    check(plan.plan_hash == plan_digest(operation, publication_id, count, spec, stats, ids, hashes),
          "plan_hash")
    check(header_count(spec, operation) == count, "plan count")
    return restore(spec, stats, tuple(ObjectId(ObjectType.SAMPLE, n) for n, in struct.iter_unpack("<q", ids)),
                   tuple(h.hex() for h, in struct.iter_unpack("32s", hashes)), operation)
