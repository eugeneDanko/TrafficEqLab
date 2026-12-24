"""Receipt-bound test reports. Recovery cannot call the physical evaluator."""

import os

from ...core.exceptions import ProjectError
from ...core.hashing import content_hash
from ...registry.repositories import decisions as sql, publications
from ...storage.filesystem import ensure_directory
from ...storage.formats.json import decode
from ..documents import ensure
from ..evaluations import service as evl
from ..models.publication import _folder


def path(p, permit, suffix=".json"):
    name = permit["decision_id"]+"-"+permit["model"]["object_id"]
    return p.storage.resolve("data", "work/test-evaluations/"+name+suffix)


def digest(docs):
    return content_hash("evaluation-publication", docs, version=1)


def save(p, current, ref, permit, bound):
    ensure_directory(p.context.paths, "data", "work/test-evaluations")
    tmp = path(p, permit, ".part")
    if os.name != "nt":
        raise NotImplementedError("Exclusive rename requires Windows")
    ensure(not path(p, permit).exists(), "Unexpected test report")
    with tmp.open("xb") as stream:
        stream.write(bound._bytes)
        stream.flush()
        os.fsync(stream.fileno())
    key = sql.seal(p, current, ref, permit["accessed_at"], digest(decode(bound._bytes)))
    os.rename(tmp, path(p, permit))
    return key


def restore(p, permit, base, key):
    with sql.session(p) as (db, _, info):
        op = publications.load(db, info.project_id, key=key)
    if op:
        sql.check_key(key, base, op.request.content_hash)
        ensure(op.handler == "register:evaluation-v1:check" and
               op.phase in ("Reserved", "Writing", "Prepared", "Published"), "Unexpected test operation")
    if op and op.phase in ("Prepared", "Published"):
        docs = evl._store(p).package(_folder(p, op), op.manifest)
    else:
        f = path(p, permit)
        if not f.exists():
            # Crash after committing the receipt but before the exclusive rename.
            f = path(p, permit, ".part")
        ensure(f.is_file() and f.stat().st_nlink == 1, "Missing test report. Reopening samples is forbidden")
        raw = f.read_bytes()
        docs = decode(raw)
        ensure(evl.canonical_bytes(docs) == raw, "Noncanonical test report")
    sql.check_key(key, base, digest(docs))
    ensure(docs["specification"]["access"] == permit, "Foreign test receipt")
    return evl._bound(docs)


def discard(p, permit, bound):
    for suffix in (".json", ".part"):
        try:
            f = path(p, permit, suffix)
            stat = f.lstat()
            if (stat.st_nlink == 1 and stat.st_size == len(bound._bytes)
                    and f.read_bytes() == bound._bytes and os.path.samestat(stat, path(p, permit, suffix).lstat())):
                f.unlink()
        except (ProjectError, OSError):
            pass
