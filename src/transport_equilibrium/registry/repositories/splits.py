"""SPL index and plan. Writes always use the coordinator's transaction."""

from contextlib import contextmanager, ExitStack
from itertools import batched
import sqlite3

from ...storage import CorruptPackage
from ..database import connection
from ..exceptions import RegistryError
from . import identifiers, runs

HEADER = ("dataset_pk,strategy,seed,algorithm_version,source_hash,specification_hash,"
          "assignment_hash,preview_hash,audit_hash,split_hash,publication_hash,"
          "sample_count,group_count,train_count,val_count,test_count")
MEMBER = "dataset_pk,sample_number,source_position,group_number,partition,position"


def session(project):
    return identifiers._session(project.registry.path, minimum_version=8, phase="split")


def publication_session(project):
    """Publication preflight and recovery require the current schema, even for lookups."""
    return identifiers._session(project.registry.path, minimum_version=8, phase="split_publication")


@contextmanager
def recovery_session(project):
    with ExitStack() as stack:
        try:
            current = stack.enter_context(publication_session(project))
        except RegistryError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_READONLY_ROLLBACK:
                raise
            with connection(project.registry.path, mode="rw") as db:
                db.execute("SELECT count(*) FROM sqlite_schema").fetchone()
            current = stack.enter_context(publication_session(project))
        yield current


def identity(db, op):
    row = db.execute("""SELECT publication_id,object_pk,reservation_id,object_number,project_id,
                        content_hash,created_at,handler,phase FROM publications
                        WHERE request_key=? AND object_type='SPL'""", (op.request.request_key,)).fetchone()
    if not row or row[2:] != (op.reservation_id, op.object_id.number, str(op.request.project_id),
                              op.request.content_hash, op.created_at, op.handler, op.phase):
        raise CorruptPackage("SPL operation mismatch")
    return row[:2]


def save_plan(db, values):
    db.execute("""INSERT INTO split_publication_plans
        (publication_id,plan_version,sample_count,specification_json,audit_json,sample_ids,plan_hash)
        VALUES (?,?,?,?,?,?,?)""", values)


def read_plan(db, pid, limit):
    row = db.execute("""SELECT sample_count,length(CAST(specification_json AS BLOB)),
                        length(CAST(audit_json AS BLOB)),length(sample_ids)
                        FROM split_publication_plans WHERE publication_id=?""", (pid,)).fetchone()
    if not row or row[0] < 3 or 8*row[0] != row[3] or sum(row[1:]) > limit:
        raise CorruptPackage(f"Missing or invalid SPL plan {pid}")
    return db.execute("""SELECT publication_id,plan_version,sample_count,specification_json,
                         audit_json,sample_ids,plan_hash FROM split_publication_plans
                         WHERE publication_id=?""", (pid,)).fetchone()


def delete_plan(db, pid, digest):
    if db.execute("DELETE FROM split_publication_plans WHERE publication_id=? AND plan_hash=?",
                  (pid, digest)).rowcount != 1:
        raise CorruptPackage("SPL plan changed")


def insert(db, pk, values, members):
    db.execute(f"INSERT INTO splits(object_pk,{HEADER}) VALUES ({','.join('?' for _ in range(17))})",
               (pk, *values))
    for chunk in batched(((pk, *row) for row in members), 5000):
        db.executemany(f"INSERT INTO split_members(split_pk,{MEMBER}) VALUES (?,?,?,?,?,?,?)", chunk)


def verify_header(db, op, values, *, pending=False):
    pid, pk = identity(db, op)
    if db.execute(f"SELECT {HEADER} FROM splits WHERE object_pk=?", (pk,)).fetchone() != values:
        raise CorruptPackage("SPL header mismatch")
    if not pending and db.execute("SELECT 1 FROM split_publication_plans WHERE publication_id=?",
                                  (pid,)).fetchone():
        raise CorruptPackage("Unexpected SPL plan")
    return pk


def verify_index(db, op, values, members, *, pending=False):
    pk = verify_header(db, op, values, pending=pending)
    cur = db.execute(f"SELECT {MEMBER} FROM split_members WHERE split_pk=? ORDER BY source_position", (pk,))
    try:
        for member in members:
            if cur.fetchone() != member:
                raise CorruptPackage(f"SPL member mismatch at DS position {member[2]}")
        if cur.fetchone():
            raise CorruptPackage("Unexpected SPL member")
    finally:
        cur.close()


def verify_batch(db, pk, members):
    for chunk, placeholders in runs._chunks(db, members):
        numbers = tuple(row[1] for row in chunk)
        rows = db.execute(f"""SELECT {MEMBER} FROM split_members WHERE split_pk=?
                           AND sample_number IN ({placeholders}) ORDER BY sample_number""",
                          (pk, *numbers))
        if tuple(rows) != chunk:
            raise CorruptPackage("Changed SPL membership in requested portion")
