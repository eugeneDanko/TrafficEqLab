"""Два независимых писателя с барьером перед BEGIN IMMEDIATE."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium.core.identifiers import ObjectType
from transport_equilibrium.registry import counters, find, get_reservation, initialize, reserve_range
from transport_equilibrium.registry.database import connection

WORKER = """
import json, sys
from contextlib import contextmanager
from datetime import datetime, UTC
from transport_equilibrium.registry import ObjectRegistration, register_many, cancel_reservation
from transport_equilibrium.registry.exceptions import ObjectConflictError, ObjectReservationError, ReservationConflictError
from transport_equilibrium.registry.repositories import identifiers

transaction = identifiers.write_transaction

@contextmanager
def synchronized(db):
    print("ready", flush=True)
    if input() != "go":
        raise RuntimeError("barrier")
    with transaction(db) as active:
        yield active

identifiers.write_transaction = synchronized
path, operation, rid = sys.argv[1], sys.argv[2], int(sys.argv[3])
try:
    if operation == "cancel":
        result = cancel_reservation(path, rid).status
    else:
        items = [ObjectRegistration(f"G-{n:04d}", 1, operation * 64, 1, 1, datetime(2026,1,1,tzinfo=UTC))
                 for n in (3, 1, 2)]
        rows = register_many(path, rid, items)
        result = [[str(r.object_id), r.content_hash, r.registered_at.isoformat()] for r in rows]
except (ObjectConflictError, ObjectReservationError, ReservationConflictError) as exc:
    result = type(exc).__name__
print(json.dumps(result))
"""


def run_workers(path, requests):
    workers = []
    try:
        for operation, rid in requests:
            workers.append(subprocess.Popen(
                [sys.executable, "-I", "-B", "-c", WORKER, str(path), operation, str(rid)],
                cwd=path.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            ))
        for proc in workers:
            assert proc.stdout.readline().strip() == "ready"
        for proc in workers:
            proc.stdin.write("go\n")
            proc.stdin.flush()
        outputs = []
        for proc in workers:
            output, _ = proc.communicate(timeout=30)
            assert proc.returncode == 0
            outputs.append(json.loads(output))
        return outputs
    finally:
        for proc in workers:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


@pytest.mark.parametrize("other", ["a", "b", "cancel"])
def test_writers(other):
    with TemporaryDirectory() as temp:
        path = Path(temp) / "race.sqlite"
        initialize(path, project_name="parallel")
        rid = reserve_range(path, ObjectType.GRAPH, count=3, request_key="one").reservation_id
        a, b = run_workers(path, [("a", rid), (other, rid)])
        status = get_reservation(path, rid).status
        rows = find(path, status=None).items
        assert counters(path)[ObjectType.GRAPH] == 3
        if status == "cancelled":
            assert other == "cancel" and a == "ObjectReservationError" and b == "cancelled"
            assert not rows
            return
        assert status == "committed" and len(rows) == 3
        result = [[str(x.object_id), x.content_hash, x.registered_at.isoformat()] for x in rows]
        if other == "a":
            assert a == b == result
        elif other == "b":
            assert (a, b) in ((result, "ObjectConflictError"), ("ObjectConflictError", result))
        else:
            assert a == result and b == "ReservationConflictError"
        assert len({x.content_hash for x in rows}) == 1
        with connection(path, mode="ro") as db:
            assert db.execute("SELECT COUNT(*) FROM objects").fetchone() == (3,)


def test_lost_response():
    with TemporaryDirectory() as temp:
        path = Path(temp) / "lost.sqlite"
        initialize(path, project_name="retry")
        rid = reserve_range(path, ObjectType.GRAPH, count=3, request_key="retry").reservation_id
        run_workers(path, [("a", rid)])
        rows = find(path).items
        assert len(rows) == 3
        repeat, = run_workers(path, [("a", rid)])
        assert repeat == [[str(x.object_id), x.content_hash, x.registered_at.isoformat()] for x in rows]
        assert find(path).items == rows
