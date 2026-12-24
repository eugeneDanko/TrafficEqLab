import sqlite3

from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium.core.hashing import file_sha256
from transport_equilibrium.core.identifiers import ObjectType
from transport_equilibrium.registry import (
    ObjectRegistration, apply_migrations, cancel_reservation, counters, exists, get,
    get_reservation, initialize, migrations, read_project_info, register, register_many, reserve, reserve_range,
)
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import (
    ObjectConflictError, ObjectReservationError, RegistryBusyError, RegistryCompatibilityError,
    RegistryIntegrityError, RegistryNotInitializedError, RegistryTransactionError,
)
from transport_equilibrium.registry.repositories import identifiers, objects
from transport_equilibrium.registry.transactions import write_transaction

G = ObjectType.GRAPH
DATE = datetime(2026, 1, 1, tzinfo=UTC)
HASH = "a" * 64


def item(oid):
    return ObjectRegistration(oid, 1, HASH, 1, 1, DATE)


@pytest.fixture
def path():
    with TemporaryDirectory() as temp:
        path = Path(temp) / "catalog.sqlite"
        initialize(path, project_name="test")
        yield path


@pytest.mark.parametrize("old_version", [1, 2])
def test_real_upgrade(old_version, monkeypatch):
    with TemporaryDirectory() as temp:
        path = Path(temp) / "old.sqlite"
        with pytest.raises(RegistryNotInitializedError):
            exists(path, "G-0001")
        assert not path.exists()
        scripts = migrations.load_scripts()[:3]
        monkeypatch.setattr(migrations, "load_scripts", lambda: scripts)
        with monkeypatch.context() as patch:
            patch.setattr(migrations, "load_scripts", lambda: scripts[:old_version])
            before = initialize(path, project_name="old")
            if old_version == 2:
                first = reserve(path, G, request_key="first")
                other = reserve_range(path, G, count=10, request_key="other")
                cancelled = cancel_reservation(path, other.reservation_id)
                values = counters(path)
        with connection(path, mode="ro") as db:
            history = db.execute("SELECT * FROM schema_migrations ORDER BY version").fetchall()
        checksum = file_sha256(path)
        with pytest.raises(RegistryCompatibilityError):
            exists(path, "G-0001")
        with pytest.raises(RegistryCompatibilityError):
            register(path, 1, item("G-0001"))
        assert file_sha256(path) == checksum
        assert [x.version for x in apply_migrations(path).applied] == list(range(old_version + 1, 4))
        assert apply_migrations(path).applied == ()
        assert read_project_info(path) == replace(before, schema_version=3)
        with connection(path, mode="ro") as db:
            assert db.execute("SELECT * FROM schema_migrations ORDER BY version").fetchall()[:old_version] == history
            assert len(db.execute("PRAGMA table_info(objects)").fetchall()) == 13
            assert len([r for r in db.execute("PRAGMA table_list") if r[5] == 1]) == 5
        if old_version == 2:
            assert counters(path) == values
            assert get_reservation(path, first.reservation_id) == first
            assert get_reservation(path, cancelled.reservation_id) == cancelled
            assert register(path, first.reservation_id, item("G-0001")).status == "available"


@pytest.mark.parametrize("prefix", ["G", "NET", "BLK", "DS", "SPL", "SCH", "MDL", "EVL", "EXP"])
def test_single(path, prefix):
    kind = next(t for t in ObjectType if t.prefix == prefix)
    r = reserve(path, kind, request_key="x")
    data = replace(item(str(r.object_id)), schema_version=2**63 - 1, content_version=2**63 - 1,
                   created_at=DATE.astimezone(timezone(timedelta(hours=3))))
    record = register(path, r.reservation_id, data)
    assert record.object_id == r.object_id and record.created_at == DATE
    assert record.status_updated_at == record.registered_at
    assert record.status == "available" and record.status_reason is None
    assert record == get(path, r.object_id) == register(path, r.reservation_id, data)
    assert get_reservation(path, r.reservation_id).status == "committed"


def test_invalid_sets(path):
    r = reserve_range(path, G, count=2, request_key="pair")
    a, b = item("G-0001"), item("G-0002")
    for items in ([], [a], [b, b], [a, item("G-0003")], [a, item("NET-0002")]):
        with pytest.raises(ObjectReservationError):
            register_many(path, r.reservation_id, items)
    with pytest.raises(ObjectReservationError):
        register(path, 999, a)
    cancel_reservation(path, r.reservation_id)
    with pytest.raises(ObjectReservationError):
        register_many(path, r.reservation_id, [a, b])
    huge = reserve_range(path, ObjectType.NETWORK, count=2**63-1, request_key="huge")
    with pytest.raises(ObjectReservationError):
        register(path, huge.reservation_id, item("NET-0001"))


def test_replay(path):
    r = reserve_range(path, G, count=2, request_key="pair")
    a, b = item("G-0001"), item("G-0002")
    rows = register_many(path, r.reservation_id, [b, a])
    assert [str(x.object_id) for x in rows] == ["G-0001", "G-0002"]
    assert rows[0].registered_at == rows[1].registered_at
    assert register_many(path, r.reservation_id, [a, b]) == rows
    for changed in (replace(a, content_hash="b"*64), replace(a, schema_version=2),
                    replace(a, created_at=DATE + timedelta(seconds=1)), replace(a, content_version=2)):
        with pytest.raises(ObjectConflictError):
            register_many(path, r.reservation_id, [changed, b])
    assert get(path, a.object_id) == rows[0]


@pytest.mark.parametrize("point", [99, 100, "outer"])
def test_atomicity(path, point, monkeypatch):
    r = reserve_range(path, G, count=100, request_key="batch")
    items = tuple(item(r.object_id_at(i)) for i in range(100))
    insert = objects._insert

    def stop(db, rid, data, stamp):
        insert(db, rid, data, stamp)
        if data.object_id.number == point:
            assert db.execute("SELECT count(*) FROM objects").fetchone() == (point,)
            raise RuntimeError("interrupt")

    with monkeypatch.context() as patch:
        patch.setattr(objects, "_insert", stop)
        with pytest.raises(RuntimeError, match="interrupt"):
            if point == "outer":
                with connection(path, mode="rw") as db, write_transaction(db):
                    objects._register_many(db, r.reservation_id, items)
                    assert identifiers._by_id(db, r.reservation_id).status == "committed"
                    assert db.in_transaction
                    raise RuntimeError("interrupt")
            else:
                register_many(path, r.reservation_id, items)
    with connection(path, mode="ro") as db:
        assert db.execute("SELECT COUNT(*) FROM objects").fetchone() == (0,)
    assert get_reservation(path, r.reservation_id) == r
    assert counters(path)[G] == 100
    assert len(register_many(path, r.reservation_id, items)) == 100
    assert get_reservation(path, r.reservation_id).status == "committed"
    assert counters(path)[G] == 100


def test_busy_and_external_scope(path, monkeypatch):
    r = reserve(path, G, request_key="x")
    with connection(path, mode="rw") as db:
        with pytest.raises(RegistryTransactionError):
            objects._register_many(db, r.reservation_id, (item(r.object_id),))
        with write_transaction(db):
            monkeypatch.setattr(identifiers, "connection", lambda p, mode: connection(p, mode=mode, timeout_seconds=0))
            with pytest.raises(RegistryBusyError) as error:
                register(path, r.reservation_id, item(r.object_id))
            assert error.value.phase == "BEGIN"
    assert not exists(path, r.object_id)
    assert get_reservation(path, r.reservation_id) == r


@pytest.mark.parametrize("sql", [
    "DELETE FROM objects",
    "UPDATE objects SET reservation_id=2",
    "UPDATE objects SET object_number=3",
    "UPDATE id_reservations SET status='reserved' WHERE reservation_id=1",
    "UPDATE id_reservations SET status='cancelled' WHERE reservation_id=1",
    "UPDATE objects SET created_at='2026-02-29T01:02:03Z'",
    "UPDATE objects SET hash_protocol_version=2",
])
def test_broken_links(path, sql):
    r = reserve(path, G, request_key="a")
    reserve(path, G, request_key="b")
    register(path, r.reservation_id, item(r.object_id))
    with connection(path, mode="rw") as db:
        db.execute(sql)
    before = file_sha256(path)
    with pytest.raises(RegistryIntegrityError):
        register(path, r.reservation_id, item(r.object_id))
    assert file_sha256(path) == before


def test_sql_constraints(path):
    r = reserve_range(path, G, count=2, request_key="pair")
    stamp = "2026-01-01T00:00:00Z"
    values = [1, "G", 1, r.reservation_id, 1, HASH, 1, 1, stamp, stamp, "available", stamp, None]
    sql = "INSERT INTO objects VALUES (" + ",".join("?" * 13) + ")"
    with connection(path, mode="rw") as db:
        cases = [(0, 0), (1, "JOB"), (2, 0), (3, 999), (4, 0), (5, "A"*64), (5, HASH+"\0"),
                 (6, -1), (7, 0), (10, "missing"), (10, "unknown"), (12, "why")]
        for pos in (8, 9, 11):
            cases.extend([(pos, "X" + stamp[1:]), (pos, stamp + "\0")])
        for pos, bad in cases:
            row = values.copy()
            row[pos] = bad
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(sql, row)
        db.execute(sql, values)
        values[0] = 2
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(sql, values)
        values[2] = 2
        db.execute(sql, values)
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("DELETE FROM id_reservations")
