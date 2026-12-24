from contextlib import contextmanager
from datetime import UTC
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium.core.hashing import file_sha256
from transport_equilibrium.core.identifiers import ObjectId, ObjectType
from transport_equilibrium.registry import (
    apply_migrations, cancel_reservation, counters, get_reservation, get_reservation_by_key,
    initialize, inspect_registry, migrations, read_project_info, reserve, reserve_range, schema,
)
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import (
    RegistryBusyError, RegistryCompatibilityError, RegistryConflictError, RegistryIntegrityError,
    RegistryNotInitializedError, RegistryTransactionError, ReservationConflictError,
    ReservationExhaustedError, ReservationNotFoundError,
)
from transport_equilibrium.registry.repositories import identifiers
from transport_equilibrium.registry.transactions import write_transaction

G = ObjectType.GRAPH
SMP = ObjectType.SAMPLE
MAX = 2**63 - 1


@pytest.fixture
def path():
    with TemporaryDirectory() as temp:
        yield Path(temp) / "тест # %.sqlite"


@pytest.fixture
def db_path(path):
    initialize(path, project_name="test")
    return path


def test_real_upgrade(path, monkeypatch):
    # Этот сценарий проверяет именно исторический переход v1 → v2.
    scripts = migrations.load_scripts()[:2]
    monkeypatch.setattr(migrations, "load_scripts", lambda: scripts)
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "load_scripts", lambda: scripts[:1])
        old = initialize(path, project_name="v1")
    assert old.schema_version == 1
    with connection(path, mode="ro") as db:
        history = db.execute("SELECT * FROM schema_migrations").fetchall()
        passport = db.execute("SELECT * FROM project_info").fetchall()
    before = file_sha256(path)
    assert inspect_registry(path).state == "upgrade_required"
    with pytest.raises(RegistryCompatibilityError):
        reserve(path, G, request_key="x")
    with pytest.raises(RegistryCompatibilityError):
        counters(path)
    assert file_sha256(path) == before
    report = apply_migrations(path)
    assert [s.version for s in report.applied] == [2]
    assert apply_migrations(path).applied == ()
    assert read_project_info(path).project_id == old.project_id
    with connection(path, mode="ro") as db:
        assert db.execute("SELECT * FROM project_info").fetchall() == passport
        assert db.execute("SELECT * FROM schema_migrations WHERE version=1").fetchall() == history
        assert db.execute("SELECT count(*) FROM schema_migrations").fetchone() == (2,)
        assert db.execute("SELECT count(*) FROM id_reservations").fetchone() == (0,)
    assert counters(path) == dict.fromkeys(ObjectType, 0)
    assert reserve(path, G, request_key="x").first_number == 1


def test_all_types_and_snapshot(db_path):
    snapshot = counters(db_path)
    assert tuple(snapshot) == tuple(ObjectType) and len(snapshot) == 16
    with pytest.raises(TypeError):
        snapshot[G] = 9
    for i, kind in enumerate(ObjectType, 1):
        key = f"проба/{kind.prefix}"
        record = reserve_range(db_path, kind, count=i, request_key=key)
        assert record.first_number == 1 and record.last_number == i
        assert record.object_id_at(i - 1) == ObjectId(kind, i)
        assert record.reserved_at == record.updated_at and record.reserved_at.tzinfo is UTC
        assert get_reservation(db_path, record.reservation_id) == record
        assert get_reservation_by_key(db_path, key) == record
    assert counters(db_path) == {kind: i for i, kind in enumerate(ObjectType, 1)}
    assert not any(snapshot.values())


def test_repeat_and_conflict(db_path):
    r = reserve(db_path, G, request_key="key")
    assert r.object_id == ObjectId(G, 1)
    assert reserve_range(db_path, G, count=1, request_key="key") == r
    for kind, count in ((SMP, 1), (G, 2)):
        with pytest.raises(ReservationConflictError):
            reserve_range(db_path, kind, count=count, request_key="key")
    assert reserve(db_path, G, request_key="Key").first_number == 2
    assert counters(db_path)[SMP] == 0
    for operation, argument in ((get_reservation, 999), (get_reservation_by_key, "absent"),
                                (cancel_reservation, 999)):
        with pytest.raises(ReservationNotFoundError):
            operation(db_path, argument)


def test_cancel_range(db_path):
    r = reserve_range(db_path, SMP, count=1000, request_key="batch/a")
    cancelled = cancel_reservation(db_path, r.reservation_id)
    assert cancelled.status == "cancelled" and cancelled.reserved_at == r.reserved_at
    assert cancel_reservation(db_path, r.reservation_id) == cancelled
    assert reserve_range(db_path, SMP, count=1000, request_key="batch/a") == cancelled
    with connection(db_path, mode="rw") as db, write_transaction(db):
        with pytest.raises(ReservationConflictError):
            identifiers._commit_reservation(db, r.reservation_id)
    nxt = reserve_range(db_path, SMP, count=2, request_key="batch/b")
    assert (nxt.first_number, nxt.last_number) == (1001, 1002)


@pytest.mark.parametrize("status", ["reserved", "cancelled", "committed"])
def test_exhaustion(db_path, status):
    r = reserve_range(db_path, SMP, count=MAX, request_key="all")
    assert r.count == MAX and r.object_id_at(MAX - 1).number == MAX
    if status == "cancelled":
        r = cancel_reservation(db_path, r.reservation_id)
    elif status == "committed":
        with connection(db_path, mode="rw") as db, write_transaction(db):
            db.execute("CREATE TEMP TABLE registered(id INTEGER)")
            db.execute("INSERT INTO registered VALUES (?)", (r.reservation_id,))
            r = identifiers._commit_reservation(db, r.reservation_id)
    before = file_sha256(db_path)
    assert reserve_range(db_path, SMP, count=MAX, request_key="all") == r
    assert r.status == status
    with pytest.raises(ReservationExhaustedError):
        reserve(db_path, SMP, request_key="more")
    assert file_sha256(db_path) == before
    assert counters(db_path)[SMP] == MAX
    with connection(db_path, mode="ro") as db:
        assert db.execute("SELECT count(*) FROM id_reservations").fetchone() == (1,)


def test_outer_transaction(db_path):
    r = reserve(db_path, G, request_key="item")
    with connection(db_path, mode="rw") as db:
        db.execute("CREATE TEMP TABLE registered(id INTEGER)")
        with pytest.raises(RegistryTransactionError):
            identifiers._commit_reservation(db, r.reservation_id)
        with pytest.raises(RuntimeError):
            with write_transaction(db):
                db.execute("INSERT INTO registered VALUES (?)", (r.reservation_id,))
                identifiers._commit_reservation(db, r.reservation_id)
                assert db.in_transaction
                raise RuntimeError("abort")
        assert db.execute("SELECT * FROM registered").fetchall() == []
        assert get_reservation_by_key(db_path, "item") == r
        with write_transaction(db):
            db.execute("INSERT INTO registered VALUES (?)", (r.reservation_id,))
            done = identifiers._commit_reservation(db, r.reservation_id)
            assert identifiers._commit_reservation(db, r.reservation_id) == done
    assert done.status == "committed"
    assert reserve(db_path, G, request_key="item") == done
    with pytest.raises(ReservationConflictError):
        cancel_reservation(db_path, r.reservation_id)


def test_failure_between_update_and_insert(db_path, monkeypatch):
    def fail(db, *args):
        assert db.execute("SELECT last_number FROM id_counters WHERE object_type='G'").fetchone() == (5,)
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(identifiers, "_insert", fail)
        with pytest.raises(RuntimeError, match="interrupted"):
            reserve_range(db_path, G, count=5, request_key="test")
    assert counters(db_path)[G] == 0
    with pytest.raises(ReservationNotFoundError):
        get_reservation_by_key(db_path, "test")
    r = reserve_range(db_path, G, count=5, request_key="test")
    assert (r.first_number, r.last_number) == (1, 5)
    assert counters(db_path)[G] == 5


@pytest.mark.parametrize("sql", [
    "UPDATE id_counters SET last_number=0 WHERE object_type='G'",
    "UPDATE id_counters SET last_number=42 WHERE object_type='G'",
    "DELETE FROM id_counters WHERE object_type='BPR'",
    "UPDATE id_counters SET object_type='XX' WHERE object_type='BPR'",
    "DROP INDEX id_reservations_by_start",
    "UPDATE schema_migrations SET checksum=lower(hex(zeroblob(32))) WHERE version=2",
])
def test_integrity(db_path, sql):
    reserve(db_path, G, request_key="first")
    with connection(db_path, mode="rw") as db:
        db.execute(sql)
    before = file_sha256(db_path)
    with pytest.raises(RegistryIntegrityError):
        reserve(db_path, G, request_key="second")
    assert file_sha256(db_path) == before


def test_bad_files(path):
    with pytest.raises(RegistryNotInitializedError):
        reserve(path, G, request_key="x")
    assert not path.exists()
    with connection(path, mode="rwc") as db:
        db.execute("CREATE TABLE sample(id)")
    with pytest.raises(RegistryConflictError):
        counters(path)
    path.write_bytes(b"damaged" * 100)
    with pytest.raises(RegistryIntegrityError):
        reserve(path, G, request_key="x")


def test_busy(db_path, monkeypatch):
    monkeypatch.setattr(identifiers, "connection", lambda p, mode: connection(p, mode=mode, timeout_seconds=0))
    with connection(db_path, mode="rw") as db, write_transaction(db):
        with pytest.raises(RegistryBusyError) as error:
            reserve(db_path, G, request_key="busy")
        assert error.value.phase == "BEGIN"
    assert counters(db_path)[G] == 0
    assert reserve(db_path, G, request_key="busy").first_number == 1


def test_fast_path(db_path, monkeypatch):
    queries = []
    original = identifiers.connection

    @contextmanager
    def traced(*args, **kwargs):
        with original(*args, **kwargs) as db:
            db.set_trace_callback(queries.append)
            yield db

    monkeypatch.setattr(identifiers, "connection", traced)
    reserve(db_path, SMP, request_key="first")
    misses = schema._reference.cache_info().misses
    reserve(db_path, SMP, request_key="second")
    assert schema._reference.cache_info().misses == misses
    assert not any("integrity_check" in statement.lower() for statement in queries)
    assert sum("FROM sqlite_schema" in statement for statement in queries) == 4
