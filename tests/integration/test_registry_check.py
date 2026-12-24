"""Проверка реестра, конкуренции и восстановления на одноразовых проектах."""

import multiprocessing
from contextlib import contextmanager
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium import Project
from transport_equilibrium.core.hashing import file_sha256
from transport_equilibrium.core.identifiers import ObjectType
from transport_equilibrium.registry import ObjectRegistration, RegistryIssueCode as Code, checks, migrations
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import RegistryBusyError, RegistryOpenError
from transport_equilibrium.registry.repositories.identifiers import _commit_reservation
from transport_equilibrium.registry.transactions import write_transaction

G = ObjectType.GRAPH
MAX = 2**63 - 1


def make_project(root):
    relative = Path("configs/project/default.json")
    target = root / relative
    target.parent.mkdir(parents=True)
    target.write_bytes((Path(__file__).resolve().parents[2] / relative).read_bytes())
    return Project.open(root)


@pytest.fixture
def project():
    with TemporaryDirectory() as temp:
        yield make_project(Path(temp).resolve() / "Проект #1")


@pytest.fixture
def reg(project):
    project.registry.initialize(project_name="demo")
    return project.registry


@pytest.fixture
def filled(reg):
    batch = reg.ids.reserve_range(G, count=3, request_key="first")
    items = [ObjectRegistration(batch.object_id_at(i), 1, "b"*64, 1, 1, datetime(2026, 1, 1, tzinfo=UTC))
             for i in range(3)]
    reg.objects.register_many(batch.reservation_id, items)
    reg.objects.set_status("G-0001", expected_status="available", status="archived", reason="old")
    middle = reg.ids.reserve_range(G, count=2, request_key="cancel")
    reg.ids.cancel_reservation(middle.reservation_id)
    reg.ids.reserve(G, request_key="next")
    assert reg.check().ok
    return reg


def assert_issue(reg, code):
    before = file_sha256(reg.path)
    result = reg.check()
    assert file_sha256(reg.path) == before
    assert not result.ok and result.path == reg.path
    assert any(issue.code is code and issue.address and issue.detail for issue in result.issues), result
    return result


def test_absent_and_immutable(project):
    reg = project.registry
    report = reg.check()
    assert not report.ok and report.issues[0].code is Code.ABSENT
    assert not reg.path.parent.exists() and isinstance(report.issues, tuple)
    with pytest.raises(FrozenInstanceError):
        report.path = None
    with pytest.raises(FrozenInstanceError):
        report.issues[0].address = ""


def test_conflicts_and_damage(project):
    reg = project.registry
    reg.path.parent.mkdir()
    reg.path.touch()
    assert_issue(reg, Code.EMPTY)
    with connection(reg.path, mode="rw") as db:
        db.execute("CREATE TABLE unrelated(n)")
    assert_issue(reg, Code.FOREIGN)
    reg.path.write_bytes(b"not a database" * 100)
    assert_issue(reg, Code.INTEGRITY)


def test_old_version(project, monkeypatch):
    scripts = migrations.load_scripts()
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "load_scripts", lambda: scripts[:2])
        project.registry.initialize(project_name="old")
    assert assert_issue(project.registry, Code.UPGRADE_REQUIRED).schema_version == 2


@pytest.mark.parametrize("sql,code", [
    ("DROP INDEX objects_by_hash", Code.SCHEMA),
    ("DELETE FROM schema_migrations WHERE version=2", Code.HISTORY),
    ("UPDATE schema_migrations SET checksum=lower(hex(zeroblob(32)))", Code.HISTORY),
    ("INSERT INTO schema_migrations SELECT (SELECT max(version)+1 FROM schema_migrations),"
     "'future',checksum,applied_at FROM schema_migrations WHERE version=3",
     Code.NEWER),
    ("UPDATE project_info SET project_id='00000000-0000-0000-0000-000000000000'", Code.PASSPORT),
    ("DELETE FROM id_counters WHERE object_type='NET'", Code.COUNTER),
    ("INSERT INTO id_counters VALUES ('BAD',0)", Code.COUNTER),
    ("UPDATE id_counters SET last_number=5 WHERE object_type='G'", Code.COUNTER),
    ("UPDATE id_counters SET last_number=-1 WHERE object_type='NET'", Code.COUNTER),
    ("UPDATE id_reservations SET first_number=5 WHERE request_key='cancel'", Code.GAP),
    ("UPDATE id_reservations SET last_number=6 WHERE request_key='cancel'", Code.OVERLAP),
    ("UPDATE id_reservations SET reserved_at='2025-02-29T00:00:00Z'", Code.RESERVATION),
    ("UPDATE id_reservations SET updated_at='2000-01-01T00:00:00Z'", Code.RESERVATION),
    ("UPDATE id_reservations SET request_key=' bad ' WHERE request_key='next'", Code.RESERVATION),
    ("UPDATE id_reservations SET status='cancelled' WHERE request_key='first'", Code.OBJECT),
    ("DELETE FROM objects WHERE object_number=2", Code.COVERAGE),
    ("UPDATE objects SET object_number=7 WHERE object_number=2", Code.COVERAGE),
    ("UPDATE objects SET object_type='NET' WHERE object_number=1", Code.OBJECT),
    ("UPDATE objects SET reservation_id=999", Code.FOREIGN_KEY),
    ("UPDATE objects SET reservation_id=2", Code.OBJECT),
    ("UPDATE objects SET hash_protocol_version=99", Code.OBJECT),
    ("UPDATE objects SET created_at='2026-04-31T12:00:00Z'", Code.OBJECT),
    ("UPDATE objects SET status_updated_at='2000-01-01T00:00:00Z'", Code.OBJECT),
    ("UPDATE objects SET status_reason='' WHERE status='archived'", Code.OBJECT),
])
def test_corrupt_rows(filled, sql, code):
    with connection(filled.path, mode="rw") as db:
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute("PRAGMA ignore_check_constraints=ON")
        db.execute(sql)
    assert_issue(filled, code)


def test_sorted_ranges_and_maximum(reg):
    reg.ids.reserve(G, request_key="one")
    reg.ids.reserve(G, request_key="two")
    with connection(reg.path, mode="rw") as db:
        db.execute("UPDATE id_reservations SET reservation_id=3 WHERE reservation_id=1")
    assert reg.check().ok
    other = reg.ids.reserve_range(ObjectType.SAMPLE, count=MAX, request_key="sample")
    last = reg.ids.reserve_range(G, count=MAX-2, request_key="rest")
    assert reg.check().ok
    reg.ids.cancel_reservation(last.reservation_id)
    with connection(reg.path, mode="rw") as db, write_transaction(db):
        _commit_reservation(db, other.reservation_id)
    assert reg.check().ok
    with connection(reg.path, mode="rw") as db:
        db.execute("UPDATE id_reservations SET status='committed' WHERE request_key='rest'")
    assert_issue(reg, Code.COVERAGE)


def test_access_errors(project, monkeypatch):
    reg = project.registry
    reg.path.mkdir(parents=True)
    with pytest.raises(RegistryOpenError):
        reg.check()
    reg.path.rmdir()
    reg.initialize(project_name="demo")
    monkeypatch.setattr(checks, "connection", lambda path, mode: connection(path, mode=mode, timeout_seconds=0))
    with connection(reg.path, mode="rw") as db:
        db.execute("BEGIN EXCLUSIVE")
        with pytest.raises(RegistryBusyError):
            reg.check()
    assert reg.check().ok


def test_single_read_snapshot(filled, monkeypatch):
    trace = []

    @contextmanager
    def observe(path, *, mode):
        assert mode == "ro" and path == filled.path
        with connection(path, mode=mode) as db:
            db.set_trace_callback(trace.append)
            yield db
            assert db.in_transaction

    monkeypatch.setattr(checks, "connection", observe)
    before = file_sha256(filled.path)
    assert filled.check().ok
    assert trace[0] == "BEGIN" and trace.count("BEGIN") == 1
    assert {"PRAGMA integrity_check", "PRAGMA foreign_key_check"} <= set(trace)
    assert file_sha256(filled.path) == before


def _worker(root, index, barrier, results):
    ids = Project.open(root).registry.ids
    barrier.wait()
    numbers = [ids.reserve(G, request_key=f"{index}/{i}").first_number for i in range(100)]
    barrier.wait()
    shared = ids.reserve(G, request_key="shared")
    results.put((numbers, shared.reservation_id, shared.first_number))


def test_processes(project, reg):
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(4, timeout=60)
    results = ctx.Queue()
    workers = []
    try:
        for index in range(4):
            args = (project.context.paths.project_root, index, barrier, results)
            worker = ctx.Process(target=_worker, args=args)
            worker.start()
            workers.append(worker)
        batches = [results.get(timeout=90) for _ in workers]
        for worker in workers:
            worker.join(timeout=10)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
        results.close()
    assert sorted(n for numbers, _, _ in batches for n in numbers) == list(range(1, 401))
    common = reg.ids.get_reservation_by_key("shared")
    assert {(rid, n) for _, rid, n in batches} == {(common.reservation_id, 401)}
    assert reg.ids.counters()[G] == 401
    with connection(reg.path, mode="ro") as db:
        rows = db.execute("SELECT request_key, first_number, last_number, status FROM id_reservations").fetchall()
    assert len(rows) == 401 and len({row[1] for row in rows}) == 401
    assert {row[0] for row in rows} == {"shared"} | {f"{i}/{j}" for i in range(4) for j in range(100)}
    assert all(first == last and status == "reserved" for _, first, last, status in rows)
    assert reg.check().ok


def _backup(source, target):
    assert not target.exists()
    with connection(source, mode="ro") as src, connection(target, mode="rwc") as dst:
        src.backup(dst)


def _dump(path):
    tables = ("sqlite_schema", "project_info", "schema_migrations", "id_counters", "id_reservations", "objects", "publications", "files",
              "graphs", "bpr_profiles", "networks", "generation_runs", "demands", "demand_pairs",
              "solver_jobs", "solver_attempts", "block_plans", "sample_blocks", "samples")
    with connection(path, mode="ro") as db:
        return {name: db.execute(f"SELECT * FROM {name} ORDER BY 1, 2").fetchall() for name in tables}


def test_backup_restore(project, filled):
    temp = project.context.paths.project_root.parent
    backup = temp / "backup.sqlite"
    restored = make_project(temp / "restored").registry
    before = file_sha256(filled.path)
    _backup(filled.path, backup)
    restored.path.parent.mkdir()
    _backup(backup, restored.path)
    assert restored.info() == filled.info()
    assert _dump(filled.path) == _dump(backup) == _dump(restored.path)
    assert restored.ids.counters() == filled.ids.counters()
    assert restored.ids.get_reservation_by_key("cancel").status == "cancelled"
    assert restored.objects.get_record("G-0001").status == "archived"
    assert restored.check().ok and filled.check().ok
    restored.ids.reserve(G, request_key="new")
    assert restored.ids.counters()[G] == 7 and filled.ids.counters()[G] == 6
    assert restored.check().ok and file_sha256(filled.path) == before
    assert _dump(filled.path) == _dump(backup)
