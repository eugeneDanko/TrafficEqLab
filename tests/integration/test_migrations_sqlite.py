import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium.core.hashing import file_sha256
from transport_equilibrium.registry import (
    apply_migrations, initialize, inspect_registry, migrations, plan_migrations, read_project_info, registry,
)
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import (
    MigrationError, RegistryBusyError, RegistryCompatibilityError, RegistryIntegrityError, RegistryOpenError,
)


@pytest.fixture
def path():
    with TemporaryDirectory() as temp:
        yield Path(temp) / "sample.sqlite"


def scripts_for_test(path, monkeypatch):
    folder = path.parent / "resources"
    folder.mkdir()
    original = migrations.load_scripts
    first = folder / "0001_initial_registry.sql"
    first.write_bytes(original()[0].sql.encode())
    monkeypatch.setattr(migrations, "load_scripts", lambda: original(folder))
    return folder


def test_upgrade_resume(path, monkeypatch):
    folder = scripts_for_test(path, monkeypatch)
    info = initialize(path, project_name="test")
    before = file_sha256(path)
    (folder / "0002_sample.sql").write_bytes(
        b"CREATE TABLE sample(value TEXT); INSERT INTO sample VALUES ('a;b');\n"
    )
    third = folder / "0003_next.sql"
    sql = b"CREATE TABLE extra(id INTEGER); INSERT INTO sample VALUES ('next');"
    third.write_bytes(sql + b" INSERT INTO missing VALUES (1);\n")
    assert inspect_registry(path).state == "upgrade_required"
    for operation in (read_project_info, lambda p: initialize(p, project_name="test")):
        with pytest.raises(RegistryCompatibilityError):
            operation(path)
    plan = plan_migrations(path)
    assert (plan.current_version, plan.target_version) == (1, 3)
    assert tuple(s.version for s in plan.pending) == (2, 3)
    assert file_sha256(path) == before
    with pytest.raises(MigrationError) as error:
        apply_migrations(path)
    assert error.value.version == 3 and error.value.applied_versions == (2,)
    assert error.value.sqlite_errorcode is not None
    with connection(path, mode="ro") as db:
        assert db.execute("SELECT * FROM sample").fetchall() == [("a;b",)]
        assert db.execute("SELECT name FROM sqlite_schema WHERE name='extra'").fetchall() == []
        assert db.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall() == [(1,), (2,)]
    third.write_bytes(sql + b"\n")
    assert [s.version for s in plan_migrations(path).pending] == [3]
    report = apply_migrations(path)
    assert (report.previous_version, report.current_version) == (2, 3)
    assert [r.version for r in report.applied] == [3]
    assert read_project_info(path).project_id == info.project_id
    assert apply_migrations(path).applied == ()
    (folder / "0002_sample.sql").write_bytes(b"SELECT 1;\n")
    with pytest.raises(RegistryIntegrityError):
        apply_migrations(path)


@pytest.mark.parametrize("sql", [
    b"COMMIT;", b"BEGIN;", b"ROLLBACK;", b"SAVEPOINT x;", b"PRAGMA journal_mode=WAL;",
    b"ATTACH DATABASE ':memory:' AS other;", b"CREATE TABLE bad(",
])
def test_failed_first_step(path, monkeypatch, sql):
    other = path.parent / ".registry-foreign.tmp"
    other.write_bytes(b"keep")
    with monkeypatch.context() as patch:
        folder = scripts_for_test(path, patch)
        first = folder / "0001_initial_registry.sql"
        first.write_bytes(first.read_bytes() + sql + b"\n")
        with pytest.raises(MigrationError) as caught:
            initialize(path, project_name="test")
        assert caught.value.version == 1
        assert not path.exists()
        assert list(path.parent.glob("*.tmp")) == [other]
    assert initialize(path, project_name="test").schema_version == 14
    assert other.read_bytes() == b"keep"


def test_publication_interruption(path, monkeypatch):
    publish = registry._publish

    def stop(candidate, target):
        raise OSError("test")

    def after(candidate, target):
        publish(candidate, target)
        raise OSError("test")

    with monkeypatch.context() as patch:
        patch.setattr(registry, "_publish", stop)
        with pytest.raises(RegistryOpenError):
            initialize(path, project_name="test")
        assert not list(path.parent.iterdir())
        patch.setattr(registry, "_publish", after)
        with pytest.raises(RegistryOpenError):
            initialize(path, project_name="test")
    before = file_sha256(path)
    assert initialize(path, project_name="test") == read_project_info(path)
    assert file_sha256(path) == before


# Оба кандидата должны быть закрыты и готовы к публикации до сигнала родителя.
WORKER = """
import json, sys
from transport_equilibrium.registry import registry
from transport_equilibrium.registry.exceptions import RegistryConflictError
publish = registry._publish
def barrier(candidate, target):
    print("ready", flush=True)
    assert input() == "go"
    publish(candidate, target)
registry._publish = barrier
try:
    info = registry.initialize(sys.argv[1], project_name=sys.argv[2])
    print(json.dumps([info.project_name, str(info.project_id)]))
except RegistryConflictError:
    print("null")
"""


@pytest.mark.parametrize("names", [("one", "one"), ("one", "two")])
def test_concurrent_initialization(path, names):
    workers = []
    try:
        for name in names:
            workers.append(subprocess.Popen(
                [sys.executable, "-I", "-B", "-c", WORKER, str(path), name],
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
    finally:
        for proc in workers:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    winner = read_project_info(path)
    result = [winner.project_name, str(winner.project_id)]
    if names[0] == names[1]:
        assert outputs == [result, result]
    else:
        assert outputs.count(None) == 1
        assert outputs[names.index(winner.project_name)] == result
    assert list(path.parent.iterdir()) == [path]


def test_blocked_read_is_not_absence(path, monkeypatch):
    initialize(path, project_name="test")
    before = file_sha256(path)
    monkeypatch.setattr(registry, "connection", lambda p, mode: connection(p, mode=mode, timeout_seconds=0))
    with connection(path, mode="rw") as blocker:
        blocker.execute("BEGIN EXCLUSIVE")
        with pytest.raises(RegistryBusyError) as caught:
            inspect_registry(path)
        assert caught.value.path == path
        with pytest.raises(RegistryBusyError):
            initialize(path, project_name="test")
        blocker.execute("ROLLBACK")
    assert file_sha256(path) == before


def test_recheck_after_another_writer(path, monkeypatch):
    folder = scripts_for_test(path, monkeypatch)
    initialize(path, project_name="test")
    (folder / "0002_sample.sql").write_bytes(b"CREATE TABLE sample(id INTEGER);\n")
    scripts = migrations.load_scripts()
    previous = plan_migrations(path).current_version
    assert [s.version for s in apply_migrations(path).applied] == [2]
    # Второй писатель приходит с планом, составленным до фиксации первого.
    assert registry._apply(path, scripts, previous).applied == ()
    assert inspect_registry(path).state == "current"


def test_invalid_resource_before_creation(path, monkeypatch):
    folder = scripts_for_test(path, monkeypatch)
    (folder / "0002_extra.sql").write_bytes(b"bad\r\n")
    target = path.parent / "missing" / "sample.sqlite"
    with pytest.raises(MigrationError) as caught:
        initialize(target, project_name="test")
    assert caught.value.version == 2
    assert not target.parent.exists()


def test_preserve_first_step_on_invalid_result(path, monkeypatch):
    folder = scripts_for_test(path, monkeypatch)
    initialize(path, project_name="test")
    before = file_sha256(path)
    (folder / "0002_bad.sql").write_bytes(b"DELETE FROM project_info;\n")
    with pytest.raises(MigrationError) as caught:
        apply_migrations(path)
    assert caught.value.applied_versions == ()
    assert caught.value.version == 2
    assert file_sha256(path) == before
    assert inspect_registry(path).state == "upgrade_required"
