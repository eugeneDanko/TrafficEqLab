"""Сценарии SQLite только в одноразовых файловых базах."""

import sqlite3
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium.registry import database
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import (
    RegistryBusyError,
    RegistryConfigurationError,
    RegistryOpenError,
    RegistryTransactionError,
)
from transport_equilibrium.registry.transactions import write_transaction


@pytest.fixture
def file():
    with TemporaryDirectory() as temp:
        yield Path(temp) / "база с пробелами # %23.sqlite"


@pytest.fixture
def populated(file):
    with connection(file, mode="rwc") as db:
        with write_transaction(db):
            db.execute("CREATE TABLE sample (id INTEGER PRIMARY KEY)")
            db.execute("INSERT INTO sample VALUES (1)")
    return file


def rows(db):
    return db.execute("SELECT id FROM sample ORDER BY id").fetchall()


def check_released(db, file):
    with pytest.raises(sqlite3.ProgrammingError):
        db.execute("SELECT 1")
    file.rename(file.with_suffix(".closed"))


def test_import_and_project_open_without_connection(file):
    root = Path(__file__).resolve().parents[2]
    code = """
import sys
from pathlib import Path

def guard(event, args):
    if event == "sqlite3.connect":
        raise AssertionError("unexpected connection")

sys.addaudithook(guard)
root = Path(sys.argv[1])
before = set(root.iterdir()), set(Path.cwd().iterdir())
from transport_equilibrium.registry import database, transactions
from transport_equilibrium import Project
Project.open(root)
assert before == (set(root.iterdir()), set(Path.cwd().iterdir()))
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code, str(root)], cwd=file.parent, check=True)


def test_modes_and_uri(file):
    for mode in ("ro", "rw"):
        with pytest.raises(RegistryOpenError) as error:
            with connection(file, mode=mode):
                pytest.fail()
        assert isinstance(error.value.__cause__, sqlite3.Error)
        assert not file.exists()
    with pytest.raises(RegistryOpenError):
        with connection(file.parent / "missing" / "test.db", mode="rwc"):
            pytest.fail()
    assert not list(file.parent.iterdir())
    with connection(str(file), mode="rwc") as db:
        db.execute("CREATE TABLE sample (id INTEGER)")
        db.execute("INSERT INTO sample VALUES (1)")
    for mode in ("rwc", "rw", "ro"):
        with connection(file, mode=mode) as db:
            assert rows(db) == [(1,)]
            if mode == "ro":
                with pytest.raises(sqlite3.OperationalError) as error:
                    db.execute("INSERT INTO sample VALUES (2)")
                assert error.value.sqlite_errorcode & 255 == sqlite3.SQLITE_READONLY
                with pytest.raises(RegistryTransactionError, match="BEGIN"):
                    with write_transaction(db):
                        pytest.fail()
                assert not db.in_transaction
    assert list(file.parent.iterdir()) == [file]
    check_released(db, file)


def test_settings_and_foreign_key(populated):
    with connection(populated, mode="rw") as first, connection(
        populated, mode="rw", timeout_seconds=0.012
    ) as second:
        assert first is not second
        for db, timeout in ((first, 30000), (second, 12)):
            assert db.autocommit is True
            assert db.execute("PRAGMA busy_timeout").fetchone() == (timeout,)
            assert db.execute("PRAGMA foreign_keys").fetchone() == (1,)
            assert db.execute("PRAGMA synchronous").fetchone() == (2,)
            assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)
        first.execute("CREATE TABLE child (parent INTEGER REFERENCES sample(id))")
        with pytest.raises(sqlite3.IntegrityError):
            second.execute("INSERT INTO child VALUES (55)")
    with connection(populated, mode="ro") as reader:
        assert reader.execute("PRAGMA foreign_keys").fetchone() == (1,)
        assert reader.execute("PRAGMA busy_timeout").fetchone() == (30000,)


def test_commit_and_nested_scope(populated):
    with connection(populated, mode="rw") as db:
        with write_transaction(db) as active:
            assert active is db
            db.execute("INSERT INTO sample VALUES (2)")
            with pytest.raises(RegistryTransactionError, match="BEGIN"):
                with write_transaction(db):
                    pytest.fail()
            assert db.in_transaction
            db.execute("INSERT INTO sample VALUES (3)")
        assert not db.in_transaction
    with connection(populated, mode="ro") as reader:
        assert rows(reader) == [(1,), (2,), (3,)]


def test_rollbacks(populated):
    with connection(populated, mode="rw") as db:
        with pytest.raises(sqlite3.IntegrityError):
            with write_transaction(db):
                db.execute("INSERT INTO sample VALUES (2)")
                db.execute("INSERT INTO sample VALUES (1)")
        assert not db.in_transaction
        problem = RuntimeError("client")
        with pytest.raises(RuntimeError) as caught:
            with write_transaction(db):
                db.execute("INSERT INTO sample VALUES (3)")
                raise problem
        assert caught.value is problem
        assert not db.in_transaction
        db.execute("BEGIN")
        db.execute("ROLLBACK")
    with connection(populated, mode="ro") as reader:
        assert rows(reader) == [(1,)]


@pytest.mark.parametrize("sql", ["COMMIT", "END", "ROLLBACK", "SAVEPOINT nested"])
def test_authorizer_after_success_and_error(populated, sql):
    with connection(populated, mode="rw") as db:
        with write_transaction(db):
            db.execute("INSERT INTO sample VALUES (2)")
        db.execute("BEGIN")
        db.execute("COMMIT")
        with pytest.raises(sqlite3.DatabaseError) as caught:
            with write_transaction(db):
                db.execute("INSERT INTO sample VALUES (3)")
                db.execute(sql)
        assert caught.value.sqlite_errorcode == sqlite3.SQLITE_AUTH
        assert not db.in_transaction
        assert rows(db) == [(1,), (2,)]
        db.execute("BEGIN")
        db.execute("ROLLBACK")


def test_begin_busy(populated):
    with connection(populated, mode="rw") as first, connection(
        populated, mode="rw", timeout_seconds=0
    ) as second:
        with write_transaction(first):
            with pytest.raises(RegistryBusyError) as caught:
                with write_transaction(second):
                    pytest.fail()
            assert caught.value.phase == "BEGIN"
            assert caught.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
            assert first.in_transaction and not second.in_transaction
        with write_transaction(second):
            second.execute("INSERT INTO sample VALUES (2)")


def test_commit_busy(populated):
    with connection(populated, mode="ro") as reader, connection(
        populated, mode="rw", timeout_seconds=0
    ) as writer:
        reader.execute("BEGIN")
        assert rows(reader) == [(1,)]
        with pytest.raises(RegistryBusyError) as caught:
            with write_transaction(writer):
                writer.execute("INSERT INTO sample VALUES (2)")
        assert caught.value.phase == "COMMIT"
        assert caught.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
        assert isinstance(caught.value.__cause__, sqlite3.OperationalError)
        assert not writer.in_transaction and reader.in_transaction
        reader.execute("ROLLBACK")
        assert rows(writer) == [(1,)]
        with write_transaction(writer):
            writer.execute("INSERT INTO sample VALUES (3)")
        assert rows(reader) == [(1,), (3,)]


def test_deferred_foreign_key(populated):
    with connection(populated, mode="rw") as db:
        db.execute("CREATE TABLE child (p REFERENCES sample(id) DEFERRABLE INITIALLY DEFERRED)")
        with pytest.raises(RegistryTransactionError, match="COMMIT") as caught:
            with write_transaction(db):
                db.execute("INSERT INTO sample VALUES (2)")
                db.execute("INSERT INTO child VALUES (55)")
        assert isinstance(caught.value.__cause__, sqlite3.IntegrityError)
        assert not db.in_transaction
        assert rows(db) == [(1,)]
        assert db.execute("SELECT * FROM child").fetchall() == []
        db.execute("BEGIN")
        db.execute("ROLLBACK")


def test_close_with_unfinished_transaction(populated):
    with pytest.raises(ValueError):
        with connection(populated, mode="rw") as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT INTO sample VALUES (2)")
            raise ValueError("client")
    with connection(populated, mode="ro") as reader:
        assert rows(reader) == [(1,)]
    check_released(db, populated)


def test_configuration_failure_closes(file, monkeypatch):
    opened = []

    def fail(db, timeout):
        opened.append(db)
        raise sqlite3.OperationalError("configuration")

    monkeypatch.setattr(database, "_configure", fail)
    with pytest.raises(RegistryConfigurationError) as caught:
        with connection(file, mode="rwc"):
            pytest.fail()
    assert isinstance(caught.value.__cause__, sqlite3.OperationalError)
    check_released(opened[0], file)


def test_unrecognized_file_preserved(file):
    content = b"not a database" * 100
    file.write_bytes(content)
    with pytest.raises(RegistryConfigurationError):
        with connection(file, mode="rwc"):
            pytest.fail()
    assert file.read_bytes() == content


@pytest.mark.parametrize("use_cursor", [False, True])
def test_automatic_rollback_blocks_following_sql(file, use_cursor):
    with connection(file, mode="rwc") as db:
        db.execute("CREATE TABLE sample (id INTEGER PRIMARY KEY)")
        executor = db.cursor() if use_cursor else db
        with pytest.raises(RegistryTransactionError):
            with write_transaction(db):
                executor.execute("INSERT INTO sample VALUES (1)")
                with pytest.raises(sqlite3.IntegrityError):
                    executor.execute("INSERT OR ROLLBACK INTO sample VALUES (1)")
                assert not db.in_transaction
                with pytest.raises(sqlite3.DatabaseError) as denied:
                    executor.execute("INSERT INTO sample VALUES (2)")
                assert denied.value.sqlite_errorcode == sqlite3.SQLITE_AUTH
        assert rows(db) == []
        with write_transaction(db):
            executor.execute("INSERT INTO sample VALUES (3)")
        assert rows(db) == [(3,)]
    with connection(file, mode="ro") as reader:
        assert rows(reader) == [(3,)]
