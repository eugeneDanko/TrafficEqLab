import sqlite3
from pathlib import Path
from unittest.mock import Mock

import pytest

from transport_equilibrium.registry import database
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import (
    RegistryBusyError,
    RegistryConfigurationError,
    RegistryOpenError,
    RegistryRollbackError,
    RegistryTransactionError,
)
from transport_equilibrium.registry.transactions import write_transaction


@pytest.mark.parametrize("value", [True, -1, "1", None, float("nan"), float("inf"), 2147483.648, 10**400])
def test_bad_timeout(value):
    with pytest.raises(RegistryConfigurationError):
        database._timeout_ms(value)


@pytest.mark.parametrize("seconds,expected", [(0, 0), (0.0001, 1), (30, 30000), (2147483.647, 2147483647)])
def test_timeout(seconds, expected):
    assert database._timeout_ms(seconds) == expected


@pytest.mark.parametrize("path", [
    "relative.db", "file:///C:/test.sqlite?mode=rwc", ":memory:", "D:relative",
    r"\\server\share\file", r"\folder\file", None, "bad\0name",
])
def test_bad_path(path):
    with pytest.raises(RegistryOpenError):
        database._uri(path, "rw")


def test_mode_required_and_validated():
    with pytest.raises(TypeError):
        with connection(Path.cwd() / "unopened"):
            pytest.fail()
    with pytest.raises(RegistryOpenError):
        database._uri(Path.cwd() / "unopened", "ro&mode=rwc")


def test_incompatible_journal_is_not_changed():
    db = Mock(mode="rw")
    db.execute.return_value.fetchone.side_effect = [(0,), (1,), ("wal",)]
    with pytest.raises(RegistryConfigurationError, match="journal_mode.*wal"):
        database._configure(db, 0)
    assert not any("journal_mode =" in call.args[0] for call in db.execute.call_args_list)


@pytest.mark.parametrize("code", [
    sqlite3.SQLITE_BUSY, sqlite3.SQLITE_BUSY_SNAPSHOT, sqlite3.SQLITE_LOCKED,
    sqlite3.SQLITE_LOCKED_SHAREDCACHE,
])
def test_begin_busy_never_rolls_back(code):
    db = Mock(mode="rw", in_transaction=False)
    failure = sqlite3.OperationalError("test")
    failure.sqlite_errorcode = code
    db.execute.side_effect = failure
    with pytest.raises(RegistryBusyError) as caught:
        with write_transaction(db):
            pytest.fail()
    assert caught.value.phase == "BEGIN"
    assert caught.value.sqlite_errorcode == code
    assert caught.value.__cause__ is failure
    db.execute.assert_called_once_with("BEGIN IMMEDIATE")


@pytest.mark.parametrize("phase", ["body", "COMMIT"])
def test_failed_rollback_closes_and_preserves_errors(phase):
    db = Mock(mode="rw", in_transaction=False)
    first = ValueError("client") if phase == "body" else sqlite3.IntegrityError("commit")
    second = sqlite3.OperationalError("rollback")

    def execute(sql):
        if sql == "BEGIN IMMEDIATE":
            db.in_transaction = True
        elif sql == "COMMIT":
            raise first
        elif sql == "ROLLBACK":
            raise second

    db.execute.side_effect = execute
    with pytest.raises(RegistryRollbackError) as caught:
        with write_transaction(db):
            if phase == "body":
                raise first
    assert caught.value.__cause__.exceptions == (first, second)
    db.set_authorizer.assert_called_with(None)
    db.close.assert_called_once_with()


def test_no_rollback_after_sqlite_ended_transaction():
    db = Mock(mode="rw", in_transaction=False)

    def execute(sql):
        if sql == "BEGIN IMMEDIATE":
            db.in_transaction = True
        elif sql == "COMMIT":
            db.in_transaction = False
            raise sqlite3.OperationalError("commit")

    db.execute.side_effect = execute
    with pytest.raises(RegistryTransactionError, match="COMMIT"):
        with write_transaction(db):
            pass
    assert [c.args[0] for c in db.execute.call_args_list] == ["BEGIN IMMEDIATE", "COMMIT"]
