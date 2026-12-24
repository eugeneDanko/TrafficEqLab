"""Границы одной короткой транзакции записи."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

from .database import RegistryConnection
from .exceptions import RegistryRollbackError, RegistryTransactionError, is_busy, sqlite_failure


def _guard(db: RegistryConnection):
    def authorize(action, arg1, arg2, database, source):
        # После автоматического отката следующая запись иначе пройдёт в autocommit.
        if not db.in_transaction or action in (sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_SAVEPOINT):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    return authorize


def _rollback(db: RegistryConnection, original: BaseException) -> None:
    try:
        if db.in_transaction:
            db.execute("ROLLBACK")
    except sqlite3.Error as rollback:
        db.close()
        causes = BaseExceptionGroup("Ошибка операции и отката", [original, rollback])
        raise RegistryRollbackError(
            "ROLLBACK", f"{rollback}. Соединение закрыто",
            code=getattr(rollback, "sqlite_errorcode", None),
        ) from causes


@contextmanager
def write_transaction(connection: RegistryConnection) -> Iterator[RegistryConnection]:
    """Управлять транзакцией, оставляя исправное соединение владельцу."""
    db = connection
    if db.mode == "ro":
        raise RegistryTransactionError("BEGIN", "соединение открыто только для чтения")
    try:
        if db.in_transaction:
            raise RegistryTransactionError("BEGIN", "вложенная транзакция запрещена")
        db.execute("BEGIN IMMEDIATE")
    except sqlite3.Error as exc:
        raise sqlite_failure("BEGIN", exc, RegistryTransactionError) from exc

    phase = "body"
    try:
        db.set_authorizer(_guard(db))
        try:
            yield db
        finally:
            db.set_authorizer(None)
        if not db.in_transaction:
            raise RegistryTransactionError("body", "SQLite досрочно завершил транзакцию")
        phase = "COMMIT"
        db.execute("COMMIT")
    except BaseException as exc:
        _rollback(db, exc)
        if isinstance(exc, sqlite3.Error) and (phase == "COMMIT" or is_busy(exc)):
            raise sqlite_failure(phase, exc, RegistryTransactionError) from exc
        raise
