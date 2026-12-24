"""Выделение непересекающихся диапазонов в существующем реестре."""

import sqlite3
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

from ...core.identifiers import ObjectType
from .. import migrations, schema
from ..database import RegistryConnection, connection
from ..exceptions import (
    RegistryCompatibilityError, RegistryIntegrityError, RegistryNotInitializedError,
    RegistryOpenError, RegistryTransactionError, ReservationArgumentError,
    ReservationConflictError, ReservationExhaustedError, ReservationNotFoundError,
    sqlite_failure,
)
from ..records import ReservationRecord
from ..registry import _operation, _path
from ..transactions import write_transaction

_MAX = 2**63 - 1
_TYPES = {kind.prefix: kind for kind in ObjectType}
_COLUMNS = (
    "reservation_id, object_type, first_number, last_number, "
    "request_key, status, reserved_at, updated_at"
)


def _positive(value, field):
    if type(value) is not int or not 1 <= value <= _MAX:
        raise ReservationArgumentError(field, "ожидается положительное целое в пределах int64")


def _check_key(key):
    if type(key) is not str or not key or key.strip() != key or "\0" in key:
        raise ReservationArgumentError("request_key", "нужна непустая строка без NUL и внешних пробелов")
    try:
        key.encode("utf-8")
    except UnicodeError as exc:
        raise ReservationArgumentError("request_key", "некорректная строка UTF-8") from exc


def _snapshot(db, scripts, reference):
    info = schema.validate(db, scripts, expected_structure=reference)
    rows = dict(db.execute("SELECT object_type, last_number FROM id_counters"))
    if rows.keys() != _TYPES.keys() or any(type(n) is not int or not 0 <= n <= _MAX for n in rows.values()):
        raise RegistryIntegrityError("id_counters", "нарушен состав или значения счётчиков")
    return info, {kind: rows[kind.prefix] for kind in ObjectType}


def _historical_read(supplied, version, phase, minimum_version, write):
    """Only reviewed read operations may use a trusted migration prefix."""
    if (write is not False or type(phase) is not str or type(minimum_version) is not int
            or type(version) is not int or supplied not in (8, 9, 10, 11, 12, 13, 14)):
        return False
    return (version < supplied and (
        (phase == "sample_catalog" and minimum_version == 6 and version in (6, 7, 8, 9, 10, 11, 12, 13))
        or (phase == "dataset" and minimum_version == 7 and version in (7, 8, 9, 10, 11, 12, 13))
        or (phase in ("split", "publication_reference") and minimum_version == 8 and version in (8, 9, 10, 11, 12, 13))
        or (phase == "scheme" and minimum_version == 9 and version in (9, 10, 11, 12, 13))
        or (phase == "model" and minimum_version == 10 and version in (10, 11, 12, 13))
        or (phase == "evaluation" and minimum_version == 11 and version in (11, 12, 13))
        or (phase == "experiment" and minimum_version == 12 and version in (12, 13))
        or (phase == "execution" and minimum_version == 13 and version == 13)
    ))


@contextmanager
def _session(path, *, write=False, phase="reservations", minimum_version=2):
    path = _path(path)
    with _operation(path, phase):
        try:
            path.lstat()
        except FileNotFoundError as exc:
            raise RegistryNotInitializedError("absent", f"файл отсутствует: {path}") from exc
        scripts = migrations.load_scripts()
        if len(scripts) < minimum_version:
            raise RegistryCompatibilityError(phase, f"нужна схема v{minimum_version}")
        reference = schema._reference(scripts)
        try:
            with connection(path, mode="ro") as db:
                db.execute("BEGIN")
                try:
                    info, values = _snapshot(db, scripts, reference)
                except RegistryCompatibilityError as exc:
                    # Validate the complete historical schema inside this read snapshot.
                    v = exc.version
                    if exc.phase != "upgrade_required" or not _historical_read(
                        len(scripts), v, phase, minimum_version, write
                    ):
                        raise
                    info, values = _snapshot(db, scripts[:v], schema._reference(scripts[:v]))
                if not write:
                    yield db, values, info
                    return
            with connection(path, mode="rw") as db, write_transaction(db):
                current, values = _snapshot(db, scripts, reference)
                if current != info:
                    raise RegistryIntegrityError(phase, "паспорт изменился перед записью")
                yield db, values, info
        except sqlite3.Error as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 255
            failure = RegistryOpenError if code in (
                sqlite3.SQLITE_IOERR, sqlite3.SQLITE_READONLY, sqlite3.SQLITE_FULL,
            ) else RegistryIntegrityError
            raise sqlite_failure(phase, exc, failure) from exc


def _record(row):
    rid, prefix, first, last, key, status, created, updated = row
    try:
        _positive(rid, "reservation_id")
        _check_key(key)
        if not 1 <= first <= last <= _MAX or status not in ("reserved", "committed", "cancelled"):
            raise ValueError("недопустимый диапазон или статус")
        return ReservationRecord(
            rid, _TYPES[prefix], first, last, key, status,
            schema._timestamp(created), schema._timestamp(updated),
        )
    except (KeyError, ValueError, ReservationArgumentError) as exc:
        raise RegistryIntegrityError("id_reservations", f"резерв {rid}: {exc}") from exc


def _by_key(db, key):
    row = db.execute(f"SELECT {_COLUMNS} FROM id_reservations WHERE request_key=?", (key,)).fetchone()
    return _record(row) if row else None


def _by_id(db, rid):
    row = db.execute(f"SELECT {_COLUMNS} FROM id_reservations WHERE reservation_id=?", (rid,)).fetchone()
    if row is None:
        raise ReservationNotFoundError("lookup", f"нет резерва {rid}")
    return _record(row)


def get_reservation(path: str | Path, reservation_id: int) -> ReservationRecord:
    _positive(reservation_id, "reservation_id")
    with _session(path) as (db, _, _):
        return _by_id(db, reservation_id)


def get_reservation_by_key(path: str | Path, request_key: str) -> ReservationRecord:
    _check_key(request_key)
    with _session(path) as (db, _, _):
        record = _by_key(db, request_key)
        if record is None:
            raise ReservationNotFoundError("lookup", f"нет ключа {request_key!r}")
        return record


def counters(path: str | Path) -> Mapping[ObjectType, int]:
    with _session(path) as (_, values, _):
        return MappingProxyType(values)


def _insert(db, prefix, first, last, key):
    stamp = datetime.now(UTC).strftime(migrations.STAMP)
    cursor = db.execute(
        "INSERT INTO id_reservations "
        "(object_type, first_number, last_number, request_key, status, reserved_at, updated_at) "
        "VALUES (?, ?, ?, ?, 'reserved', ?, ?)",
        (prefix, first, last, key, stamp, stamp),
    )
    return _by_id(db, cursor.lastrowid)


def _allocate(db, kind, current, count, key):
    row = db.execute(
        "SELECT last_number FROM id_reservations WHERE object_type=? ORDER BY first_number DESC LIMIT 1",
        (kind.prefix,),
    ).fetchone()
    if current != (row[0] if row else 0):
        raise RegistryIntegrityError("reserve", f"счётчик {kind.prefix} расходится с журналом")
    if count > _MAX - current:
        raise ReservationExhaustedError("reserve", f"недостаточно номеров {kind.prefix}")
    last = current + count
    db.execute("UPDATE id_counters SET last_number=? WHERE object_type=?", (last, kind.prefix))
    return _insert(db, kind.prefix, current + 1, last, key)


def reserve_range(
    path: str | Path, object_type: ObjectType, *, count: int, request_key: str
) -> ReservationRecord:
    if not isinstance(object_type, ObjectType):
        raise ReservationArgumentError("object_type", "ожидается ObjectType")
    _positive(count, "count")
    _check_key(request_key)
    with _session(path, write=True) as (db, values, _):
        record = _by_key(db, request_key)
        if record is None:
            record = _allocate(db, object_type, values[object_type], count, request_key)
        elif record.object_type is not object_type or record.count != count:
            raise ReservationConflictError("reserve", f"другой тип или размер для {request_key!r}")
    return record


def reserve(path: str | Path, object_type: ObjectType, *, request_key: str) -> ReservationRecord:
    return reserve_range(path, object_type, count=1, request_key=request_key)


def _transition(db, rid, target):
    record = _by_id(db, rid)
    if record.status == target:
        return record
    if record.status != "reserved":
        raise ReservationConflictError("transition", f"резерв {rid}: {record.status} → {target}")
    cursor = db.execute(
        "UPDATE id_reservations SET status=?, updated_at=? WHERE reservation_id=? AND status='reserved'",
        (target, datetime.now(UTC).strftime(migrations.STAMP), rid),
    )
    if cursor.rowcount != 1:
        raise ReservationConflictError("transition", f"изменён статус резерва {rid}")
    return _by_id(db, rid)


def _publication_owned(db, rid):
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='publications'").fetchone():
        return False
    if db.execute("SELECT 1 FROM publications WHERE reservation_id=?", (rid,)).fetchone():
        return True
    if (db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='block_plans'").fetchone()
            and db.execute("SELECT 1 FROM block_plans WHERE reservation_id=?", (rid,)).fetchone()):
        return True
    return bool(db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='bpr_profiles'").fetchone()
                and db.execute("SELECT 1 FROM bpr_profiles WHERE reservation_id=?", (rid,)).fetchone())


def cancel_reservation(path: str | Path, reservation_id: int) -> ReservationRecord:
    _positive(reservation_id, "reservation_id")
    with _session(path, write=True) as (db, _, _):
        if _publication_owned(db, reservation_id):
            raise ReservationConflictError("cancel", "Reservation belongs to a publication")
        result = _transition(db, reservation_id, "cancelled")
    return result


def _commit_reservation(connection: RegistryConnection, reservation_id: int) -> ReservationRecord:
    """Вызывается только внутри транзакции регистрации объектов."""
    _positive(reservation_id, "reservation_id")
    if connection.mode == "ro" or not connection.in_transaction:
        raise RegistryTransactionError("commit_reservation", "нужна активная транзакция записи")
    return _transition(connection, reservation_id, "committed")
