"""Регистрация полного резерва, чтение и состояния общего каталога."""

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from ...core.exceptions import IdentifierError, VersionError
from ...core.identifiers import ObjectId, ObjectType
from ...core.versions import require_protocol
from .. import schema
from ..database import RegistryConnection
from ..exceptions import (
    ObjectArgumentError, ObjectConflictError, ObjectNotFoundError, ObjectReservationError,
    ObjectStatusError, ObjectUnavailableError, RegistryIntegrityError, RegistryTransactionError,
    ReservationNotFoundError,
)
from ..records import ObjectPage, ObjectRecord, ObjectRegistration
from . import identifiers

_TYPES = {t.prefix: t for t in ObjectType if t.prefix in {
    "G", "NET", "BLK", "DS", "SPL", "SCH", "MDL", "EVL", "EXP",
}}
_STATUSES = ("available", "invalid", "missing", "archived")
_QUERY = """
    SELECT o.object_pk, o.object_type, o.object_number, o.reservation_id,
           o.schema_version, o.content_hash, o.hash_protocol_version, o.content_version,
           o.created_at, o.registered_at, o.status, o.status_updated_at, o.status_reason,
           r.object_type, r.first_number, r.last_number, r.status
    FROM objects AS o {index}
    LEFT JOIN id_reservations AS r ON r.reservation_id = o.reservation_id
"""
_SELECT = _QUERY.format(index="")
# При фильтре available SQLite иначе может выбрать менее избирательный индекс статуса.
_SELECT_BY_HASH = _QUERY.format(index="INDEXED BY objects_by_hash")


def _session(path, *, write=False):
    return identifiers._session(path, write=write, phase="objects", minimum_version=3)


def _positive(value, field):
    if type(value) is not int or not 1 <= value < 2**63:
        raise ObjectArgumentError(field, "ожидается положительное целое int64")


def _kind(value):
    if not isinstance(value, ObjectType) or value.prefix not in _TYPES:
        raise ObjectArgumentError("object_type", f"тип вне общего каталога: {value!r}")
    return value


def _id(value):
    if type(value) is str:
        try:
            value = ObjectId.parse(value)
        except IdentifierError as exc:
            raise ObjectArgumentError("object_id", str(exc)) from exc
    if not isinstance(value, ObjectId):
        raise ObjectArgumentError("object_id", "нужен ObjectId или каноническая строка")
    _kind(value.object_type)
    return value


def _hash(digest, protocol, version):
    if type(digest) is not str or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ObjectArgumentError("content_hash", "ожидаются 64 символа 0–9 и a–f")
    _positive(version, "content_version")
    try:
        require_protocol("canonical", protocol)
    except VersionError as exc:
        raise ObjectArgumentError("hash_protocol_version", str(exc)) from exc


def _utc(value, field):
    if not isinstance(value, datetime) or value.microsecond or value.utcoffset() is None:
        raise ObjectArgumentError(field, "нужен datetime с часовым поясом и точностью до секунды")
    try:
        return value.astimezone(UTC)
    except (ValueError, OverflowError) as exc:
        raise ObjectArgumentError(field, str(exc)) from exc


def _stamp(value):
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def _now():
    return _stamp(datetime.now(UTC))


def _status(value):
    if type(value) is not str or value not in _STATUSES:
        raise ObjectArgumentError("status", f"неизвестное состояние {value!r}")


def _reason(status, reason):
    if status == "available":
        if reason is not None:
            raise ObjectArgumentError("reason", "для доступного объекта причина должна быть None")
    else:
        if type(reason) is not str or not reason.strip() or "\0" in reason:
            raise ObjectArgumentError("reason", "нужна непустая причина без NUL")
        try:
            reason.encode("utf-8")
        except UnicodeError as exc:
            raise ObjectArgumentError("reason", "ошибка UTF-8") from exc


def _decode(row):
    (pk, prefix, number, rid, version, digest, protocol, content, created, registered,
     status, updated, reason, reserved_type, first, last, state) = row
    if state != "committed" or reserved_type != prefix or not first <= number <= last:
        raise RegistryIntegrityError("objects", f"{prefix}-{number}: нарушена связь с резервом {rid}")
    try:
        oid = ObjectId(_TYPES[prefix], number)
        _positive(pk, "object_pk")
        _positive(rid, "reservation_id")
        _positive(version, "schema_version")
        _hash(digest, protocol, content)
        _status(status)
        _reason(status, reason)
        return ObjectRecord(
            oid, version, digest, protocol, content, schema._timestamp(created),
            rid, schema._timestamp(registered), status, schema._timestamp(updated), reason,
        )
    except (KeyError, IdentifierError, ObjectArgumentError, ValueError) as exc:
        raise RegistryIntegrityError("objects", f"{prefix}-{number}: {exc}") from exc


def _prepare(reservation_id, items):
    _positive(reservation_id, "reservation_id")
    if not isinstance(items, Iterable):
        raise ObjectArgumentError("items", "нужна последовательность ObjectRegistration")
    result = []
    for item in items:
        if type(item) is not ObjectRegistration:
            raise ObjectArgumentError("item", "ожидается ObjectRegistration")
        _positive(item.schema_version, "schema_version")
        _hash(item.content_hash, item.hash_protocol_version, item.content_version)
        result.append(replace(item, object_id=_id(item.object_id), created_at=_utc(item.created_at, "created_at")))
    if not result:
        raise ObjectReservationError("register", "набор пуст")
    return tuple(sorted(result, key=lambda item: item.object_id.number))


def _insert(db, rid, item, stamp):
    db.execute(
        """INSERT INTO objects (
               object_type, object_number, reservation_id, schema_version, content_hash,
               hash_protocol_version, content_version, created_at, registered_at, status, status_updated_at
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'available', ?)""",
        (item.object_id.object_type.prefix, item.object_id.number, rid, item.schema_version,
         item.content_hash, item.hash_protocol_version, item.content_version,
         _stamp(item.created_at), stamp, stamp),
    )


def _registered(db, rid):
    rows = db.execute(_SELECT + " WHERE o.reservation_id=? ORDER BY o.object_number", (rid,))
    return tuple(_decode(row) for row in rows)


def _register_many(db: RegistryConnection, reservation_id, items):
    """Получает проверенный и отсортированный набор внутри транзакции владельца."""
    if db.mode == "ro" or not db.in_transaction:
        raise RegistryTransactionError("register", "требуется транзакция записи")
    try:
        res = identifiers._by_id(db, reservation_id)
    except ReservationNotFoundError as exc:
        raise ObjectReservationError("register", str(exc)) from exc
    if len(items) != res.count or any(
        item.object_id.object_type is not res.object_type or item.object_id.number != res.first_number + i
        for i, item in enumerate(items)
    ):
        raise ObjectReservationError("register", "требуется точное покрытие одного резерва")

    foreign = db.execute(
        """SELECT 1 FROM objects WHERE object_type=? AND object_number BETWEEN ? AND ?
           AND reservation_id<>? LIMIT 1""",
        (res.object_type.prefix, res.first_number, res.last_number, reservation_id),
    ).fetchone()
    if foreign:
        raise RegistryIntegrityError("register", "номер диапазона связан с другим резервом")
    existing = _registered(db, reservation_id)
    if res.status == "committed":
        if len(existing) != res.count or any(
            old.object_id != new.object_id for old, new in zip(existing, items)
        ):
            raise RegistryIntegrityError("register", "нарушена комплектность регистрации")
        for old, new in zip(existing, items):
            if (old.schema_version, old.content_hash, old.hash_protocol_version,
                    old.content_version, old.created_at) != (
                    new.schema_version, new.content_hash, new.hash_protocol_version,
                    new.content_version, new.created_at):
                raise ObjectConflictError("register", f"{old.object_id}: изменены данные")
        return existing
    if res.status == "cancelled":
        raise ObjectReservationError("register", "резерв отменён")

    stamp = _now()
    for item in items:
        _insert(db, reservation_id, item, stamp)
    identifiers._commit_reservation(db, reservation_id)
    return _registered(db, reservation_id)


def register_many(
    path: str | Path, reservation_id: int, items: Iterable[ObjectRegistration]
) -> tuple[ObjectRecord, ...]:
    prepared = _prepare(reservation_id, items)
    with _session(path, write=True) as (db, _, _):
        if identifiers._publication_owned(db, reservation_id):
            raise ObjectReservationError("register", "Reservation belongs to a publication")
        result = _register_many(db, reservation_id, prepared)
    return result


def register(path: str | Path, reservation_id: int, item: ObjectRegistration) -> ObjectRecord:
    return register_many(path, reservation_id, (item,))[0]


def _lookup(db, oid):
    row = db.execute(
        _SELECT + " WHERE o.object_type=? AND o.object_number=?",
        (oid.object_type.prefix, oid.number),
    ).fetchone()
    if row is None:
        raise ObjectNotFoundError("lookup", f"{oid} не зарегистрирован")
    return _decode(row)


def get_record(path: str | Path, object_id: ObjectId | str) -> ObjectRecord:
    oid = _id(object_id)
    with _session(path) as (db, _, _):
        return _lookup(db, oid)


def get(path: str | Path, object_id: ObjectId | str) -> ObjectRecord:
    record = get_record(path, object_id)
    if record.status != "available":
        raise ObjectUnavailableError("get", f"{record.object_id}: {record.status}")
    return record


def exists(path: str | Path, object_id: ObjectId | str) -> bool:
    try:
        get(path, object_id)
    except (ObjectNotFoundError, ObjectUnavailableError):
        return False
    return True


def set_status(
    path: str | Path, object_id: ObjectId | str, *, expected_status: str, status: str,
    reason: str | None = None, verified: bool = False,
) -> ObjectRecord:
    oid = _id(object_id)
    _status(expected_status)
    _status(status)
    _reason(status, reason)
    if type(verified) is not bool:
        raise ObjectArgumentError("verified", "ожидается bool")
    with _session(path, write=True) as (db, _, _):
        record = _lookup(db, oid)
        if (record.status, record.status_reason) != (status, reason):
            if record.status != expected_status:
                raise ObjectStatusError("status", f"{oid}: текущий статус {record.status}")
            if (record.status == "available") == (status == "available"):
                raise ObjectStatusError("status", f"{oid}: переход запрещён")
            if status == "available" and not verified:
                raise ObjectStatusError("status", "для восстановления требуется verified=True")
            result = db.execute(
                """UPDATE objects SET status=?, status_reason=?, status_updated_at=?
                   WHERE object_type=? AND object_number=? AND status=?""",
                (status, reason, _now(), oid.object_type.prefix, oid.number, expected_status),
            )
            if result.rowcount != 1:
                raise ObjectStatusError("status", f"{oid}: запись изменилась")
            record = _lookup(db, oid)
    return record


def _cursor(project_id, filters, pk):
    # Контроль случайных искажений и области применения, не секретная подпись.
    header = b"\x01" + project_id.bytes + pk.to_bytes(8, "big")
    payload = json.dumps(filters, sort_keys=True, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(header + hashlib.sha256(header + payload).digest()).decode()


def _after(cursor, project_id, filters):
    if type(cursor) is str and len(cursor) == 76:
        try:
            raw = base64.b64decode(cursor, altchars=b"-_", validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ObjectArgumentError("cursor", "повреждённый курсор") from exc
        pk = int.from_bytes(raw[17:25], "big")
        if 0 < pk < 2**63 and cursor == _cursor(project_id, filters, pk):
            return pk
    raise ObjectArgumentError("cursor", "курсор повреждён либо изменились проект или фильтры")


def find(
    path: str | Path, *, object_type: ObjectType | None = None, status: str | None = "available",
    min_number: int | None = None, max_number: int | None = None, schema_version: int | None = None,
    registered_from: datetime | None = None, registered_to: datetime | None = None,
    content_hash: str | None = None, hash_protocol_version: int | None = None,
    content_version: int | None = None, limit: int = 100, cursor: str | None = None,
) -> ObjectPage:
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ObjectArgumentError("limit", "размер страницы от 1 до 1000")
    filters = {}
    if object_type is not None:
        filters["object_type ="] = _kind(object_type).prefix
    if status is not None:
        _status(status)
        filters["status ="] = status
    for field, value in (("object_number >=", min_number), ("object_number <=", max_number),
                         ("schema_version =", schema_version)):
        if value is not None:
            _positive(value, field)
            filters[field] = value
    if min_number is not None and max_number is not None and min_number > max_number:
        raise ObjectArgumentError("find", "границы номеров перепутаны")
    if registered_from is not None:
        filters["registered_at >="] = _stamp(_utc(registered_from, "registered_from"))
    if registered_to is not None:
        filters["registered_at <"] = _stamp(_utc(registered_to, "registered_to"))
    if registered_from is not None and registered_to is not None:
        if filters["registered_at >="] >= filters["registered_at <"]:
            raise ObjectArgumentError("find", "требуется непустой интервал времени")
    if any(v is not None for v in (content_hash, hash_protocol_version, content_version)):
        _kind(object_type)
        _hash(content_hash, hash_protocol_version, content_version)
        filters["content_hash ="] = content_hash
        filters["hash_protocol_version ="] = hash_protocol_version
        filters["content_version ="] = content_version

    with _session(path) as (db, _, info):
        after = 0 if cursor is None else _after(cursor, info.project_id, filters)
        conditions = ["o.object_pk > ?", *(f"o.{field} ?" for field in filters)]
        select = _SELECT_BY_HASH if content_hash is not None else _SELECT
        sql = select + " WHERE " + " AND ".join(conditions) + " ORDER BY o.object_pk LIMIT ?"
        rows = db.execute(sql, (after, *filters.values(), limit + 1)).fetchall()
        token = _cursor(info.project_id, filters, rows[limit - 1][0]) if len(rows) > limit else None
        return ObjectPage(tuple(_decode(row) for row in rows[:limit]), token)


def find_by_hash(
    path: str | Path, *, object_type: ObjectType, content_hash: str, hash_protocol_version: int,
    content_version: int, status: str | None = "available", schema_version: int | None = None,
    limit: int = 100, cursor: str | None = None,
) -> ObjectPage:
    _kind(object_type)
    _hash(content_hash, hash_protocol_version, content_version)
    return find(
        path, object_type=object_type, content_hash=content_hash,
        hash_protocol_version=hash_protocol_version, content_version=content_version,
        status=status, schema_version=schema_version, limit=limit, cursor=cursor,
    )
