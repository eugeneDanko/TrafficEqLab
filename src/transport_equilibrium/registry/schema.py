"""Проверка содержимого в согласованном снимке переданного соединения."""

import re
import sqlite3
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from .database import connection
from .exceptions import (
    MigrationError, RegistryCompatibilityError, RegistryConflictError, RegistryIntegrityError,
)
from .migrations import NAME, STAMP, execute_script
from .records import ProjectInfo
from .transactions import write_transaction


def _timestamp(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}(-[0-9]{2}){2}T[0-9]{2}(:[0-9]{2}){2}Z", value):
        raise ValueError(f"неверная метка UTC {value!r}")
    return datetime.strptime(value, STAMP).replace(tzinfo=UTC)


def _structure(db):
    return db.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_schema "
        "WHERE name NOT GLOB 'sqlite_*' ORDER BY type, name"
    ).fetchall()


@lru_cache(maxsize=4)
def _reference(scripts):
    # Воспроизводим только доверенные ресурсы, никогда SQL проверяемой базы.
    with TemporaryDirectory() as temp:
        with connection(Path(temp) / "reference.sqlite", mode="rwc") as db:
            for script in scripts:
                try:
                    with write_transaction(db):
                        execute_script(db, script.sql)
                except sqlite3.Error as exc:
                    error = MigrationError("reference", f"{script.step.name}: {exc}",
                                           code=getattr(exc, "sqlite_errorcode", None))
                    error.version = script.step.version
                    raise error from exc
            return tuple(_structure(db))


def _history(db, scripts):
    rows = db.execute(
        "SELECT version, name, checksum, applied_at FROM schema_migrations ORDER BY version"
    ).fetchall()
    if not rows:
        raise ValueError("нет истории миграций")
    names = set()
    for expected, (number, name, checksum, stamp) in enumerate(rows, 1):
        if type(number) is not int or number != expected:
            raise ValueError(f"ожидалась миграция {expected}, получена {number!r}")
        if not isinstance(name, str) or not re.fullmatch(NAME, name) or name in names:
            raise ValueError(f"миграция {number}: некорректное имя")
        names.add(name)
        if not isinstance(checksum, str) or not re.fullmatch("[0-9a-f]{64}", checksum):
            raise ValueError(f"миграция {number}: неверный checksum")
        _timestamp(stamp)
        if number <= len(scripts):
            step = scripts[number - 1].step
            if (name, checksum) != (step.name, step.checksum):
                raise ValueError(f"миграция {number}: конфликт имени или checksum")
    return len(rows)


def _passport(db, version):
    rows = db.execute(
        "SELECT singleton, project_id, project_name, created_at, created_with_version FROM project_info"
    ).fetchall()
    if len(rows) != 1 or rows[0][0] != 1:
        raise ValueError("ожидается один паспорт singleton=1")
    _, uid, name, stamp, package = rows[0]
    identifier = UUID(uid)
    if identifier.version != 4 or str(identifier) != uid:
        raise ValueError("неканонический UUIDv4")
    if not name or name != name.strip() or "\0" in name or not package.strip() or "\0" in package:
        raise ValueError("некорректное имя проекта или версия пакета")
    return ProjectInfo(identifier, name, _timestamp(stamp), package, version)


def validate(db, scripts, *, expected_structure=None) -> ProjectInfo:
    """Для коротких операций вызывающая сторона заранее готовит эталон актуальной схемы."""
    if expected_structure is None and db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise RegistryIntegrityError("integrity_check", "нарушена целостность SQLite")
    if expected_structure is None and db.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise RegistryIntegrityError("foreign_key_check", "нарушены внешние ключи")
    structure = _structure(db)
    names = {name.lower() for _, name, _, _ in structure}
    required = {"project_info", "schema_migrations"}
    if not names & required:
        state = "foreign" if structure else "empty"
        raise RegistryConflictError(state, "посторонняя схема" if structure else "пустой файл")
    tables = {name for kind, name, _, _ in structure if kind == "table"}
    if not required <= tables:
        raise RegistryIntegrityError("schema", "неполный набор таблиц реестра")
    version = None
    try:
        version = _history(db, scripts)
        if version > len(scripts):
            error = RegistryCompatibilityError("newer", f"версия {version} новее {len(scripts)}")
            error.version = version
            raise error
        if expected_structure is None:
            expected_structure = _reference(scripts[:version])
        elif version < len(scripts):
            error = RegistryCompatibilityError("upgrade_required", f"версия {version}, требуется apply_migrations")
            error.version = version
            raise error
        if tuple(structure) != expected_structure:
            raise ValueError(f"структура не соответствует версии {version}")
        return _passport(db, version)
    except ValueError as exc:
        error = RegistryIntegrityError("validate", str(exc))
        error.version = version
        raise error from exc
