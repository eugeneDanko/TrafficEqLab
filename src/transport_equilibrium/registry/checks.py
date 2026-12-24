"""Диагностика одного снимка реестра без исправления данных."""

import sqlite3
from pathlib import Path

from ..core.exceptions import ProjectError
from . import migrations, schema
from .database import connection
from .exceptions import RegistryIntegrityError, RegistryOpenError, sqlite_failure
from .records import RegistryCheckReport, RegistryIssue, RegistryIssueCode
from .registry import _operation, _path
from .repositories import identifiers, objects, publications


def _ranges(db, issues):
    counters = dict(db.execute("SELECT object_type, last_number FROM id_counters"))
    ends = dict.fromkeys(identifiers._TYPES, 0)
    rows = db.execute(
        f"SELECT {identifiers._COLUMNS} FROM id_reservations ORDER BY object_type, first_number"
    )
    for row in rows:
        address = f"id_reservations[{row[0]}]"
        try:
            record = identifiers._record(row)
        except (RegistryIntegrityError, TypeError) as exc:
            issues.append(RegistryIssue(RegistryIssueCode.RESERVATION, address, str(exc)))
            continue
        if record.updated_at < record.reserved_at or (
            record.status == "reserved" and record.updated_at != record.reserved_at
        ):
            issues.append(RegistryIssue(RegistryIssueCode.RESERVATION, address, "несогласованные даты"))
        prefix = record.object_type.prefix
        expected = ends[prefix] + 1
        if record.first_number != expected:
            code = RegistryIssueCode.GAP if record.first_number > expected else RegistryIssueCode.OVERLAP
            issues.append(RegistryIssue(code, address, f"{prefix}: начало {record.first_number}, ожидалось {expected}"))
        ends[prefix] = max(ends[prefix], record.last_number)

    for prefix in sorted(ends.keys() | counters.keys()):
        value = counters.get(prefix)
        if type(value) is not int or value != ends.get(prefix):
            issues.append(RegistryIssue(
                RegistryIssueCode.COUNTER, f"id_counters[{prefix}]",
                f"получено {value}, ожидалось {ends.get(prefix)}",
            ))


def _catalog(db, issues):
    for row in db.execute(objects._SELECT):
        try:
            record = objects._decode(row)
            if record.status_updated_at < record.registered_at:
                raise ValueError("изменение статуса до регистрации")
        except (RegistryIntegrityError, TypeError, ValueError) as exc:
            issues.append(RegistryIssue(RegistryIssueCode.OBJECT, f"objects[{row[0]}]", str(exc)))

    # Уникальность пары (тип, номер) обеспечивает схема. Считаем только
    # подходящие строки, даже когда последний номер равен INT64_MAX.
    rows = db.execute("""
        SELECT r.reservation_id, r.object_type, r.first_number, r.last_number,
               (SELECT count(*) FROM objects o
                WHERE o.reservation_id = r.reservation_id AND o.object_type = r.object_type
                  AND o.object_number BETWEEN r.first_number AND r.last_number)
        FROM id_reservations r WHERE r.status = 'committed'
    """)
    for rid, prefix, first, last, actual in rows:
        if prefix in objects._TYPES and actual != last - first + 1:
            issues.append(RegistryIssue(
                RegistryIssueCode.COVERAGE, f"id_reservations[{rid}]",
                f"{prefix}: найдено {actual} объектов из {last - first + 1}",
            ))


def _snapshot(db, scripts, issues):
    for (message,) in db.execute("PRAGMA integrity_check"):
        if message != "ok":
            issues.append(RegistryIssue(RegistryIssueCode.INTEGRITY, "integrity_check", message))
    structure = tuple(schema._structure(db))
    tables = {name for kind, name, _, _ in structure if kind == "table"}
    required = {"schema_migrations", "project_info"}
    if not required <= tables:
        code = RegistryIssueCode.SCHEMA
        if not required & tables:
            code = RegistryIssueCode.FOREIGN if structure else RegistryIssueCode.EMPTY
        issues.append(RegistryIssue(code, "sqlite_schema", f"нет таблиц {sorted(required - tables)}"))
        return None

    for table, rowid, parent, key in db.execute("PRAGMA foreign_key_check"):
        issues.append(RegistryIssue(
            RegistryIssueCode.FOREIGN_KEY, f"{table}[{rowid}]", f"ссылка {key} на {parent}",
        ))
    try:
        version = schema._history(db, scripts)
    except ValueError as exc:
        issues.append(RegistryIssue(RegistryIssueCode.HISTORY, "schema_migrations", str(exc)))
        return None
    if version != len(scripts):
        code = RegistryIssueCode.NEWER if version > len(scripts) else RegistryIssueCode.UPGRADE_REQUIRED
        issues.append(RegistryIssue(code, "schema_migrations", f"версия {version}, нужна {len(scripts)}"))
        if version > len(scripts):
            return version
    expected = schema._reference(scripts[:version])
    if structure != expected:
        for kind, name in sorted({row[:2] for row in set(structure) ^ set(expected)}):
            issues.append(RegistryIssue(RegistryIssueCode.SCHEMA, f"{kind}[{name}]", f"отличие от v{version}"))
        return version
    try:
        info = schema._passport(db, version)
    except (ValueError, TypeError, AttributeError) as exc:
        info = None
        issues.append(RegistryIssue(RegistryIssueCode.PASSPORT, "project_info[1]", str(exc)))
    if version >= 2:
        _ranges(db, issues)
    if version >= 3:
        _catalog(db, issues)
    if version >= 4 and info is not None:
        for pid, key in db.execute("SELECT publication_id, request_key FROM publications"):
            try:
                publications.load(db, info.project_id, key=key)
            except ProjectError as exc:
                issues.append(RegistryIssue(RegistryIssueCode.PUBLICATION, f"publications[{pid}]", str(exc)))
    if version >= 5 and info is not None:
        from .repositories.generation import check_rows

        try:
            check_rows(db)
            if version >= 6:
                from .repositories.runs import check_rows as check_runs
                check_runs(db)
        except (ProjectError, ValueError, KeyError, TypeError, AttributeError) as exc:
            issues.append(RegistryIssue(RegistryIssueCode.GENERATION, "graphs/bpr_profiles/networks", str(exc)))
    return version


def check(path: str | Path) -> RegistryCheckReport:
    path = _path(path)
    issues = []
    version = None
    with _operation(path, "check"):
        try:
            path.lstat()
        except FileNotFoundError:
            issue = RegistryIssue(RegistryIssueCode.ABSENT, str(path), "файл отсутствует")
            return RegistryCheckReport(path, None, (issue,))
        scripts = migrations.load_scripts()
        try:
            with connection(path, mode="ro") as db:
                db.execute("BEGIN")
                version = _snapshot(db, scripts, issues)
        except sqlite3.Error as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 255
            if code == sqlite3.SQLITE_ERROR:
                issues.append(RegistryIssue(RegistryIssueCode.SCHEMA, "sqlite_schema", str(exc)))
            elif code in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB) or "Could not decode" in str(exc):
                issues.append(RegistryIssue(RegistryIssueCode.INTEGRITY, str(path), str(exc)))
            else:
                raise sqlite_failure("check", exc, RegistryOpenError) from exc
    return RegistryCheckReport(path, version, tuple(issues))
