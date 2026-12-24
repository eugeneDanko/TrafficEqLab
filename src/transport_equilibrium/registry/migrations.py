"""Чтение штатных SQL-ресурсов и выполнение отдельных шагов."""

import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import resources

from ..core.exceptions import FileHashError
from ..core.hashing import file_sha256
from .exceptions import MigrationError
from .records import MigrationPlan, MigrationRecord, MigrationStep
from .transactions import _guard

NAME = r"[a-z][a-z0-9_]*"
STAMP = "%Y-%m-%dT%H:%M:%SZ"


@dataclass(frozen=True, slots=True)
class Script:
    step: MigrationStep
    sql: str


def load_scripts(directory=None) -> tuple[Script, ...]:
    scripts = []
    names = set()
    source = "sql/migrations"
    try:
        if directory is None:
            directory = resources.files(__package__).joinpath("sql", "migrations")
        for source in sorted(directory.iterdir(), key=lambda item: item.name):
            match = re.fullmatch(rf"([0-9]{{4}})_({NAME})\.sql", source.name)
            if not match or not source.is_file():
                raise ValueError("недопустимое имя ресурса")
            number, name = int(match[1]), match[2]
            if number != len(scripts) + 1 or name in names:
                raise ValueError("нарушена нумерация или повторено имя")
            if number == 1 and name != "initial_registry":
                raise ValueError("ожидается 0001_initial_registry.sql")
            with resources.as_file(source) as path:
                checksum = file_sha256(path)
                sql = path.read_bytes().decode("utf-8")
            if (not sql.strip() or sql.startswith("\ufeff") or "\r" in sql
                    or "\0" in sql or not sql.endswith("\n") or sql.endswith("\n\n")):
                raise ValueError("ожидается SQL в UTF-8 без BOM, с LF и одним завершающим LF")
            scripts.append(Script(MigrationStep(number, name, checksum), sql))
            names.add(name)
        if not scripts:
            raise ValueError("отсутствуют миграции")
    except (OSError, ValueError, FileHashError) as exc:
        error = MigrationError("resources", f"{source}: {exc}")
        error.path = source
        error.version = len(scripts) + 1
        raise error from exc
    return tuple(scripts)


def make_plan(current, scripts):
    return MigrationPlan(current, len(scripts), tuple(s.step for s in scripts[current:]))


def execute_script(db, sql):
    """SQLite распознаёт границы строк, комментариев и тела триггера."""
    guard = _guard(db)

    def authorize(action, *args):
        if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH, sqlite3.SQLITE_PRAGMA):
            return sqlite3.SQLITE_DENY
        return guard(action, *args)

    db.set_authorizer(authorize)
    try:
        start = 0
        for end, char in enumerate(sql, 1):
            if char == ";" and sqlite3.complete_statement(sql[start:end]):
                db.execute(sql[start:end]).close()
                start = end
        if sql[start:].strip():
            db.execute(sql[start:]).close()
    finally:
        db.set_authorizer(guard)


def apply_step(db, script, passport=None):
    execute_script(db, script.sql)
    now = datetime.now(UTC).replace(microsecond=0)
    stamp = now.strftime(STAMP)
    if passport is not None:
        uid, name, package = passport
        db.execute("INSERT INTO project_info VALUES (1, ?, ?, ?, ?)", (uid, name, stamp, package))
    step = script.step
    db.execute(
        "INSERT INTO schema_migrations(version, name, checksum, applied_at) VALUES (?, ?, ?, ?)",
        (step.version, step.name, step.checksum, stamp),
    )
    return MigrationRecord(step.version, step.name, step.checksum, now)
