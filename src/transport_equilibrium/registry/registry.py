"""Явные операции с локальным реестром по абсолютному пути."""

import os
import sqlite3
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from . import migrations
from .database import _uri, connection
from .exceptions import (
    MigrationError, RegistryBusyError, RegistryCompatibilityError, RegistryConflictError,
    RegistryError, RegistryIntegrityError, RegistryNotInitializedError, RegistryOpenError,
    RegistryRollbackError, sqlite_failure,
)
from .records import MigrationPlan, MigrationReport, ProjectInfo, RegistryStatus
from .schema import validate
from .transactions import write_transaction


def _path(path):
    _uri(path, "ro")
    return Path(path)


@contextmanager
def _operation(path, phase):
    try:
        yield
    except RegistryError as exc:
        if exc.path is None:
            exc.path = path
            exc.add_note(str(path))
        raise
    except OSError as exc:
        error = RegistryOpenError(phase, f"{path}: {exc}")
        error.path = path
        raise error from exc


def _read(path, scripts):
    with _operation(path, "inspect"):
        try:
            path.lstat()
        except FileNotFoundError as exc:
            raise RegistryNotInitializedError("absent", f"файл отсутствует: {path}") from exc
        try:
            with connection(path, mode="ro") as db:
                db.execute("BEGIN")
                return validate(db, scripts)
        except sqlite3.Error as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 255
            if code in (sqlite3.SQLITE_NOTADB, sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_ERROR):
                raise sqlite_failure("validate", exc, RegistryIntegrityError) from exc
            raise sqlite_failure("inspect", exc, RegistryOpenError) from exc


def inspect_registry(path: str | Path) -> RegistryStatus:
    path = _path(path)
    scripts = migrations.load_scripts()
    try:
        info = _read(path, scripts)
    except (RegistryNotInitializedError, RegistryConflictError,
            RegistryIntegrityError, RegistryCompatibilityError) as exc:
        state = "invalid" if isinstance(exc, RegistryIntegrityError) else exc.phase
        return RegistryStatus(path, state, exc.version, len(scripts), str(exc))
    if info.schema_version < len(scripts):
        state, detail = "upgrade_required", "требуется явное обновление"
    else:
        state, detail = "current", "схема и паспорт проверены"
    return RegistryStatus(path, state, info.schema_version, len(scripts), detail)


def _current(path, scripts):
    info = _read(path, scripts)
    if info.schema_version != len(scripts):
        error = RegistryCompatibilityError(
            "upgrade_required", f"{path}: требуется обновление с {info.schema_version} до {len(scripts)}"
        )
        error.path, error.version = path, info.schema_version
        raise error
    return info


def read_project_info(path: str | Path) -> ProjectInfo:
    return _current(_path(path), migrations.load_scripts())


def plan_migrations(path: str | Path) -> MigrationPlan:
    path = _path(path)
    scripts = migrations.load_scripts()
    return migrations.make_plan(_read(path, scripts).schema_version, scripts)


def _apply(path, scripts, previous, passport=None):
    applied = []
    for script in scripts[previous:]:
        number = script.step.version
        try:
            with connection(path, mode="rw") as db, write_transaction(db):
                if number == 1:
                    if passport is None or db.execute("SELECT 1 FROM sqlite_schema").fetchone():
                        raise RegistryConflictError("initialize", "кандидат не пуст")
                else:
                    actual = validate(db, scripts)
                    if actual.schema_version >= number:
                        continue
                    if actual.schema_version != number - 1:
                        raise RegistryIntegrityError("apply", "изменилась история миграций")
                record = migrations.apply_step(db, script, passport if number == 1 else None)
                if validate(db, scripts).schema_version != number:
                    raise RegistryIntegrityError("apply", "неверная версия после шага")
            applied.append(record)
        except (sqlite3.Error, RegistryError) as exc:
            done = tuple(item.version for item in applied)
            detail = f"{path}: шаг {number}, подтверждены {done}"
            if isinstance(exc, (RegistryBusyError, RegistryRollbackError)):
                exc.path, exc.version, exc.applied_versions = path, number, done
                exc.add_note(detail)
                raise
            error = MigrationError("apply", f"{detail}: {exc}", code=getattr(exc, "sqlite_errorcode", None))
            error.path, error.version, error.applied_versions = path, number, done
            raise error from exc
    return MigrationReport(previous, len(scripts), tuple(applied))


def apply_migrations(path: str | Path) -> MigrationReport:
    path = _path(path)
    scripts = migrations.load_scripts()
    info = _read(path, scripts)
    return _apply(path, scripts, info.schema_version)


def _existing(path, scripts, name):
    info = _current(path, scripts)
    if name != info.project_name:
        error = RegistryConflictError("initialize", f"{path}: проект {info.project_name!r}, запрошен {name!r}")
        error.version = info.schema_version
        raise error
    return info


def _publish(candidate, path):
    if os.name == "nt":
        os.rename(candidate, path)  # Windows отказывает, если назначение уже существует.
    else:
        os.link(candidate, path)


def initialize(path: str | Path, *, project_name: str) -> ProjectInfo:
    path = _path(path)
    scripts = migrations.load_scripts()
    with _operation(path, "initialize"):
        if not isinstance(project_name, str) or not project_name.strip() or "\0" in project_name:
            raise RegistryConflictError("initialize", "нужно непустое имя проекта без NUL")
        name = project_name.strip()
        try:
            name.encode("utf-8")
        except UnicodeError as exc:
            raise RegistryConflictError("initialize", "имя не кодируется в UTF-8") from exc
        try:
            return _existing(path, scripts, name)
        except RegistryNotInitializedError:
            pass

        path.parent.mkdir(parents=True, exist_ok=True)
        passport = (str(uuid4()), name, version("transport-equilibrium"))
        with NamedTemporaryFile(dir=path.parent, prefix=".registry-", suffix=".tmp", delete=False) as tmp:
            candidate = Path(tmp.name)
        published = False
        try:
            _apply(candidate, scripts, 0, passport)
            info = _existing(candidate, scripts, name)
            try:
                _publish(candidate, path)
                published = True
            except FileExistsError:
                return _existing(path, scripts, name)
            return info
        except RegistryError as exc:
            if exc.path == candidate:
                exc.path = path
                exc.add_note(f"Назначение: {path}")
            raise
        finally:
            # После rename исходное имя на Windows уже не принадлежит операции.
            if not published or os.name != "nt":
                candidate.unlink(missing_ok=True)
