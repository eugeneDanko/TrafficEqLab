"""Короткоживущие соединения с явно выбранным режимом доступа."""

import math
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from .exceptions import RegistryConfigurationError, RegistryOpenError, sqlite_failure

Mode = Literal["ro", "rw", "rwc"]


class RegistryConnection(sqlite3.Connection):
    """Соединение принадлежит контексту connection()."""

    mode: Mode


def _timeout_ms(seconds: float) -> int:
    if type(seconds) not in (int, float) or not 0 <= seconds <= 2_147_483.647:
        raise RegistryConfigurationError("timeout", "ожидается от 0 до 2147483.647 секунды")
    return math.ceil(seconds * 1000)


def _uri(path: str | Path, mode: Mode) -> str:
    if type(mode) is not str or mode not in ("ro", "rw", "rwc"):
        raise RegistryOpenError("open", f"неизвестный режим {mode!r}")
    if not isinstance(path, (str, Path)) or "\0" in str(path):
        raise RegistryOpenError("open", f"недопустимый путь {path!r}")
    file = Path(path)
    if not file.is_absolute() or file.drive.startswith("\\\\") or not file.name:
        raise RegistryOpenError("open", f"нужен абсолютный путь к локальному файлу: {path}")
    return f"{file.as_uri()}?mode={mode}"


def _configure(db: RegistryConnection, timeout_ms: int) -> None:
    db.execute(f"PRAGMA busy_timeout = {timeout_ms}").close()
    db.execute("PRAGMA foreign_keys = ON")
    expected = {"busy_timeout": timeout_ms, "foreign_keys": 1}
    if db.mode != "ro":
        # Только читаем режим. Даже rwc может открыть уже существующий файл.
        expected["journal_mode"] = "delete"
        db.execute("PRAGMA synchronous = FULL")
        expected["synchronous"] = 2
    for name, value in expected.items():
        row = db.execute(f"PRAGMA {name}").fetchone()
        if row != (value,):
            raise RegistryConfigurationError(
                "configure", f"PRAGMA {name}: получено {row}, ожидается {value}"
            )


@contextmanager
def connection(
    path: str | Path, *, mode: Mode, timeout_seconds: float = 30.0
) -> Iterator[RegistryConnection]:
    """Открыть файл без создания каталогов и закрыть при любом выходе."""
    uri = _uri(path, mode)
    timeout_ms = _timeout_ms(timeout_seconds)
    try:
        db = sqlite3.connect(
            uri, uri=True, factory=RegistryConnection, autocommit=True,
            timeout=0, cached_statements=0,
        )
    except sqlite3.Error as exc:
        raise sqlite_failure(f"open {path} ({mode})", exc, RegistryOpenError) from exc
    try:
        db.mode = mode
        try:
            _configure(db, timeout_ms)
        except sqlite3.Error as exc:
            raise sqlite_failure("configure", exc, RegistryConfigurationError) from exc
        yield db
    finally:
        db.close()
