"""Проверка форматов и явно объявленной совместимости."""

import re
from collections.abc import Collection

from .exceptions import UnsupportedVersionError, VersionError

CANONICAL_PROTOCOL = 1
SEED_PROTOCOL = 1
_PROTOCOLS = {"canonical": CANONICAL_PROTOCOL, "seed": SEED_PROTOCOL}
_COMPONENT = r"(?:0|[1-9][0-9]*)"
_ALGORITHM = re.compile(rf"{_COMPONENT}\.{_COMPONENT}\.{_COMPONENT}")


def validate_schema_version(value: int) -> int:
    if type(value) is not int or value <= 0:
        raise VersionError(f"Версия схемы должна быть положительным целым, получено {value!r}")
    return value


def validate_algorithm_version(value: str) -> str:
    if type(value) is not str or not _ALGORITHM.fullmatch(value):
        raise VersionError(f"Ожидается MAJOR.MINOR.PATCH, получено {value!r}")
    return value


def require_schema_version(component: str, version: int, supported: Collection[int]) -> None:
    if not isinstance(supported, Collection) or isinstance(supported, (str, bytes)):
        raise VersionError(f"{component}: ожидается коллекция версий схемы")
    try:
        validate_schema_version(version)
        allowed = {validate_schema_version(item) for item in supported}
    except VersionError as exc:
        raise VersionError(f"{component}: {exc}") from exc
    if version not in allowed:
        raise UnsupportedVersionError(f"{component}: получена версия {version}, ожидается одна из {sorted(allowed)}")


def require_algorithm(name: str, version: str, *, expected_name: str, expected_version: str) -> None:
    for label, value in ((name, version), (expected_name, expected_version)):
        if type(label) is not str or not label.strip():
            raise VersionError("Требуется непустое имя алгоритма")
        try:
            validate_algorithm_version(value)
        except VersionError as exc:
            raise VersionError(f"{label}: {exc}") from exc
    if (name, version) != (expected_name, expected_version):
        raise UnsupportedVersionError(
            f"Получен {name} {version}, ожидается {expected_name} {expected_version}"
        )


def require_protocol(name: str, version: int) -> None:
    if type(name) is not str or name not in _PROTOCOLS:
        raise UnsupportedVersionError(f"Неизвестный протокол {name!r}, допустимы {tuple(_PROTOCOLS)}")
    require_schema_version(name, version, (_PROTOCOLS[name],))
