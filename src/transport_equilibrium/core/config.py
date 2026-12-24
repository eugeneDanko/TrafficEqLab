"""Чтение независимых слоёв настроек проекта."""

import json
from dataclasses import dataclass, fields
from pathlib import Path

from .exceptions import ConfigurationError


@dataclass(frozen=True, slots=True)
class PathConfig:
    data: str
    artifacts: str
    registry: str
    logs: str
    cache: str


ROOT_NAMES = tuple(field.name for field in fields(PathConfig))


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    schema_version: int
    paths: PathConfig


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"повторный ключ {key!r}")
        result[key] = value
    return result


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    except (OSError, ValueError, RecursionError) as exc:
        if isinstance(exc, FileNotFoundError) and path.name == "local.json" and not path.is_symlink():
            return {}
        raise ConfigurationError(f"{path}: {exc}") from exc


def _validate(layer, source, *, full=False):
    if not isinstance(layer, dict):
        raise ConfigurationError(f"{source}: ожидается объект")
    for key in layer:
        if key != "paths" and not (full and key == "schema_version"):
            raise ConfigurationError(f"{source}: недопустимый ключ {key!r}")
    if full:
        version = layer.get("schema_version")
        if type(version) is not int or version != 1:
            raise ConfigurationError(f"{source}: schema_version должна быть целым числом 1")
        if "paths" not in layer:
            raise ConfigurationError(f"{source}: отсутствует paths")
    paths = layer.get("paths", {})
    if not isinstance(paths, dict):
        raise ConfigurationError(f"{source}: paths должен быть объектом")
    for name, value in paths.items():
        if name not in ROOT_NAMES:
            raise ConfigurationError(f"{source}: неизвестный ключ paths.{name}")
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(f"{source}, paths.{name}: ожидается непустая строка")
    if full:
        for name in ROOT_NAMES:
            if name not in paths:
                raise ConfigurationError(f"{source}: отсутствует paths.{name}")
    return paths


def layers(root: Path, overrides):
    directory = root / "configs" / "project"
    for filename in ("default.json", "local.json"):
        yield filename, _validate(_read(directory / filename), filename, full=filename == "default.json")
    if overrides is not None:
        yield "overrides", _validate(overrides, "overrides")
