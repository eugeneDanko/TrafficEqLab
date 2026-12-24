"""Проверка корней и разрешение логических адресов без записи на диск."""

import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from .config import ROOT_NAMES
from .exceptions import ProjectPathError


def _path(value, label):
    if not isinstance(value, (str, Path)) or not str(value).strip() or "\0" in str(value):
        raise ProjectPathError(f"{label}: недопустимый путь {value!r}")
    path = Path(value)
    if path.anchor and not path.is_absolute():
        raise ProjectPathError(f"{label}: неоднозначный путь {value!r}")
    if os.name == "nt" and os.path.isreserved(path):
        raise ProjectPathError(f"{label}: недопустимый путь Windows {value!r}")
    return path


def _normalize(path, label, *, directory=True):
    try:
        resolved = path.resolve()
        parent = resolved if directory else resolved.parent
        for item in (parent, *parent.parents):
            if item.exists() and not item.is_dir():
                raise ProjectPathError(f"{label}: {item} не является каталогом")
        return resolved
    except (OSError, ValueError) as exc:
        raise ProjectPathError(f"{label}, {path}: {exc}") from exc


def project_directory(root):
    path = _path(root, "project_root")
    if not path.is_absolute():
        raise ProjectPathError(f"project_root: требуется абсолютный путь, получен {path}")
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_dir():
            raise ProjectPathError(f"project_root: {path} не является каталогом")
        return resolved
    except (OSError, ValueError) as exc:
        raise ProjectPathError(f"project_root, {path}: {exc}") from exc


def storage_directory(root, value, source, name):
    label = f"{source}, paths.{name}"
    path = _path(value, label)
    if path.is_absolute():
        if source == "default.json":
            raise ProjectPathError(f"{label}: требуется относительный путь, получен {path}")
        return _normalize(path, label)
    result = _normalize(root / path, label)
    if not result.is_relative_to(root):
        raise ProjectPathError(f"{label}: {path} выходит за пределы {root}")
    return result


def _child(base, address, label, *, directory=False):
    path = _path(address, label)
    if path.anchor or not path.parts or ".." in path.parts:
        raise ProjectPathError(f"{label}: недопустимый относительный адрес {address!r}")
    result = _normalize(base / path, label, directory=directory)
    if result == base or not result.is_relative_to(base):
        raise ProjectPathError(f"{label}: {address} выходит за пределы {base}")
    return result


@dataclass(frozen=True, slots=True)
class ProjectPaths:
    project_root: Path
    data_root: Path
    artifacts_root: Path
    registry_root: Path
    logs_root: Path
    cache_root: Path
    graphs_root: Path
    networks_root: Path
    datasets_root: Path
    splits_root: Path
    work_root: Path
    models_root: Path
    evaluations_root: Path
    experiments_root: Path
    registry_path: Path

    @classmethod
    def build(cls, root, roots, sources):
        def label(name):
            return f"{sources[name]}, paths.{name}"

        for name, path in roots.items():
            if root.is_relative_to(path):
                raise ProjectPathError(f"{label(name)}: {path} совпадает с проектом или содержит его")
        for a, b in combinations(roots, 2):
            if roots[a].is_relative_to(roots[b]) or roots[b].is_relative_to(roots[a]):
                raise ProjectPathError(f"{label(b)}: {roots[b]} конфликтует с {label(a)} ({roots[a]})")

        paths = {f"{key}_root": path for key, path in roots.items()}
        for name, children in (
            ("data", ("graphs", "networks", "datasets", "splits", "work")),
            ("artifacts", ("models", "evaluations", "experiments")),
        ):
            for child in children:
                paths[f"{child}_root"] = _child(roots[name], child, label(name), directory=True)
        registry = _child(roots["registry"], "project.sqlite", label("registry"))
        return cls(project_root=root, registry_path=registry, **paths)

    def resolve(self, name: str, address: str | Path) -> Path:
        if name not in ROOT_NAMES:
            raise ProjectPathError(f"resolve: неизвестный корень {name!r}")
        return _child(getattr(self, f"{name}_root"), address, f"resolve({name})")
