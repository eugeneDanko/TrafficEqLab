"""Portable logical paths and explicit filesystem operations."""

import ntpath
import os
import shutil
import tempfile
import unicodedata
from pathlib import Path, PureWindowsPath

from ..core.exceptions import ProjectError, ProjectPathError


class StorageError(ProjectError):
    pass


class PublicationConflict(StorageError):
    pass


class CorruptPackage(StorageError):
    pass


def address(value, *, component=False):
    if (type(value) is not str or not value or "\\" in value
            or PureWindowsPath(value).anchor or (component and "/" in value)
            or unicodedata.normalize("NFC", value) != value):
        raise ProjectPathError(f"Invalid portable path: {value!r}")
    for part in value.split("/"):
        if (not part or part in (".", "..") or part.endswith((" ", "."))
                or any(c in '<>:"|?*' or ord(c) < 32 for c in part)
                or ntpath.isreserved(part)):
            raise ProjectPathError(f"Invalid path component: {part!r}")
    return value


def resolve(paths, root, relative):
    if root not in ("data", "artifacts"):
        raise ProjectPathError(f"Invalid storage root: {root!r}")
    relative = address(relative)
    base = getattr(paths, root + "_root")
    path = paths.resolve(root, relative)
    if path != base / relative:
        raise ProjectPathError(f"Redirected path: {relative}")
    for item in (path, *path.parents):
        if item.is_symlink() or item.is_junction():
            raise ProjectPathError(f"Link in storage path: {item}")
        if item == base:
            break
    return path


def ensure_directory(paths, root, relative):
    parts = address(relative).split("/")
    for index in range(1, len(parts) + 1):
        prefix = "/".join(parts[:index])
        resolve(paths, root, prefix).mkdir(parents=True, exist_ok=True)
    return resolve(paths, root, relative)


def free_space(path):
    while not path.exists():
        if path == path.parent:
            raise FileNotFoundError(path)
        path = path.parent
    return shutil.disk_usage(path).free


def check_writable(paths, root, relative):
    directory = resolve(paths, root, relative)
    with tempfile.TemporaryFile(dir=directory) as stream:
        stream.write(b"1")
        stream.flush()
    return True


def atomic_write(paths, root, relative, data, *, replace):
    target = resolve(paths, root, relative)
    stream = tempfile.NamedTemporaryFile(dir=target.parent, prefix=".work-", delete=False)
    temp = Path(stream.name)
    identity = os.fstat(stream.fileno())
    try:
        with stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        resolve(paths, root, relative)
        if not os.path.samestat(identity, temp.lstat()):
            raise StorageError(f"Temporary file changed: {temp}")
        target = resolve(paths, root, relative)
        if replace:
            os.replace(temp, target)
        else:
            try:
                os.link(temp, target)
            except FileExistsError:
                if target.read_bytes() != data:
                    raise PublicationConflict(str(target)) from None
    finally:
        resolve(paths, root, relative)
        if temp.exists() and os.path.samestat(identity, temp.lstat()):
            temp.unlink()
