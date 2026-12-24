"""Report incomplete publication without repairing or removing files."""

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal

from .filesystem import address, resolve
from .integrity import Issue, verify
from .manifest import NAME, digest


@dataclass(frozen=True, slots=True)
class Inspection:
    state: Literal["absent", "incomplete", "corrupt", "complete"]
    issues: tuple[Issue, ...] = ()


def inspect_publication(paths, root, relative, *, expected_sha256):
    digest(expected_sha256)
    marker = resolve(paths, root, relative)
    if not marker.exists():
        path = PurePosixPath(relative)
        if path.name == NAME:
            target = marker.parent
        elif path.name.endswith("." + NAME):
            target = resolve(paths, root, relative.removesuffix("." + NAME) + ".h5")
        else:
            raise ValueError("Invalid manifest address")
        if target.exists():
            return Inspection("incomplete", (Issue(relative, "Missing manifest"),))
        return Inspection("absent")
    result = verify(paths, root, relative, expected_sha256=expected_sha256)
    return Inspection("complete" if result.ok else "corrupt", result.issues)


def pending(paths, root, directory):
    base = resolve(paths, root, directory)
    result = []
    for path in base.iterdir():
        if path.name.startswith((".prepare-", ".work-")):
            name = address(directory + "/" + path.name)
            item = resolve(paths, root, name)
            if not item.is_dir() or any(item.iterdir()):
                result.append(name)
    return tuple(sorted(result))
