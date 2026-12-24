"""Fast checks use the trusted manifest and sizes. Full checks also decode files."""

from dataclasses import dataclass
from pathlib import PurePosixPath
from zipfile import BadZipFile
import csv

from ..core.exceptions import ProjectError
from ..core.hashing import file_sha256
from . import formats
from .filesystem import CorruptPackage, resolve
from .manifest import read_manifest

ERRORS = (OSError, ProjectError, ValueError, TypeError, KeyError, AttributeError,
          OverflowError, RuntimeError, BadZipFile, EOFError, csv.Error)


@dataclass(frozen=True, slots=True)
class Issue:
    address: str
    detail: str


@dataclass(frozen=True, slots=True)
class Report:
    issues: tuple[Issue, ...]

    @property
    def ok(self):
        return not self.issues


def _format(path, spec):
    suffix = path.suffix.lower()
    arrays = dict(spec.arrays)
    if suffix in (".npy", ".npz", ".h5", ".hdf5"):
        if not arrays or (suffix in (".npy", ".npz") and spec.required):
            raise ValueError("Expected numeric array specifications")
        if suffix == ".npy":
            if set(arrays) != {"array"}:
                raise ValueError("NPY requires a single 'array' specification")
            formats.read_npy(path, spec=arrays["array"])
        elif suffix == ".npz":
            formats.read_npz(path, specs=arrays)
        else:
            formats.check_hdf5(path, specs=arrays, required=spec.required)
    elif arrays:
        raise ValueError("Unexpected array specifications")
    elif path.parent.name == "bundle" and not spec.required and (
            (path.name, spec.role) in (("weights.f64", "model-weights-f64"),
                                       ("model.sha256", "model-sha256"))):
        if path.name == "weights.f64":
            if path.stat().st_size % 8:
                raise ValueError("Invalid float64 byte length")
        elif path.stat().st_size != 64 or any(c not in b"0123456789abcdef" for c in path.read_bytes()):
            raise ValueError("Invalid model digest")
    elif suffix == ".json":
        if path.name == "model.json" and spec.role == "model-description" and path.stat().st_size > 64*1024**2:
            raise ValueError("Oversized model description")
        formats.read_json(path, required=spec.required)
    elif suffix == ".csv":
        formats.read_csv(path, required=spec.required)
    else:
        raise ValueError(f"Unsupported format: {suffix}")


class FileHashMismatch(CorruptPackage):
    """The file was readable but disagreed with its registered digest."""


def check_entry(path, entry, full=True):
    if not path.is_file() or path.stat().st_size != entry.size:
        raise CorruptPackage(f"Missing file or size mismatch: {entry.path}")
    if full:
        if file_sha256(path) != entry.sha256:
            raise FileHashMismatch(f"File SHA-256 mismatch: {entry.path}")
        _format(path, entry.spec)


def verify(paths, root, relative, *, expected_sha256, mode="full"):
    if mode not in ("quick", "full"):
        raise ValueError(mode)
    try:
        manifest = read_manifest(paths, root, relative, expected_sha256=expected_sha256)
    except ERRORS as exc:
        return Report((Issue(relative, str(exc)),))
    issues = []
    for entry in manifest.files:
        name = str(PurePosixPath(relative).parent / entry.path)
        try:
            check_entry(resolve(paths, root, name), entry, mode == "full")
        except ERRORS as exc:
            issues.append(Issue(name, str(exc)))
    return Report(tuple(issues))
