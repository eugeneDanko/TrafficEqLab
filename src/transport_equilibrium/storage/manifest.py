"""Versioned physical manifests. All addresses are logical and portable."""

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from uuid import UUID

from ..core.hashing import file_sha256
from ..core.identifiers import ObjectId, ObjectType
from .filesystem import CorruptPackage, address, resolve
from .formats import ArraySpec
from .formats.json import decode, encode

NAME = "files.manifest.json"


def digest(value):
    if type(value) is not str or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("Invalid SHA-256")
    return value


def _positive(value):
    if type(value) is not int or not 1 <= value < 2**63:
        raise ValueError("Expected positive int64")


@dataclass(frozen=True, slots=True)
class FileSpec:
    role: str
    required: tuple[str, ...] = ()
    arrays: tuple[tuple[str, ArraySpec], ...] | Mapping[str, ArraySpec] = ()

    def __post_init__(self):
        if type(self.role) is not str or not self.role.strip() or "\0" in self.role:
            raise ValueError("Invalid role")
        if (type(self.required) is not tuple or any(type(k) is not str or not k for k in self.required)
                or len(set(self.required)) != len(self.required)):
            raise ValueError("Invalid required fields")
        pairs = self.arrays.items() if isinstance(self.arrays, Mapping) else self.arrays
        pairs = tuple((name, spec) for name, spec in pairs)
        if (len(dict(pairs)) != len(pairs) or any(type(name) is not str or not name
                or type(spec) is not ArraySpec for name, spec in pairs)):
            raise ValueError("Invalid array specifications")
        object.__setattr__(self, "arrays", tuple(sorted(pairs)))
        object.__setattr__(self, "required", tuple(sorted(self.required)))


@dataclass(frozen=True, slots=True)
class FileEntry:
    path: str
    size: int
    sha256: str
    spec: FileSpec


@dataclass(frozen=True, slots=True)
class Manifest:
    root: str
    address: str
    object_id: str
    schema_version: int
    files: tuple[FileEntry, ...]
    project_id: str | None = None

    def __post_init__(self):
        _positive(self.schema_version)
        if self.project_id is not None and (type(self.project_id) is not str
                or str(UUID(self.project_id)) != self.project_id or UUID(self.project_id).version != 4):
            raise ValueError("Invalid project UUID")
        oid = ObjectId.parse(self.object_id)
        if self.root not in ("data", "artifacts") or not self.files:
            raise ValueError("Invalid root or empty manifest")
        path = PurePosixPath(address(self.address))
        if oid.object_type is ObjectType.SAMPLE_BLOCK:
            match = re.fullmatch(r"block_([0-9]+)\.files\.manifest\.json", path.name)
            if (not match or not 1 <= int(match[1]) < 2**63 or match[1] != f"{int(match[1]):04d}"
                    or self.root != "data" or len(path.parts) != 4 or path.parts[0] != "networks"
                    or path.parent.name != "samples" or len(self.files) != 1
                    or self.files[0].path != f"block_{match[1]}.h5"):
                raise ValueError("Invalid block layout")
            ObjectId.parse(path.parts[1], expected_type=ObjectType.NETWORK)
        elif path.name != NAME or path.parent.name != self.object_id:
            raise ValueError("Unexpected manifest address")
        seen = set()
        for item in self.files:
            key = address(item.path).casefold()
            if key.endswith((".f64", ".sha256")) and (
                oid.object_type is not ObjectType.MODEL or self.root != "artifacts"
                or item.path not in ("bundle/weights.f64", "bundle/model.sha256")
            ):
                raise ValueError("Only MDL bundles may contain raw weights and model digests")
            if (key in seen or PurePosixPath(key).name.endswith(NAME)
                    or type(item.size) is not int or item.size < 0 or type(item.spec) is not FileSpec):
                raise ValueError(f"Invalid file entry: {item.path}")
            digest(item.sha256)
            seen.add(key)
        if [item.path for item in self.files] != sorted(item.path for item in self.files):
            raise ValueError("Unsorted manifest")

    def bytes(self):
        rows = []
        for entry in self.files:
            rows.append(dict(path=entry.path, size=entry.size, sha256=entry.sha256,
                             role=entry.spec.role, required=list(entry.spec.required),
                             arrays={k: dict(dtype=s.dtype, shape=list(s.shape)) for k, s in entry.spec.arrays}))
        owner = {} if self.project_id is None else {"project_id": self.project_id}
        return encode(dict(**owner, version=1, root=self.root, address=self.address,
                           object_type=ObjectId.parse(self.object_id).object_type.prefix,
                           object_id=self.object_id, schema_version=self.schema_version, files=rows))


def parse(data, expected_sha256):
    if hashlib.sha256(data).hexdigest() != digest(expected_sha256):
        raise CorruptPackage("Manifest SHA-256 mismatch")
    raw = decode(data)
    if type(raw) is not dict or type(raw.get("files")) is not list:
        raise ValueError("Expected manifest with file entries")
    entries = []
    for item in raw["files"]:
        arrays = {k: ArraySpec(v["dtype"], tuple(v["shape"])) for k, v in item["arrays"].items()}
        spec = FileSpec(item["role"], tuple(item["required"]), arrays)
        entries.append(FileEntry(item["path"], item["size"], item["sha256"], spec))
    manifest = Manifest(raw["root"], raw["address"], raw["object_id"], raw["schema_version"], tuple(entries),
                        raw.get("project_id"))
    if manifest.bytes() != data:
        raise CorruptPackage("Noncanonical or unsupported manifest")
    return manifest


def read_manifest(paths, root, relative, *, expected_sha256):
    result = parse(resolve(paths, root, relative).read_bytes(), expected_sha256)
    if (result.root, result.address) != (root, relative):
        raise CorruptPackage("Manifest location mismatch")
    return result


def build_manifest(stage, files):
    entries = []
    for name, spec in sorted(files.items()):
        path = stage.file(name)
        entries.append(FileEntry(name, path.stat().st_size, file_sha256(path), spec))
    return Manifest(stage.root, stage.address, stage.object_id, stage.schema_version, tuple(entries),
                    stage.project_id)
