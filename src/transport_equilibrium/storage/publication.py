"""Publish immutable bundles on the destination volume without SQL."""

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import PurePosixPath

from ..core.identifiers import ObjectId, ObjectType
from ..core.paths import ProjectPaths
from . import formats
from .filesystem import CorruptPackage, PublicationConflict, address, ensure_directory, resolve
from .integrity import check_entry, verify
from .manifest import NAME, _positive, build_manifest, digest, parse


@dataclass(frozen=True, slots=True)
class Prepared:
    root: str
    address: str
    object_id: str
    sha256: str
    staging: str


@dataclass(frozen=True, slots=True)
class Publication:
    root: str
    address: str
    object_id: str
    sha256: str
    reused: bool


@dataclass(frozen=True, slots=True)
class Stage:
    paths: ProjectPaths
    root: str
    address: str
    object_id: str
    schema_version: int
    staging: str
    project_id: str | None = None

    def file(self, name):
        return resolve(self.paths, self.root, self.staging + "/" + address(name))

    def write(self, name, value, **options):
        path = self.file(name)
        writer = {
            ".json": formats.write_json, ".csv": formats.write_csv,
            ".npy": formats.write_npy, ".npz": formats.write_npz,
            ".h5": formats.write_hdf5, ".hdf5": formats.write_hdf5,
        }.get(path.suffix.lower())
        if writer is None or path.name.casefold().endswith(NAME):
            raise ValueError(f"Unsupported staged file: {name}")
        if self.file(PurePosixPath(self.address).name).exists():
            raise PublicationConflict("Already sealed")
        parent = str(PurePosixPath(self.staging, name).parent)
        ensure_directory(self.paths, self.root, parent)
        writer(self.file(name), value, **options)

    def build_manifest(self, files):
        manifest = build_manifest(self, files)
        data = manifest.bytes()
        for entry in manifest.files:
            check_entry(self.file(entry.path), entry)
        with self.file(PurePosixPath(self.address).name).open("xb") as stream:
            stream.write(data)
        return Prepared(self.root, self.address, self.object_id, hashlib.sha256(data).hexdigest(), self.staging)


def prepare(paths, root, directory, object_id, *, schema_version=1, block_number=None):
    oid = ObjectId.parse(str(object_id))
    _positive(schema_version)
    folder = PurePosixPath(address(directory))
    if oid.object_type is ObjectType.SAMPLE_BLOCK:
        _positive(block_number)
        if root != "data" or len(folder.parts) != 3 or folder.parts[0] != "networks" or folder.name != "samples":
            raise ValueError("Expected networks/NET-XXXX/samples")
        ObjectId.parse(folder.parts[1], expected_type=ObjectType.NETWORK)
        filename = f"block_{block_number:04d}." + NAME
        parent = folder
    else:
        if block_number is not None or folder.name != str(oid) or len(folder.parts) < 2:
            raise ValueError("Expected an object directory")
        filename = NAME
        parent = folder.parent
    resolve(paths, root, directory)
    base = ensure_directory(paths, root, str(parent))
    stage = tempfile.mkdtemp(prefix=".prepare-", dir=base)
    relative = str(parent / PurePosixPath(os.path.basename(stage)))
    resolve(paths, root, relative)
    return Stage(paths, root, str(folder / filename), str(oid), schema_version, relative)


def _move(source, target):
    # Windows rename fails even for an existing empty destination.
    if os.name != "nt":
        raise NotImplementedError("Exclusive directory publication requires Windows")
    os.rename(source, target)


def _validate_tree(paths, item, manifest, *, moved):
    stage = resolve(paths, item.root, item.staging)
    expected = {PurePosixPath(item.address).name}
    if not moved:
        expected.update(entry.path for entry in manifest.files)
    allowed_dirs = {str(parent) for name in expected for parent in PurePosixPath(name).parents}
    for base, directories, files in stage.walk(on_error=_raise):
        for name in directories + files:
            path = base / name
            relative = path.relative_to(stage).as_posix()
            resolve(paths, item.root, item.staging + "/" + relative)
            if path.is_dir() and relative in allowed_dirs:
                continue
            if (not path.is_file() or path.stat().st_nlink != 1 or relative not in expected):
                raise CorruptPackage(f"Unexpected staged entry: {relative}")
            expected.remove(relative)
    if expected:
        raise CorruptPackage(f"Missing staged entries: {sorted(expected)}")


def _raise(error):
    raise error


def publish(paths, item, *, resume=False):
    if type(resume) is not bool:
        raise TypeError("resume must be bool")
    oid = ObjectId.parse(item.object_id)
    digest(item.sha256)
    block = oid.object_type is ObjectType.SAMPLE_BLOCK
    location = PurePosixPath(address(item.address))
    folder = location.parent
    parent = folder if block else folder.parent
    staging = PurePosixPath(address(item.staging))
    if staging.parent != parent or not staging.name.startswith(".prepare-"):
        raise ValueError("Invalid staging directory")

    def get(relative):
        return resolve(paths, item.root, str(relative))

    def confirmed(reused):
        report = verify(paths, item.root, item.address, expected_sha256=item.sha256)
        if not report.ok:
            raise CorruptPackage(str(report.issues))
        actual = parse(get(location).read_bytes(), item.sha256)
        if actual.object_id != item.object_id:
            raise PublicationConflict("Object ID mismatch")
        return Publication(item.root, item.address, item.object_id, item.sha256, reused)

    def existing():
        if hashlib.sha256(get(location).read_bytes()).hexdigest() != item.sha256:
            raise PublicationConflict(f"Different manifest at {location}")
        return confirmed(True)

    if get(location).exists():
        return existing()
    if not block and get(folder).exists():
        if get(location).exists():
            return existing()
        raise PublicationConflict(f"Incomplete destination: {folder}")

    marker = staging / location.name
    manifest = parse(get(marker).read_bytes(), item.sha256)
    if (manifest.root, manifest.address, manifest.object_id) != (item.root, item.address, item.object_id):
        raise CorruptPackage("Prepared manifest mismatch")
    entry = manifest.files[0]
    moved = block and not get(staging / entry.path).exists()
    if moved and not resume:
        raise PublicationConflict("Explicit resume required for interrupted block")
    _validate_tree(paths, item, manifest, moved=moved)
    if not moved:
        for entry in manifest.files:
            check_entry(get(staging / entry.path), entry)
    try:
        if block:
            if not moved:
                _move(get(staging / entry.path), get(folder / entry.path))
            check_entry(get(folder / entry.path), entry)
            # The payload may have taken time to move or validate.
            parse(get(marker).read_bytes(), item.sha256)
            _move(get(marker), get(location))
        else:
            parse(get(marker).read_bytes(), item.sha256)
            _move(get(staging), get(folder))
    except FileExistsError as exc:
        if get(location).exists():
            return existing()
        raise PublicationConflict(f"Destination occupied: {folder}") from exc
    return confirmed(False)
