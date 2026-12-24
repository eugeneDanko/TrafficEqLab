"""Four immutable Dataset files. The storage layer owns the manifest."""

from ..core.hashing import file_sha256
from ..core.identifiers import ObjectId, ObjectType
from ..storage import ArraySpec, FileSpec
from ..storage.formats import read_npy
from ..storage.manifest import NAME
from .snapshot import HEADER, binding, check, checked_documents, header_count, restore

SPEC = "specification.json"
STATS = "statistics.json"
IDS = "sample_ids.npy"
HASHES = "sample_hashes.npy"


def descriptions(k):
    return {
        SPEC: FileSpec("specification", required=HEADER),
        STATS: FileSpec("statistics", required=("report", "statistics")),
        IDS: FileSpec("sample_ids", arrays={"array": ArraySpec("<i8", (k,))}),
        HASHES: FileSpec("sample_hashes", arrays={"array": ArraySpec("|u1", (k, 32))}),
    }


def _location(item, op):
    check((item.root, item.address) == binding(op) and item.object_id == str(op.object_id)
          and item.project_id == str(op.request.project_id)
          and type(item.schema_version) is int and item.schema_version == 1, "package location")


def write_package(stage, snapshot, operation):
    import numpy as np

    _location(stage, operation)
    spec, stats = checked_documents(snapshot, operation)
    check(not stage.file(NAME).exists(), "sealed stage")
    p = snapshot.preview
    k = len(p.sample_ids)
    files = descriptions(k)
    check(not any(stage.file(name).exists() for name in files), "existing file")
    # The generic JSON writer appends a newline. Dataset v1 uses canonical bytes.
    for name, data in ((SPEC, spec), (STATS, stats)):
        with stage.file(name).open("xb") as stream:
            stream.write(data)
    stage.write(IDS, np.fromiter((i.number for i in p.sample_ids), dtype="<i8", count=k))
    hashes = np.empty((k, 32), dtype="|u1")
    for i, h in enumerate(p.sample_hashes):
        hashes[i] = np.frombuffer(bytes.fromhex(h), dtype="|u1")
    stage.write(HASHES, hashes)
    return files


def _header(path, expected, size):
    try:
        _check_header(path, expected, size)
    except Exception as exc:
        exc.add_note(str(path))
        raise


def _check_header(path, expected, size):
    import numpy as np

    with path.open("rb", buffering=0) as stream:
        version = np.lib.format.read_magic(stream)
        check(version in ((1, 0), (2, 0)), "NPY version")
        # Bound the declared length before NumPy reads the header itself.
        width = 2 if version == (1, 0) else 4
        start = stream.tell()
        raw = stream.read(width)
        length = int.from_bytes(raw, "little")
        check(len(raw) == width and 0 < length <= 10000
              and start + width + length + size == path.stat().st_size, "NPY length")
        stream.seek(start)
        reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                  else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = reader(stream)
        check(shape == expected.shape and all(type(n) is int for n in shape)
              and fortran is False and dtype.str == expected.dtype and not dtype.hasobject,
              "NPY header")
        check(stream.tell() + size == path.stat().st_size, "NPY length")


def read_package(stage, manifest, operation, *, indexed=False):
    _location(stage, operation)
    _location(manifest, operation)
    check(stage.file(NAME).read_bytes() == manifest.bytes(), "manifest bytes")
    if operation.prepared is not None:
        check(file_sha256(stage.file(NAME)) == operation.prepared.sha256, "manifest digest")
    if operation.manifest is not None:
        check(manifest == operation.manifest, "operation manifest")
    check({entry.path for entry in manifest.files} == {SPEC, STATS, IDS, HASHES}, "file set")
    for entry in manifest.files:
        path = stage.file(entry.path)
        check(path.stat().st_size == entry.size and file_sha256(path) == entry.sha256, entry.path)
    spec, stats = stage.file(SPEC).read_bytes(), stage.file(STATS).read_bytes()
    k = header_count(spec, operation)
    files = descriptions(k)
    check(files == {e.path: e.spec for e in manifest.files}, "file metadata")
    ids_spec, hashes_spec = (dict(files[name].arrays)["array"] for name in (IDS, HASHES))
    _header(stage.file(IDS), ids_spec, 8*k)
    _header(stage.file(HASHES), hashes_spec, 32*k)
    ids = read_npy(stage.file(IDS), spec=ids_spec)
    hashes = read_npy(stage.file(HASHES), spec=hashes_spec)
    snapshot = restore(spec, stats, tuple(ObjectId(ObjectType.SAMPLE, int(i)) for i in ids),
                       tuple(row.tobytes().hex() for row in hashes), operation)
    if indexed:
        from .index import DatasetIndex
        return snapshot, DatasetIndex(ids, hashes)
    return snapshot
