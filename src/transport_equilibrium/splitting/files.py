"""Only the five SPL payload files. Storage owns the manifest."""

from hashlib import sha256

from ..core.hashing import canonical_bytes
from ..storage import ArraySpec, FileSpec
from ..storage.manifest import NAME
from .hashes import header
from .snapshot import MAX_BYTES, binding, check, counts, document, restore

SPEC = "specification.json"
AUDIT = "audit.json"
ARRAYS = ("train.npy", "validation.npy", "test.npy")


def descriptions(sizes):
    files = {SPEC: FileSpec("specification", required=("preview", "sizes")),
             AUDIT: FileSpec("audit", required=("report", "array_hashes"))}
    for path, n in zip(ARRAYS, sizes, strict=True):
        files[path] = FileSpec(path[:-4], arrays={"array": ArraySpec("<i8", (n,))})
    return files


def _location(item, op):
    check((item.root, item.address) == binding(op) and item.object_id == str(op.object_id)
          and item.project_id == str(op.request.project_id) and type(item.schema_version) is int
          and item.schema_version == 1, "location")


def _wrapped(raw, op):
    return canonical_bytes(dict(document(raw), split_id=str(op.object_id), created_at=op.created_at))


def write_package(stage, snap, op):
    _location(stage, op)
    check(snap.publication_hash == op.request.content_hash, "request")
    check(not any(stage.file(NAME).parent.iterdir()), "nonempty stage")
    for name, raw in ((SPEC, snap.specification), (AUDIT, snap.audit)):
        with stage.file(name).open("xb") as out:
            out.write(_wrapped(raw, op))
    sizes = tuple(len(data)//8 for data in snap.arrays)
    for name, n, data in zip(ARRAYS, sizes, snap.arrays, strict=True):
        with stage.file(name).open("xb") as out:
            out.write(header(n))
            out.write(data)
    return descriptions(sizes)


def read_package(stage, manifest, op):
    _location(stage, op)
    _location(manifest, op)
    marker = stage.file(NAME)
    check({f.name for f in marker.parent.iterdir()} == {NAME, SPEC, AUDIT, *ARRAYS}, "file set")
    raw = manifest.bytes()
    check(marker.stat().st_size == len(raw) and marker.read_bytes() == raw, "manifest bytes")
    if op.prepared:
        check(sha256(raw).hexdigest() == op.prepared.sha256 and manifest == op.manifest, "manifest digest")
    entries = {entry.path: entry for entry in manifest.files}
    check(set(entries) == {SPEC, AUDIT, *ARRAYS} and len(entries) == len(manifest.files), "manifest files")
    check(sum(e.size for e in entries.values()) <= MAX_BYTES+1024, "package length")

    def read(name):
        path = stage.file(name)
        entry = entries[name]
        check(path.is_file() and path.stat().st_size == entry.size, name)
        with path.open("rb") as stream:
            data = stream.read(entry.size+1)
        check(len(data) == entry.size and sha256(data).hexdigest() == entry.sha256, name)
        return data

    def unwrap(name):
        obj = document(read(name))
        check(obj.pop("split_id") == str(op.object_id) and obj.pop("created_at") == op.created_at, name)
        return canonical_bytes(obj)

    spec = unwrap(SPEC)
    sizes = counts(document(spec))
    check(descriptions(sizes) == {name: e.spec for name, e in entries.items()}, "descriptions")
    arrays = []
    for path, n in zip(ARRAYS, sizes):
        check(entries[path].size == 128+8*n, "NPY size")
        data = read(path)
        check(data[:128] == header(n), "NPY header")
        arrays.append(data[128:])
    return restore(spec, unwrap(AUDIT), tuple(arrays), op)
