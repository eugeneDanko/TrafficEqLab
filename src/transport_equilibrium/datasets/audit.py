"""Read-only Dataset audits. Registry snapshots never span filesystem I/O."""

from pathlib import PurePosixPath

from ..core.exceptions import HashingError, IdentifierError, ProjectPathError
from ..core.identifiers import ObjectId, ObjectType
from ..registry.exceptions import (ObjectNotFoundError, ObjectUnavailableError, RegistryIntegrityError,
                                   ReservationNotFoundError)
from ..registry.repositories import datasets as sql
from ..storage import CorruptPackage
from ..storage.filesystem import address
from ..storage.formats.json import decode
from ..storage.manifest import NAME
from . import access, files, snapshot
from .audit_issues import Report
from .audit_sources import logical
from .publication import _values

INVALID = (ValueError, TypeError, KeyError, IndexError, OverflowError, IdentifierError, HashingError)
REGISTRATION = (RegistryIntegrityError, ReservationNotFoundError, ProjectPathError, CorruptPackage,
                IdentifierError, ValueError)


def _registration(db, uid, report):
    op, key = access._registered(db, uid, report.oid)
    header = sql.dataset_header(db, key[2])
    if not header:
        raise CorruptPackage("Missing dataset header")
    k = header[6]
    if type(k) is not int or k < 1:
        raise CorruptPackage("Invalid sample count")
    return op, key, header


def _file(report, store, folder, entry, spec, k):
    name = entry.path
    relative = f"{folder}/{name}"
    try:
        path = store.resolve("data", relative)
        if not path.is_file():
            raise FileNotFoundError
        size = path.stat().st_size
        if size != entry.size:
            report.add("files", "FILE_SIZE_MISMATCH", "Incorrect file length", path=relative,
                       expected=entry.size, actual=size)
            return
        if spec.arrays:
            expected = dict(spec.arrays)["array"]
            try:
                files._header(path, expected, k * (8 if name == files.IDS else 32))
            except (ValueError, EOFError, TypeError, OverflowError, SyntaxError):
                report.add("files", "INDEX_INVALID", "Invalid NPY header or length", path=relative)
                return
        if report.level == "quick":
            return
        digest = files.file_sha256(path)
        if digest != entry.sha256:
            report.add("hashes", "FILE_HASH_MISMATCH", "Incorrect SHA-256", path=relative,
                       expected=entry.sha256, actual=digest)
            return
        if spec.arrays:
            try:
                array = files.read_npy(path, spec=expected)
            except (ValueError, TypeError, EOFError, OverflowError):
                report.add("files", "INDEX_INVALID", "Unreadable NPY data", path=relative)
                return
            if name == files.HASHES:
                return tuple(row.tobytes().hex() for row in array)
            return _numbers(report, array, relative)
        raw = path.read_bytes()
        try:
            doc = decode(raw)
            if name == files.SPEC:
                snapshot._keys(doc, snapshot.HEADER)
                snapshot._spec(doc["name"], doc["description"], doc["selection_spec"], 0)
            else:
                snapshot._keys(doc, ("report", "statistics"))
                snapshot._keys(doc["report"], snapshot.REPORT)
                snapshot._keys(doc["statistics"], snapshot.DatasetStatistics.__dataclass_fields__)
                for key in snapshot.DISTRIBUTIONS.values():
                    snapshot.check(type(doc["statistics"][key]) is dict, key)
                snapshot.check(type(doc["report"]["excluded"]) is dict, "excluded")
            if snapshot.canonical_bytes(doc) != raw:
                raise ValueError("Noncanonical JSON")
        except INVALID + (RecursionError,):
            report.add("files", "DOCUMENT_INVALID", "Invalid Dataset document", path=relative)
            return
        return raw
    except FileNotFoundError:
        report.add("files", "FILE_MISSING", "Missing Dataset file", path=relative)
    except (OSError, ProjectPathError, HashingError):
        report.add("files", "FILE_UNAVAILABLE", "Cannot safely read Dataset file", path=relative)


def _numbers(report, array, path):
    ids, seen, duplicates = [], set(), set()
    order = False
    for value in array:
        number = int(value)
        if number <= 0:
            report.add("files", "INDEX_INVALID", "Nonpositive SMP number", path=path)
            return
        sid = ObjectId(ObjectType.SAMPLE, number)
        if number in seen and number not in duplicates:
            report.add("membership", "DUPLICATE_MEMBER", "Repeated SMP in index", sid, path=path)
            duplicates.add(number)
        if ids and number < ids[-1].number and not order:
            report.add("membership", "MEMBERSHIP_ORDER_MISMATCH", "Unordered SMP index", sid, path=path)
            order = True
        ids.append(sid)
        seen.add(number)
    if not duplicates and not order:
        return tuple(ids)


def _restore(report, op, data):
    raw, stats = data[files.SPEC], data[files.STATS]
    ids, hashes = data[files.IDS], data[files.HASHES]
    header = decode(raw)
    if header["publication_hash"] != op.request.content_hash:
        report.add("hashes", "DATASET_HASH_MISMATCH", "Publication hash differs from registration")
        return
    try:
        preview = snapshot.decoded_preview(raw, stats, ids, hashes, op)
    except INVALID:
        report.add("files", "DOCUMENT_INVALID", "Invalid document fields or binding")
        return
    try:
        snapshot._statistics(preview.statistics, preview.spec, hashes)
    except snapshot.SelectionMismatch:
        report.add("statistics", "SELECTION_MISMATCH", "Statistics contradict filters or deduplication")
        return
    except INVALID:
        report.add("statistics", "STATISTICS_MISMATCH", "Inconsistent aggregate values")
        return
    try:
        snapshot._report(preview, len(ids))
    except INVALID:
        report.add("statistics", "SELECTION_MISMATCH", "Inconsistent selection report or quotas")
        return
    try:
        snap = snapshot.make_snapshot(preview, project_id=op.request.project_id)
    except INVALID:
        report.add("files", "DOCUMENT_INVALID", "Invalid Dataset snapshot")
        return
    keys = ("specification_hash", "membership_hash", "dataset_hash", "publication_hash")
    if any(header[k] != getattr(snap, k) for k in keys):
        report.add("hashes", "DATASET_HASH_MISMATCH", "Logical Dataset fingerprints differ")
        return
    if snapshot.documents(snap, op) != (raw, stats):
        report.add("files", "DOCUMENT_INVALID", "Noncanonical Dataset documents")
        return
    report.dataset_hash, report.publication_hash = snap.dataset_hash, snap.publication_hash
    report.passed("hashes")
    return snap


def _package(project, report, op, header):
    store = project.storage
    m = op.manifest
    folder = str(PurePosixPath(m.address).parent)
    k = header[6]
    specs = files.descriptions(k)
    if {entry.path: entry.spec for entry in m.files} != specs:
        report.add("manifest", "MANIFEST_INVALID", "Registered file descriptions disagree with dataset header")
        return
    report.k = k
    try:
        disk = store.read_manifest(m.root, m.address, expected_sha256=op.prepared.sha256)
        if disk != m:
            raise CorruptPackage("Changed manifest")
    except (OSError, ValueError, CorruptPackage, ProjectPathError, IdentifierError):
        report.add("manifest", "MANIFEST_INVALID", "Manifest missing or invalid", path=m.address)
        return
    report.passed("manifest")
    try:
        for path in store.resolve(m.root, folder).iterdir():
            if path.name != NAME and path.name not in specs:
                try:
                    relative = address(f"{folder}/{path.name}")
                except ProjectPathError:
                    relative = folder
                report.add("files", "UNEXPECTED_FILE", "Unexpected Dataset entry", path=relative)
    except (OSError, ProjectPathError):
        report.add("files", "FILE_UNAVAILABLE", "Cannot enumerate Dataset directory", path=folder)
        return
    data = {e.path: _file(report, store, folder, e, specs[e.path], k) for e in m.files}
    if all(value is not None for value in data.values()):
        snap = _restore(report, op, data)
    else:
        snap = None
    # A rejected digest prevents the remaining document or array checks.
    if report.level == "quick" or all(v is not None for v in data.values()):
        report.passed("files")
    return snap


class _Watch:
    """Compare file identities around reads, independently of content hashes."""

    def __init__(self, store):
        self.store = store
        self.entries = {}

    def _stat(self, root, address):
        try:
            s = self.store.resolve(root, address).stat()
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns
        except (OSError, ProjectPathError) as exc:
            return type(exc)

    def track(self, op, stage):
        m = op.manifest
        base = PurePosixPath(m.address).parent
        names = [m.address, *(str(base / entry.path) for entry in m.files)]
        self.entries[op.object_id] = (stage, m.root, {n: self._stat(m.root, n) for n in names})

    def check(self, report):
        for oid, (stage, root, before) in self.entries.items():
            for name, value in before.items():
                if self._stat(root, name) != value:
                    report.add(stage, "SOURCE_CHANGED_DURING_AUDIT", "Source changed during read", oid, path=name)
                    if oid == report.oid:
                        report.dataset_hash = report.publication_hash = None
                    break


def _same_registration(db, uid, report, initial):
    try:
        return initial == _registration(db, uid, report)
    except REGISTRATION + (ObjectNotFoundError, ObjectUnavailableError):
        return False


def audit(project, oid, level, limit):
    oid = access.dataset_id(oid)
    if type(level) is not str or level not in ("quick", "standard", "full"):
        raise ValueError("Unknown Dataset audit level")
    if type(limit) is not int:
        raise TypeError("max_issues must be an integer")
    if limit <= 0:
        raise ValueError("max_issues must be positive")
    report = Report(oid, level, limit)
    initial = None
    with sql.session(project) as (db, _, info):
        uid = info.project_id
        try:
            initial = _registration(db, uid, report)
        except ObjectNotFoundError:
            report.add("registration", "DATASET_NOT_FOUND", "Unknown Dataset")
        except ObjectUnavailableError:
            report.add("registration", "DATASET_UNAVAILABLE", "Dataset is not available")
        except REGISTRATION:
            report.add("registration", "REGISTRATION_MISMATCH", "Invalid Dataset registration")
        if initial:
            op, key, header = initial
            if level != "quick":
                stamp = sql.audit_stamp(db, key[2])
    if initial is None:
        return report.finish(uid)
    report.passed("registration")
    plan = None
    if level == "full":
        watch = _Watch(project.storage)
        if {e.path: e.spec for e in op.manifest.files} == files.descriptions(header[6]):
            watch.track(op, "files")
    snap = _package(project, report, op, header)
    with sql.session(project) as (db, _, current):
        same = uid == current.project_id and _same_registration(db, uid, report, initial)
        if not same:
            report.add("registration", "SOURCE_CHANGED_DURING_AUDIT", "Dataset registration changed")
            report.dataset_hash = report.publication_hash = None
        elif level != "quick":
            current_stamp = sql.audit_stamp(db, key[2])
            if stamp != current_stamp:
                report.add("dependencies", "SOURCE_CHANGED_DURING_AUDIT", "Dataset links changed")
            if snap is not None:
                if _values(snap) != header:
                    report.add("registration", "REGISTRATION_MISMATCH", "Dataset header differs from the package")
                candidate = logical(db, report, key[2], snap.preview)
                if report.status["registration"] == "passed":
                    plan = candidate
    if level == "full":
        if plan is not None:
            from .audit_physical import physical
            physical(project, report, plan, watch)
        watch.check(report)
        if plan is not None:
            with sql.session(project) as (db, _, final):
                if uid != final.project_id or not _same_registration(db, uid, report, initial):
                    report.add("registration", "SOURCE_CHANGED_DURING_AUDIT", "Registration changed during scan")
                    report.dataset_hash = report.publication_hash = None
                elif current_stamp != sql.audit_stamp(db, key[2]) and stamp == current_stamp:
                    report.add("dependencies", "SOURCE_CHANGED_DURING_AUDIT", "Links changed during scan")
    return report.finish(uid)
