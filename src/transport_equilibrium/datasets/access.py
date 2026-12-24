"""Strictly read-only access to registered datasets. No repair or status updates."""

from contextlib import closing, contextmanager

from ..core.exceptions import IdentifierError
from ..core.identifiers import ObjectId, ObjectType
from ..generation.series import verification
from ..generation.series.catalog import candidates
from ..registry.exceptions import ObjectNotFoundError, ObjectUnavailableError
from ..registry.repositories import datasets as sql, publications
from ..storage import CorruptPackage
from . import validation
from .dataset import Dataset
from .publication import _final, _values
from .records import DatasetMetadata, DatasetReport
from .snapshot import REPORT, binding


@contextmanager
def _context(oid, stage):
    try:
        yield
    except Exception as exc:
        exc.add_note(f"{oid}: {stage}")
        raise


def _registered(db, uid, oid):
    op = publications.load(db, uid, oid=oid)
    if op is None:
        raise ObjectNotFoundError("dataset", str(oid))
    if op.phase != "Registered" or op.status != "available":
        raise ObjectUnavailableError("dataset", f"{oid}: {op.phase}, {op.status}")
    binding(op)
    pid, pk = sql.identity(db, op)
    sql.check_registration(db, pid, pk)
    return op, (uid, pid, pk, op.reservation_id, op.created_at, op.request.request_key,
                op.request.content_hash, op.prepared.sha256)


def _check(project, op, key, snap, values):
    with sql.session(project) as (db, _, info):
        if _registered(db, info.project_id, op.object_id) != (op, key):
            raise CorruptPackage(f"{op.object_id}: changed registration")
        sql.verify_index(db, op, values, snap.preview.sample_ids)
        return validation.metadata(db, snap.preview)


def dataset_id(oid):
    if type(oid) is str:
        oid = ObjectId.parse(oid, expected_type=ObjectType.DATASET)
    elif not isinstance(oid, ObjectId):
        raise TypeError("Expected a DS string or ObjectId")
    elif oid.object_type is not ObjectType.DATASET:
        raise IdentifierError("Expected DS")
    return oid


def load(project, oid, verify):
    if type(verify) is not str or verify not in ("standard", "full"):
        raise ValueError("verify must be standard or full")
    oid = dataset_id(oid)
    with _context(oid, "registration"), sql.session(project) as (db, _, info):
        op, key = _registered(db, info.project_id, oid)
    with _context(oid, f"package {op.manifest.address}"):
        snap, index = _final(project, op, indexed=True)
        values = _values(snap)
    with _context(oid, "membership and sources"):
        evidence = _check(project, op, key, snap, values)
    if verify == "full":
        with _context(oid, "physical dependencies"):
            verification.verify(project, evidence)
        with _context(oid, "final registry check"):
            if _check(project, op, key, snap, values) != evidence:
                raise CorruptPackage(f"{oid}: changed source evidence")
    p = snap.preview
    report = DatasetReport(**{k: getattr(p, k) for k in REPORT})
    return Dataset(oid, p.project_id, op.created_at, p.spec, p.selection_version, p.statistics,
                   report, snap.specification_hash, snap.membership_hash, snap.dataset_hash,
                   snap.publication_hash, index, project, key, values)


def _batch(ds, start, stop):
    ids = ds.sample_ids[start:stop]
    expected = dict(zip(ids, ds.sample_hashes[start:stop], strict=True))
    result, _ = selected(ds, expected)
    return tuple(result[i] for i in ids)


def selected(ds, expected):
    """Check the requested IDs and return their evidence from a single snapshot."""
    ids = tuple(expected)
    with sql.session(ds._project) as (db, _, info):
        op, key = _registered(db, info.project_id, ds.dataset_id)
        if key != ds._binding:
            raise CorruptPackage(f"{ds.dataset_id}: changed registration")
        pk = sql.verify_header(db, op, ds._values)
        sql.verify_members(db, pk, ids)
        result = {}
        with closing(candidates(db, str(info.project_id), None, ids, len(ids))) as rows:
            for r, n, e in rows:
                if r.sample_id in result or expected.get(r.sample_id) != r.sample_hash:
                    raise CorruptPackage(f"Unexpected or changed {r.sample_id}")
                result[r.sample_id] = DatasetMetadata(r, n, e)
        if result.keys() != expected.keys():
            raise CorruptPackage(f"Missing {next(i for i in ids if i not in result)}")
        # The full BLK membership digest was checked on open. Do not fetch sibling rows here.
        evidence = validation.evidence_for(db, ds.project_id, {i: row.record for i, row in result.items()},
                                           whole_blocks=False)
    return result, evidence


def iterate(ds, size):
    for start in range(0, len(ds), size):
        stop = min(start + size, len(ds))
        with _context(ds.dataset_id, f"metadata [{start}:{stop}]"):
            rows = _batch(ds, start, stop)
        yield from rows
        del rows
