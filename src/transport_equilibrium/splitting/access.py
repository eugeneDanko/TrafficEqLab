"""Read-only SPL opening and bounded checks of sparse source positions."""

from dataclasses import dataclass

from ..core.exceptions import IdentifierError
from ..core.identifiers import ObjectId, ObjectType as T
from ..datasets.access import _registered, selected
from ..registry.exceptions import ObjectNotFoundError, ObjectUnavailableError
from ..registry.repositories import datasets, publications, splits as sql
from .identity import metadata_hash
from .publication import _result, confirm_source, final, members, values, verified
from .snapshot import check
from .specification import PARTS
from .split import Split
from .view import DatasetView


def _operation(db, uid, oid):
    op = publications.load(db, uid, oid=oid)
    if op is None:
        raise ObjectNotFoundError("split", str(oid))
    if op.phase != "Registered" or op.status != "available":
        raise ObjectUnavailableError("split", f"{oid}: {op.phase}, {op.status}")
    return op


@dataclass(frozen=True, slots=True)
class _Source:
    operation: object
    dataset: object
    preview: object
    header: tuple
    fingerprints: tuple
    registration: object

    def _check(self, expected):
        ds = self.dataset
        with sql.session(ds._project) as (db, _, info):
            check(info.project_id == ds.project_id and
                  _operation(db, info.project_id, self.operation.object_id) == self.operation, "view binding")
            pk = sql.verify_header(db, self.operation, self.header)
            op, key = _registered(db, info.project_id, ds.dataset_id)
            check(key == ds._binding, "view dataset binding")
            datasets.verify_header(db, op, ds._values)
            sql.verify_batch(db, pk, expected)
            datasets.verify_members(db, key[2], (ds.sample_ids[row[2]] for row in expected))

    def read(self, view, start, size, *, metadata):
        return self.read_selected(view, range(start, min(start+size, len(view))), metadata=metadata)

    def read_selected(self, view, indices, *, metadata):
        ds = self.dataset
        positions = tuple(view.positions[j] for j in indices)
        ids = tuple(view.sample_ids[j] for j in indices)
        expected = []
        for j, i, oid in zip(indices, positions, ids, strict=True):
            check(ds.sample_ids[i] == oid, "view sample")
            expected.append((ds._binding[2], oid.number, i, self.preview.labels[i].number, view.partition, j))
        # SQL compares in SMP order. Keep the requested order for physical reads.
        expected.sort(key=lambda row: row[1])
        self._check(expected)
        result = None
        if not metadata:
            from ..datasets.reader import read_positions
            result = read_positions(ds, positions)
            check(tuple(row.sample_id for row in result) == ids, "view result order")
        rows, _ = selected(ds, {oid: ds.sample_hashes[i] for i, oid in zip(positions, ids)})
        for i, oid in zip(positions, ids):
            check(metadata_hash(rows[oid]) == self.fingerprints[i], "view metadata")
        self._check(expected)
        return tuple(rows[oid] for oid in ids) if metadata else result


def load(project, split_id):
    if type(split_id) is str:
        split_id = ObjectId.parse(split_id, expected_type=T.SPLIT)
    elif type(split_id) is not ObjectId:
        raise TypeError("Expected a canonical SPL ID")
    elif split_id.object_type is not T.SPLIT:
        raise IdentifierError("Expected SPL")
    with sql.session(project) as (db, _, info):
        op = _operation(db, info.project_id, split_id)
    snap = final(project, op)
    v = snap.preview
    hashes = []
    ds, stamp, audit = verified(project, snap, hashes)
    header = values(ds._binding[2], snap, audit)
    with sql.session(project) as (db, _, info):
        check(_operation(db, info.project_id, split_id) == op, "changed SPL")
        confirm_source(db, ds, stamp)
        sql.verify_index(db, op, header, members(ds, v))
    registration = _result(op, snap, audit, True)
    source = _Source(op, ds, v, header, tuple(hashes), registration)
    positions = {p: [] for p in PARTS}
    for i, label in enumerate(v.labels):
        positions[v.assignments[label]].append(i)
    views = [DatasetView(source, p, tuple(positions[p])) for p in PARTS]
    return Split(registration, v, audit, *views)
