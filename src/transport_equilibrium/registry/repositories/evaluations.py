"""Check MDL and SPL parents and record an EVL in the coordinator transaction."""

from ...core.identifiers import ObjectType as T
from . import models


def row(db, uid, pk, checked):
    from ...artifacts.documents import link

    spec, info, source = checked
    mdl, model_pk = link(db, uid, info.reference, T.MODEL)
    _, split_pk = link(db, uid, source[0], T.SPLIT)
    models.verify(db, uid, mdl, info.provenance, source[1])
    return (pk, model_pk, split_pk, spec["parameters"]["evaluation"]["partition"],
            spec["evaluation_key"], spec["result_hash"], 1, 0)


def verify(db, uid, pk, checked):
    expected = row(db, uid, pk, checked)
    models.check(db.execute("SELECT * FROM evaluations WHERE object_pk=?", (pk,)).fetchone() == expected,
                 "changed evaluation registration")


def register(db, uid, pk, checked, record, manifest, attach):
    db.execute("INSERT INTO evaluations VALUES (?,?,?,?,?,?,?,?)", row(db, uid, pk, checked))
    if attach is not None:
        attach(db, record, manifest)
    verify(db, uid, pk, checked)
