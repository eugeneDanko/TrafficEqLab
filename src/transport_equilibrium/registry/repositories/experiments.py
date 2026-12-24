"""Immutable plan index. Bind attempts to outputs only in the execution layer."""

from ...artifacts.documents import ensure, link
from ...core.hashing import canonical_bytes, content_hash
from ...core.identifiers import ObjectType as T
from . import evaluations, models, schemes, splits, datasets


def _rows(db, uid, pk, context):
    from ...splitting.publication import members

    spec, config, plan, parents = context
    parent_pk = None
    if parents["parent"]:
        _, parent_pk = link(db, uid, parents["parent"], T.EXPERIMENT)
        ensure(db.execute("SELECT 1 FROM experiments WHERE object_pk=?", (parent_pk,)).fetchone(),
               "Unregistered parent EXP")
    header = (pk, parent_pk, spec["study"], spec["question"], content_hash("experiment-specification", spec),
              content_hash("experiment-configuration", config), plan.plan_hash, 1)
    pinned = {}
    for node, (ref, evidence) in parents["ready"].items():
        if node in parents["models"]:
            op, key = link(db, uid, ref, T.MODEL)
            info, checked_source = evidence
            models.verify(db, uid, op, info.provenance, checked_source)
        else:
            _, key = link(db, uid, ref, T.EVALUATION)
            evaluations.verify(db, uid, key, evidence)
        pinned[node] = key
    registered = {}
    for node, (ref, descriptor) in parents["schemes"].items():
        op, key = link(db, uid, ref, T.SCHEME)
        ensure(schemes.read(db, uid, op.object_id) == (op, descriptor), "Changed SCH binding")
        registered[node] = key
    for node, (ref, ds_ref, source, stamp) in parents["sources"].items():
        op, key = link(db, uid, ref, T.SPLIT)
        ds_op, ds_pk = link(db, uid, ds_ref, T.DATASET)
        ds = source.dataset
        ensure(op == source.operation and ds_pk == ds._binding[2] and
               datasets.audit_stamp(db, ds_pk) == stamp, "Changed dataset binding")
        datasets.verify_index(db, ds_op, ds._values, ds.sample_ids)
        splits.verify_index(db, op, source.header, members(ds, source.preview))
        registered[node] = key
    runs, bindings = {}, []
    for b in plan.bindings:
        r = b.run
        row = (pk, r.run_hash, r.condition_hash, registered[b.load_id], registered[b.inspect_id],
               str(r.model_seed), str(r.shuffle_seed))
        ensure(runs.setdefault(r.run_hash, row) == row, "Different runs with one hash")
        bindings.append((pk, b.case_index, b.repetition_index, r.run_hash, canonical_bytes(r.to_dict()["group_path"]).decode(),
                         b.load_id, b.inspect_id, b.prepare_id, b.train_id, b.evaluate_id,
                         pinned.get(b.train_id), pinned.get(b.evaluate_id)))
    return header, sorted(runs.values()), bindings


def verify(db, uid, pk, context, *, insert=False):
    header, runs, bindings = _rows(db, uid, pk, context)
    if insert:
        db.execute("INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?)", header)
        db.executemany("INSERT INTO experiment_runs VALUES (?,?,?,?,?,?,?)", runs)
        db.executemany("INSERT INTO experiment_bindings VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", bindings)
    ensure(db.execute("SELECT * FROM experiments WHERE object_pk=?", (pk,)).fetchone() == header,
           "Changed EXP header")
    for query, rows in (("SELECT * FROM experiment_runs WHERE experiment_pk=? ORDER BY run_hash", runs),
                        ("SELECT * FROM experiment_bindings WHERE experiment_pk=? ORDER BY case_index,repetition_index",
                         bindings)):
        actual = db.execute(query, (pk,))
        ensure(all(a == b for a, b in zip(actual, rows, strict=True)), "Changed run or binding")
