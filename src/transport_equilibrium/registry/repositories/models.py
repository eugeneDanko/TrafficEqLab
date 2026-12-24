"""Atomic Training + MDL registration and the corresponding exact read checks."""

from ...core.hashing import canonical_bytes, content_hash
from ...core.identifiers import ObjectId, ObjectType as T
from ...storage import CorruptPackage
from . import datasets, identifiers, publications, schemes, splits

HANDLER = "register:model-v1:check"


def session(project):
    return identifiers._session(project.registry.path, minimum_version=10, phase="model")


def publication_session(project):
    return identifiers._session(project.registry.path, minimum_version=10, phase="model_publication")


def check(ok, reason):
    if not ok:
        raise CorruptPackage("MDL registration: " + reason)


def _json(value):
    return canonical_bytes(value).decode()


def source_stamp(db, uid, ref):
    oid = ObjectId.parse(ref.object_id, expected_type=T.SPLIT)
    op = publications.load(db, uid, oid=oid)
    check(op and str(uid) == ref.project_id and op.prepared and op.prepared.sha256 == ref.manifest_sha256,
          "changed split")
    row = db.execute("""SELECT s.dataset_pk FROM splits s JOIN publications p USING(object_pk)
                        WHERE p.request_key=?""", (op.request.request_key,)).fetchone()
    check(row, "missing split")
    return datasets.audit_stamp(db, row[0])


def source_keys(db, uid, doc, checked_source):
    source, stamp = checked_source

    def parent(name, kind):
        ref = doc[name]
        oid = ObjectId.parse(ref["object_id"], expected_type=kind)
        op = publications.load(db, uid, oid=oid)
        check(op and op.phase == "Registered" and op.status == "available"
              and str(uid) == ref["project_id"] and op.request.content_hash == ref["content_hash"]
              and op.prepared.sha256 == ref["manifest_sha256"]
              and all(getattr(op.request, field) == ref[field] for field in
                      ("schema_version", "hash_protocol_version", "content_version")), name)
        row = db.execute("SELECT object_pk FROM publications WHERE request_key=?",
                         (op.request.request_key,)).fetchone()
        return row[0], op

    scheme_pk, sch = parent("scheme", T.SCHEME)
    split_pk, spl = parent("split", T.SPLIT)
    _, descriptor = schemes.read(db, uid, sch.object_id)
    check(descriptor.scheme_hash == doc["scheme"]["content_hash"] and source.operation == spl,
          "changed parent")
    from ...splitting.publication import members
    ds = source.dataset
    ds_op = publications.load(db, uid, oid=ds.dataset_id)
    check(ds_op and ds_op.status == "available" and ds_op.request.content_hash == ds.publication_hash
          and ds_op.prepared.sha256 == ds._binding[-1], "changed dataset")
    check(datasets.audit_stamp(db, ds._binding[2]) == stamp, "changed sample metadata")
    datasets.verify_index(db, ds_op, ds._values, ds.sample_ids)
    splits.verify_index(db, spl, source.header, members(ds, source.preview))
    return scheme_pk, split_pk


def values(db, uid, op, doc, source):
    check(op and op.phase == "Registered" and op.status == "available" and op.handler == HANDLER
          and op.object_id.object_type is T.MODEL and op.request.request_key == doc["request_key"],
          "operation")
    pk, = db.execute("SELECT object_pk FROM publications WHERE request_key=?", (doc["request_key"],)).fetchone()
    params = doc["inputs"]
    config = params["training"]
    row = (doc["training_id"], *source_keys(db, uid, doc, source), params["train"], params["val"],
           content_hash("model-representation", params["representation"], version=1), doc["computation_key"],
           params["model_seed"], params["shuffle_seed"], _json(config), config["epochs"], doc["epoch"],
           doc["best_val_mae_smp"], doc["completed_at"], doc["seconds"], _json(doc["environment"]),
           doc["origin"]["kind"], _json(doc))
    model = (pk, doc["training_id"], doc["model_hash"], doc["weights_sha256"], doc["role"],
             doc["epoch"], doc["bundle_version"])
    return row, model


def verify(db, uid, op, doc, source):
    row, model = values(db, uid, op, doc, source)
    check(db.execute("SELECT * FROM trainings WHERE training_id=?", (row[0],)).fetchone() == row,
          "changed training")
    check(db.execute("SELECT * FROM models WHERE object_pk=?", (model[0],)).fetchone() == model,
          "changed model")


def register(db, record, manifest, request, doc, source, attach):
    uid = request.project_id
    op = publications.load(db, uid, oid=record.object_id)
    check(op and op.request == request and op.manifest == manifest, "changed request")
    row, model = values(db, uid, op, doc, source)
    db.execute("INSERT INTO trainings VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
    db.execute("INSERT INTO models VALUES (?,?,?,?,?,?,?)", model)
    if attach is not None:
        attach(db, record, manifest)
    check(publications.load(db, uid, oid=record.object_id) == op, "changed MDL after attachment")
    verify(db, uid, op, doc, source)
