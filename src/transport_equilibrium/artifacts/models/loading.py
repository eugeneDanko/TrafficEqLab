"""Check exact files, selected state and source bindings before returning a Predictor."""

from dataclasses import dataclass
from uuid import UUID

from ...core.identifiers import ObjectId, ObjectType as T
from ...pipelines.bundle import MAX_DESCRIPTION, load_model
from ...pipelines.inference import encode
from ...registry.repositories import models as sql, publications
from ...storage import FileSpec
from ...storage.formats.json import decode, encode as json_bytes
from ...storage.manifest import NAME
from ...training.identity import fingerprints
from ..references import PublicationRef, capture_reference, verify_reference
from ..schemes import describe_scheme
from .provenance import describe, descriptor, digest, require

SPECS = {
    "provenance.json": FileSpec("model-provenance", ("training_id", "model_hash", "scheme", "split")),
    "bundle/model.json": FileSpec("model-description", ("weights_sha256", "layout", "architecture")),
    "bundle/weights.f64": FileSpec("model-weights-f64"),
    "bundle/model.sha256": FileSpec("model-sha256"),
}


@dataclass(frozen=True, slots=True)
class ModelInfo:
    reference: PublicationRef
    _provenance: bytes
    _description: bytes

    @property
    def provenance(self):
        return decode(self._provenance)

    @property
    def history(self):
        return decode(self._description)["history"]

    @property
    def model_id(self):
        return ObjectId.parse(self.reference.object_id, expected_type=T.MODEL)

    @property
    def training_id(self):
        return UUID(self.provenance["training_id"])

    @property
    def model_hash(self):
        return self.provenance["model_hash"]

    @property
    def computation_key(self):
        return self.provenance["computation_key"]

    @property
    def best_epoch(self):
        return self.provenance["epoch"]


def request(doc):
    return publications.PublicationRequest(UUID(doc["split"]["project_id"]), doc["request_key"],
                                           T.MODEL, digest(doc))


def document(root):
    path = root/"provenance.json"
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= MAX_DESCRIPTION,
            "provenance size or path")
    data = path.read_bytes()
    doc = decode(data)
    require(json_bytes(doc) == data, "noncanonical provenance")
    return doc


def work_request(doc):
    req = request(doc)
    return dict(version=1, training_id=doc["training_id"], role=doc["role"], project_id=str(req.project_id),
                request_key=req.request_key, content_hash=req.content_hash, model_hash=doc["model_hash"],
                weights_sha256=doc["weights_sha256"])


def bundle(root, doc, manifest=None):
    names = {"bundle", "provenance.json"}
    if manifest is not None:
        names.add(NAME)
        require({f.path: f.spec for f in manifest.files} == SPECS and
                (root/NAME).read_bytes() == manifest.bytes(), "manifest")
    else:
        names.add("request.json")
        marker = root/"request.json"
        expected = json_bytes(work_request(doc))
        require(not marker.is_symlink() and marker.is_file() and marker.stat().st_size == len(expected)
                and marker.read_bytes() == expected, "working request changed")
    require(not root.is_symlink() and not root.is_junction() and {f.name for f in root.iterdir()} == names,
            "package files")
    require(encode(document(root)) == encode(doc), "different expected request")
    predictor = load_model(root/"bundle", expected_hash=doc["model_hash"])
    require(predictor.metadata["weights_sha256"] == doc["weights_sha256"], "weights digest")
    return predictor


def sources(project, doc, predictor):
    meta = predictor.metadata
    spl = verify_reference(project, PublicationRef.from_dict(doc["split"]), expected_type=T.SPLIT)
    with sql.session(project) as (db, _, info):
        stamp = sql.source_stamp(db, info.project_id, spl)
    split = project.splits.load(spl.object_id)
    source = split.registration.to_dict()
    source.pop("reused")
    require(encode(meta["source"]) == encode(source) and spl.manifest_sha256 == source["manifest_sha256"],
            "SPL registration")
    require(all(line["train"]["count"] == len(split.train) and line["val"]["count"] == len(split.val)
                for line in meta["history"]), "history coverage")
    scheme = project.schemes.load(PublicationRef.from_dict(doc["scheme"]))
    require(describe_scheme(scheme.architecture, scheme.scheme) == descriptor(meta), "different SCH")
    receipt = dict(training_id=doc["training_id"], model_hash=predictor.model_hash,
                   completed_at=doc["completed_at"], seconds=doc["seconds"], fingerprints=fingerprints(split))
    actual = describe(meta, receipt, scheme.reference, spl, doc["origin"])
    require(encode(actual) == encode(doc), "provenance or computation key")
    return split.train._source, stamp


def checked(project, model_id, *, with_source=False):
    ref = (verify_reference(project, model_id, expected_type=T.MODEL)
           if type(model_id) is PublicationRef else capture_reference(project, model_id, expected_type=T.MODEL))
    oid = ObjectId.parse(ref.object_id, expected_type=T.MODEL)
    with sql.session(project) as (db, _, info):
        op = publications.load(db, info.project_id, oid=oid)
        require(op and op.handler == sql.HANDLER and op.phase == "Registered" and op.status == "available"
                and op.prepared.sha256 == ref.manifest_sha256 and str(info.project_id) == ref.project_id,
                "MDL registration")
    root = project.storage.resolve(op.prepared.root, op.prepared.address).parent
    doc = document(root)
    require(op.request == request(doc) and ref.content_hash == digest(doc), "publication hash")
    predictor = bundle(root, doc, op.manifest)
    source = sources(project, doc, predictor)
    with sql.session(project) as (db, _, info):
        require(publications.load(db, info.project_id, oid=oid) == op, "registration changed")
        sql.verify(db, info.project_id, op, doc, source)
    result = predictor, ModelInfo(ref, encode(doc), predictor._description)
    return (*result, source) if with_source else result
