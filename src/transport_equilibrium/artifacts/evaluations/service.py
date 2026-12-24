"""Evaluate a pinned model, then explicitly publish the bound report."""

from dataclasses import dataclass
from uuid import UUID

from ...core.hashing import canonical_bytes, content_hash
from ...core.identifiers import ObjectId, ObjectType as T
from ...evaluation import EvaluationReport, evaluate
from ...experiments.identity import evaluation_hash
from ...pipelines.inference import encode
from ...registry.repositories import evaluations as sql
from ...storage.formats.json import decode
from ..documents import Documents, ensure, link
from ..references import PublicationRef
from .validation import bind, options, validate, validate_report


@dataclass(frozen=True, slots=True, init=False)
class BoundEvaluation:
    _bytes: bytes
    _seal: str

    @property
    def specification(self):
        return decode(self._bytes)["specification"]

    @property
    def report(self):
        return EvaluationReport(encode(decode(self._bytes)["evaluation"]))

    @property
    def result_hash(self):
        return self.specification["result_hash"]

    @property
    def evaluation_key(self):
        return self.specification["evaluation_key"]


def _bound(docs):
    item = object.__new__(BoundEvaluation)
    object.__setattr__(item, "_bytes", canonical_bytes(docs))
    object.__setattr__(item, "_seal", content_hash("evaluation-binding", docs))
    return item


@dataclass(frozen=True, slots=True)
class EvaluationPublication:
    evaluation_id: ObjectId
    reference: PublicationRef
    evaluation_key: str
    result_hash: str
    reused: bool


@dataclass(frozen=True, slots=True)
class LoadedEvaluation:
    evaluation_id: ObjectId
    reference: PublicationRef
    bound: BoundEvaluation

    @property
    def specification(self):
        return self.bound.specification

    @property
    def report(self):
        return self.bound.report

    @property
    def result_hash(self):
        return self.bound.result_hash

    @property
    def evaluation_key(self):
        return self.bound.evaluation_key


def _store(project):
    return Documents(project, T.EVALUATION, "evaluation", 11, dict(
        specification=("format_version", "model", "split", "parameters", "sample_ids", "result_hash"),
        evaluation=("version", "model_hash", "summary", "samples", "seconds")))


def checked(project, value, *, permit=None):
    store = _store(project)
    if permit is None:
        # Deny even the package read on public paths. validate() also checks the actual document.
        label = value.object_id if type(value) is PublicationRef else value
        oid = ObjectId.parse(str(label) if type(label) is ObjectId else label, expected_type=T.EVALUATION)
        with store.session() as (db, _, _):
            row = db.execute("""SELECT partition FROM evaluations JOIN objects USING(object_pk)
                                WHERE object_type='EVL' AND object_number=?""", (oid.number,)).fetchone()
            ensure(row != ("test",), "Test EVL requires its selection decision")
    ref, op, pk, docs = store.snapshot(value)
    context = validate(project, docs, permit=permit)
    with store.session() as (db, _, info):
        ensure(link(db, info.project_id, ref, T.EVALUATION) == (op, pk), "Changed EVL")
        sql.verify(db, info.project_id, pk, context)
    return LoadedEvaluation(op.object_id, ref, _bound(docs)), context


def publish(project, result, *, request_key=None, attach=None, permit=None):
    if type(result) is not BoundEvaluation:
        raise TypeError("Use project.evaluations.evaluate with a published MDL")
    docs = decode(result._bytes)
    ensure(result._seal == content_hash("evaluation-binding", docs), "Changed bound evaluation")
    spec = docs["specification"]
    uid = UUID(spec["model"]["project_id"])
    key = "evaluation-v1:"+result._seal if request_key is None else request_key

    def register(db, pk, context, record, manifest):
        sql.register(db, uid, pk, context, record, manifest, attach)

    store = _store(project)
    with store.session(current=True) as (_, _, info):
        ensure(info.project_id == uid, "Wrong project")
    validate(project, docs, permit=permit)
    oid, reused = store.publish(uid, docs, key, lambda: validate(project, docs, permit=permit), register)
    loaded, _ = checked(project, oid, permit=permit)
    ensure(loaded.bound == result, "Different registered EVL")
    return EvaluationPublication(oid, loaded.reference, loaded.evaluation_key, loaded.result_hash, reused)


@dataclass(frozen=True, slots=True)
class EvaluationService:
    project: object

    def evaluate(self, model_id, *, partition="val", batch_size=32, balance_atol=1e-8, balance_rtol=1e-10):
        procedure = options(partition, batch_size, balance_atol, balance_rtol)
        spec, predictor, split, info, source = bind(self.project, model_id, procedure)
        # Seal the exact origin before any physical access, even for equal model hashes.
        origin = canonical_bytes(spec)
        report = evaluate(predictor, split, **procedure)
        doc = report.to_dict()
        ensure(doc["model_hash"] == info.model_hash and canonical_bytes(spec) == origin, "Changed model binding")
        validate_report(doc, predictor.metadata, getattr(split, partition), procedure)
        spec["result_hash"] = evaluation_hash(doc)
        result = _bound(dict(specification=spec, evaluation=doc))
        return result

    def publish(self, result, *, request_key=None):
        return publish(self.project, result, request_key=request_key)

    def load(self, evaluation_id):
        return checked(self.project, evaluation_id)[0]
