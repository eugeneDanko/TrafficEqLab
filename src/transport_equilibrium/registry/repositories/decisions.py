"""Short decision transactions. Commit disclosure separately, before any test sample access."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import re
from uuid import uuid4

from ...artifacts.documents import ensure, link
from ...artifacts.references import PublicationRef
from ...core.hashing import content_hash
from ...core.identifiers import ObjectId, ObjectType as T
from . import executions as journal, identifiers, publications, models


class _Denied(Exception):
    pass


@contextmanager
def session(p, write=False):
    # PermissionError is an OSError: raise it outside the registry I/O wrapper.
    try:
        with identifiers._session(p.registry.path, minimum_version=14, phase="decision", write=write) as state:
            yield state
    except _Denied as exc:
        raise PermissionError(str(exc)) from exc


@dataclass(frozen=True, slots=True)
class Decision:
    decision_id: str
    execution_id: str
    decision_hash: str
    _spec: str
    approved_at: str | None
    opened_at: str | None
    evaluations: tuple[PublicationRef, ...]

    @property
    def specification(self):
        return json.loads(self._spec)

    @property
    def status(self):
        if self.opened_at:
            return ("COMPLETED" if len(self.evaluations) == len(self.specification["candidates"][0]["repeats"])
                    else "DISCLOSED")
        return "APPROVED" if self.approved_at else "WAITING_APPROVAL"


def create(p, state, spec):
    did = str(uuid4())
    with session(p, True) as (db, _, info):
        _, pk = link(db, info.project_id, PublicationRef.from_dict(spec["split"]), T.SPLIT)
        bind(db, info.project_id, state)
        db.execute("INSERT INTO selection_decisions VALUES (?,?,?,?,?,?,1)",
                   (did, state.execution_id, pk, journal.encode(spec),
                    content_hash("selection-decision", spec), journal.now()))
        return read(db, info.project_id, did)


def bind(db, uid, state):
    _, pk = link(db, uid, state.experiment.reference, T.EXPERIMENT)
    ensure(journal.header(db, state.execution_id)[1:5] ==
           (pk, journal.encode(state.experiment.reference.to_dict()), state.experiment.plan_hash, state.policy),
           "Changed execution header")
    ensure(journal.snapshot(db, uid, state.execution_id, state.experiment, state.policy) == state,
           "Changed execution during selection")


def read(db, uid, decision_id):
    did = journal.identifier(decision_id)
    row = db.execute("SELECT * FROM selection_decisions WHERE decision_id=?", (did,)).fetchone()
    if not row:
        raise LookupError(did)
    _, eid, pk, raw, digest, _, _ = row
    spec = json.loads(raw)
    ensure(spec["execution_id"] == eid and journal.encode(spec) == raw
           and content_hash("selection-decision", spec) == digest
           and link(db, uid, PublicationRef.from_dict(spec["split"]), T.SPLIT)[1] == pk,
           "Changed decision")
    approval = db.execute("SELECT * FROM test_approvals WHERE decision_id=?", (did,)).fetchone()
    opened = db.execute("SELECT * FROM test_disclosures WHERE decision_id=?", (did,)).fetchone()
    ensure((not approval or approval[1] == digest) and (not opened or (approval and opened[1] == digest)),
           "Changed approval")
    if opened:
        tokens = [k for k, in db.execute("SELECT guard_hash FROM test_guard_keys WHERE decision_id=? ORDER BY 1",
                                         (did,))]
        ensure(content_hash("test-guard", tokens) == spec["guard_hash"], "Missing disclosure evidence")
    selected = {r["model"]["object_id"] for r in spec["candidates"][0]["repeats"]}
    for number, request in db.execute("""SELECT object_number,request_key FROM test_accesses
            LEFT JOIN objects ON object_pk=model_pk AND object_type='MDL' WHERE decision_id=?""", (did,)):
        ensure(opened and number is not None, "Missing disclosure or model")
        model_id = str(ObjectId(T.MODEL, number))
        ensure(model_id in selected, "Unexpected test model")
        base = prefix(did, model_id)
        if request != base:
            check_key(request, base, request.rsplit(":", 1)[-1])
    refs = []
    for model_pk, ev_pk, raw_ref in db.execute("""SELECT model_pk,evaluation_pk,reference FROM test_results
                                                  WHERE decision_id=? ORDER BY model_pk""", (did,)):
        ref = PublicationRef.from_dict(json.loads(raw_ref))
        obj, key = link(db, uid, ref, T.EVALUATION)
        ensure(opened and key == ev_pk and db.execute("""SELECT 1 FROM evaluations e JOIN test_accesses a
            ON a.model_pk=e.model_pk WHERE e.object_pk=? AND e.model_pk=? AND e.partition='test'
            AND a.decision_id=? AND a.request_key=?""", (key, model_pk, did, obj.request.request_key)).fetchone(),
               "Changed test result")
        model, = db.execute("SELECT object_number FROM objects WHERE object_pk=? AND object_type='MDL'",
                            (model_pk,)).fetchone()
        base = prefix(did, str(ObjectId(T.MODEL, model)))
        if obj.request.request_key != base:  # pre-receipt Registered v14 outputs
            check_key(obj.request.request_key, base, obj.request.content_hash)
        refs.append(ref)
    return Decision(did, eid, digest, raw, approval[2] if approval else None,
                    opened[2] if opened else None, tuple(refs))


def history(db, uid, current):
    ids = db.execute("SELECT decision_id FROM test_disclosures ORDER BY decision_id").fetchall()
    decisions = tuple(read(db, uid, did) for did, in ids)
    sources = {}
    for item in (current, *decisions):
        spec = item.specification
        ensure(spec["split"] in spec["protected_sources"].values(), "Missing protected split")
        for value in spec["protected_sources"].values():
            ref = PublicationRef.from_dict(value)
            if ref not in sources:
                op, pk = link(db, uid, ref, T.SPLIT)
                members = sha256()
                for row in db.execute("SELECT * FROM split_members WHERE split_pk=? ORDER BY source_position", (pk,)):
                    members.update(journal.encode(list(row)).encode())
                sources[ref] = (op, models.source_stamp(db, uid, ref), members.digest(),
                                tuple(db.execute("SELECT * FROM splits WHERE object_pk=?", (pk,))))
    return decisions, sources


def prefix(did, model):
    return "test-v1:"+did+":"+model


def check_key(key, base, digest):
    ensure(key == base+":"+digest and re.fullmatch("[0-9a-f]{64}", digest), "Changed test receipt")


def unreserved(db, base):
    ensure(not db.execute("""SELECT 1 FROM id_reservations
        WHERE request_key=? OR substr(request_key,1,?)=? LIMIT 1""",
        (base, len(base)+1, base+":")).fetchone(), "Test key already reserved")


def seal(p, decision, ref, accessed, digest):
    did = decision.decision_id
    base = prefix(did, ref.object_id)
    key = base+":"+digest
    check_key(key, base, digest)
    with session(p, True) as (db, _, info):
        uid = info.project_id
        current = read(db, uid, did)
        ensure(current.opened_at and current.decision_hash == decision.decision_hash, "Changed decision before sealing")
        _, model_pk = link(db, uid, ref, T.MODEL)
        unreserved(db, base)
        ensure(not publications.load(db, uid, key=base) and not publications.load(db, uid, key=key),
               "Test publication already exists")
        ensure(db.execute("""UPDATE test_accesses SET request_key=? WHERE decision_id=? AND model_pk=?
                          AND accessed_at=? AND request_key=?""",
                          (key, did, model_pk, accessed, base)).rowcount == 1, "Changed test access")
    return key


def commit(p, decision, state, tokens, *, disclose, snapshot=None):
    did = decision.decision_id
    with session(p, True) as (db, _, info):
        bind(db, info.project_id, state)
        current = read(db, info.project_id, did)
        ensure(current == decision and content_hash("test-guard", tokens) == decision.specification["guard_hash"],
               "Stale decision")
        if not disclose:
            if not current.approved_at:
                db.execute("INSERT INTO test_approvals VALUES (?,?,?)", (did, decision.decision_hash, journal.now()))
        elif not current.approved_at:
            raise _Denied("Explicit approval required")
        elif not current.opened_at:
            if history(db, info.project_id, current) != snapshot:
                return None
            if any(db.execute("SELECT 1 FROM test_guard_keys WHERE guard_hash=?", (key,)).fetchone()
                   for key in tokens):
                raise _Denied("Test group already disclosed by a different decision")
            db.execute("INSERT INTO test_disclosures VALUES (?,?,?)", (did, decision.decision_hash, journal.now()))
            db.executemany("INSERT INTO test_guard_keys VALUES (?,?)", ((key, did) for key in tokens))
        return read(db, info.project_id, did)


def claim(p, decision, ref):
    did = decision.decision_id
    key = prefix(did, ref.object_id)
    with session(p, True) as (db, _, info):
        uid = info.project_id
        current = read(db, uid, did)
        ensure(current.opened_at and current.decision_hash == decision.decision_hash, "Missing disclosure")
        _, model_pk = link(db, uid, ref, T.MODEL)
        row = db.execute("""SELECT request_key,reference,accessed_at FROM test_accesses LEFT JOIN test_results
                            USING(decision_id,model_pk) WHERE decision_id=? AND model_pk=?""", (did, model_pk)).fetchone()
        if row:
            saved, previous, accessed = row
            if saved == key:
                if not previous:
                    raise _Denied("Interrupted test access. Reopening samples is forbidden")
            else:
                check_key(saved, key, saved.rsplit(":", 1)[-1])
            return saved, PublicationRef.from_dict(json.loads(previous)) if previous else None, accessed, False
        unreserved(db, key)
        ensure(not publications.load(db, uid, key=key), "Unexpected test request")
        accessed = journal.now()
        db.execute("INSERT INTO test_accesses VALUES (?,?,?,?)", (did, model_pk, key, accessed))
    return key, None, accessed, True


def attach(db, uid, decision, model, key, accessed, record):
    current = read(db, uid, decision.decision_id)
    ensure(current.opened_at and current.decision_hash == decision.decision_hash, "Changed test access")
    _, mdl = link(db, uid, model, T.MODEL)
    obj = publications.load(db, uid, oid=record.object_id)
    req = obj.request
    ref = PublicationRef(1, str(uid), str(obj.object_id), req.schema_version, req.hash_protocol_version,
                         req.content_version, req.content_hash, obj.prepared.sha256)
    _, pk = link(db, uid, ref, T.EVALUATION)
    check_key(key, prefix(decision.decision_id, model.object_id), req.content_hash)
    ensure(req.request_key == key and db.execute("""SELECT 1 FROM test_accesses WHERE decision_id=?
           AND model_pk=? AND request_key=? AND accessed_at=?""",
           (decision.decision_id, mdl, key, accessed)).fetchone(), "Wrong test output")
    db.execute("INSERT INTO test_results VALUES (?,?,?,?)", (decision.decision_id, mdl, pk, journal.encode(ref.to_dict())))
    read(db, uid, decision.decision_id)
