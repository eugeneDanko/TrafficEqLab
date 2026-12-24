"""Execution journal. No fitting, evaluation or file operations in its transactions."""

from dataclasses import dataclass
from datetime import UTC, datetime
import json
from uuid import UUID, uuid4

from ...artifacts.documents import ensure, link
from ...artifacts.references import PublicationRef
from ...core.hashing import canonical_bytes
from ...core.identifiers import ObjectType as T
from . import identifiers, publications

SUCCESS = ("SUCCEEDED", "REUSED")
ROLES = {"TrainModel": T.MODEL, "EvaluateModel": T.EVALUATION}
POLICIES = ("reuse_if_available", "reuse_only", "force_new")


def session(project, *, write=False, current=False):
    return identifiers._session(project.registry.path, write=write, minimum_version=13,
                                phase="execution_write" if current or write else "execution")


def now():
    return datetime.now(UTC).isoformat()


def encode(value):
    return canonical_bytes(value).decode()


def identifier(value):
    if type(value) not in (str, UUID) or str(UUID(str(value))) != str(value) or UUID(str(value)).version != 4:
        raise ValueError("Expected UUIDv4")
    return str(value)


@dataclass(frozen=True, slots=True)
class Attempt:
    execution_id: str
    node_id: str
    attempt_id: str
    number: int
    owner: str
    request_key: str
    started_at: str
    ended_at: str | None
    status: str
    error: str | None
    work: str | None


@dataclass(frozen=True, slots=True)
class Node:
    node_id: str
    status: str
    error: str | None
    reference: PublicationRef | None = None
    result_hash: str | None = None


@dataclass(frozen=True, slots=True)
class Execution:
    execution_id: str
    experiment: object
    policy: str
    nodes: tuple[Node, ...]
    attempts: tuple[Attempt, ...]

    @property
    def outputs(self):
        return {n.node_id: n.reference for n in self.nodes if n.reference}

    @property
    def status(self):
        states = {n.status for n in self.nodes}
        if states <= set(SUCCESS):
            return "SUCCEEDED"
        if states.intersection(("FAILED", "BLOCKED", "CANCELLED")):
            return "PARTIAL" if self.outputs else "FAILED"
        if "RUNNING" in states:
            return "RUNNING"
        if "INTERRUPTED" in states:
            return "INTERRUPTED"
        return "PENDING" if "PENDING" in states else "WAITING_APPROVAL"


def create(project, exp, policy):
    if type(policy) is not str or policy not in POLICIES:
        raise ValueError("Unknown reuse policy")
    if policy == "force_new" and exp.configuration["pinned"]:
        raise ValueError("force_new conflicts with explicit inputs. Fork without ready inputs.")
    eid = str(uuid4())
    with session(project, write=True) as (db, _, info):
        _, pk = link(db, info.project_id, exp.reference, T.EXPERIMENT)
        ensure(db.execute("SELECT plan_hash FROM experiments WHERE object_pk=?", (pk,)).fetchone()
               == (exp.plan_hash,), "Changed EXP plan")
        db.execute("INSERT INTO experiment_executions VALUES (?,?,?,?,?,?,1)",
                   (eid, pk, encode(exp.reference.to_dict()), exp.plan_hash, policy, now()))
        db.executemany("INSERT INTO execution_nodes VALUES (?,?,?,'PENDING',NULL)",
                       ((eid, o.node_id, o.planning_key) for o in exp.plan.operations))
    return eid


def header(db, eid):
    row = db.execute("SELECT * FROM experiment_executions WHERE execution_id=?", (identifier(eid),)).fetchone()
    if not row:
        raise LookupError(eid)
    return row


def read(project, eid, *, current=False):
    eid = identifier(eid)
    with session(project, current=current) as (db, _, info):
        row = header(db, eid)
    exp = project.experiments.load(PublicationRef.from_dict(json.loads(row[2])))
    with session(project, current=current) as (db, _, info):
        _, pk = link(db, info.project_id, exp.reference, T.EXPERIMENT)
        ensure(header(db, eid) == row and pk == row[1] and exp.plan_hash == row[3], "Changed execution")
        return snapshot(db, info.project_id, eid, exp, row[4])


def snapshot(db, uid, eid, exp, policy):
    nodes = {r[1]: r for r in db.execute("SELECT * FROM execution_nodes WHERE execution_id=?", (eid,))}
    outputs = {r[1]: r for r in db.execute("SELECT * FROM execution_outputs WHERE execution_id=?", (eid,))}
    attempts = tuple(Attempt(*r) for r in db.execute(
        "SELECT * FROM execution_attempts WHERE execution_id=? ORDER BY node_id,attempt_number", (eid,)))
    last = {}
    for a in attempts:
        prev = last.get(a.node_id)
        ensure(a.number == (prev.number+1 if prev else 1) and
               (prev is None or prev.status in ("FAILED", "INTERRUPTED"))
               and a.request_key == request_key(eid, a.node_id, identifier(a.attempt_id)), "Invalid attempt")
        last[a.node_id] = a
    ensure(len(nodes) == len(exp.plan.operations), "Execution node count")
    result = []
    for op in exp.plan.operations:
        name = op.node_id
        ensure(name in nodes and nodes[name][2] == op.planning_key, "Changed execution node")
        status, error = nodes[name][3:]
        output = outputs.get(name)
        role = ROLES.get(op.kind)
        ensure(bool(output) == (bool(role) and status in SUCCESS), "Missing or unexpected output")
        a = last.get(name)
        if a and a.status in (*SUCCESS, "RUNNING"):
            ensure(a.status == status, "Changed attempt state")
        if status == "RUNNING":
            ensure(a and a.status == status, "Missing attempt")
        if output:
            ensure(a and a.status == status and output[2:4] == (a.attempt_id, role.prefix), "Output attempt")
            ref = PublicationRef.from_dict(json.loads(output[5]))
            operation, pk = link(db, uid, ref, role)
            ensure(pk == output[4] and (status == "REUSED" or operation.request.request_key == a.request_key),
                   "Output identity")
            result.append(Node(name, status, error, ref, output[6]))
        else:
            result.append(Node(name, status, error))
    return Execution(eid, exp, policy, tuple(result), attempts)


def request_key(eid, node, aid):
    return f"execution-v1:{eid}:{node}:{aid}"


def mark(db, eid, node, status, error=None):
    ensure(db.execute("""UPDATE execution_nodes SET status=?,error=? WHERE execution_id=? AND node_id=?
                         AND NOT EXISTS (SELECT 1 FROM execution_outputs WHERE execution_id=? AND node_id=?)""",
                      (status, error, eid, node, eid, node)).rowcount == 1, "Immutable execution output")


def begin(db, eid, node, owner):
    aid = str(uuid4())
    prev = db.execute("""SELECT attempt_number,status FROM execution_attempts WHERE execution_id=?
                         AND node_id=? ORDER BY attempt_number DESC LIMIT 1""", (eid, node)).fetchone()
    ensure(not prev or prev[1] in ("FAILED", "INTERRUPTED"), "Unfinished or confirmed attempt")
    mark(db, eid, node, "RUNNING")
    record = (eid, node, aid, prev[0]+1 if prev else 1, owner, request_key(eid, node, aid),
              now(), None, "RUNNING", None, None)
    db.execute("INSERT INTO execution_attempts VALUES (?,?,?,?,?,?,?,?,?,?,?)", record)
    return Attempt(*record)


def finish(db, a, status, error=None):
    ensure(db.execute("""UPDATE execution_attempts SET status=?,error=?,ended_at=?
                         WHERE execution_id=? AND node_id=? AND attempt_id=? AND request_key=? AND status='RUNNING'""",
                      (status, error, now(), a.execution_id, a.node_id, a.attempt_id, a.request_key)).rowcount == 1,
           "Inactive attempt")
    mark(db, a.execution_id, a.node_id, status, error)


def attach(db, uid, exp, a, op, oid, *, reused=False, expected=None):
    _, parent = link(db, uid, exp.reference, T.EXPERIMENT)
    row = header(db, a.execution_id)
    ensure(row[1:4] == (parent, encode(exp.reference.to_dict()), exp.plan_hash)
           and a.node_id == op.node_id, "Changed execution input")
    obj = publications.load(db, uid, oid=oid)
    req = obj.request
    ref = PublicationRef(1, str(uid), str(oid), req.schema_version, req.hash_protocol_version,
                         req.content_version, req.content_hash, obj.prepared.sha256)
    _, pk = link(db, uid, ref, ROLES[op.kind])
    ensure((not reused and req.request_key == a.request_key) or (reused and expected == ref),
           "Foreign publication")
    if op.kind == "TrainModel":
        result, key = db.execute("""SELECT model_hash,computation_key FROM models JOIN trainings USING(training_id)
                                   WHERE object_pk=?""", (pk,)).fetchone()
        ensure(key == op.computation_key, "Wrong training key")
    else:
        result, mdl = db.execute("SELECT result_hash,model_pk FROM evaluations WHERE object_pk=?", (pk,)).fetchone()
        ensure(db.execute("SELECT object_pk FROM execution_outputs WHERE execution_id=? AND node_id=?",
                          (a.execution_id, op.dependencies[1])).fetchone() == (mdl,), "Wrong MDL for EVL")
    finish(db, a, "REUSED" if reused else "SUCCEEDED")
    db.execute("INSERT INTO execution_outputs VALUES (?,?,?,?,?,?,?)",
               (a.execution_id, a.node_id, a.attempt_id, oid.object_type.prefix, pk, encode(ref.to_dict()), result))


def candidates(db, op, parent):
    if op.kind == "TrainModel":
        rows = db.execute("""SELECT o.object_number FROM objects o JOIN models USING(object_pk)
            JOIN trainings t USING(training_id) WHERE t.computation_key=? AND t.split_pk=? AND o.status='available'
            ORDER BY o.object_number""", (op.computation_key, parent))
    else:
        rows = db.execute("""SELECT o.object_number FROM objects o JOIN evaluations USING(object_pk)
            WHERE model_pk=? AND partition=? AND o.status='available' ORDER BY o.object_number""",
                          (parent, op.parameters["evaluation"]["partition"]))
    return tuple(number for number, in rows)
