"""Confirmatory test access is a separate, irreversible transition from approval."""

from uuid import UUID

from ...core.hashing import canonical_bytes, content_hash
from ...core.identifiers import ObjectType as T
from ...experiments.identity import evaluation_hash
from ...publication_service import _owner
from ...registry.repositories import decisions as sql, executions
from ..documents import ensure
from ..evaluations import service as evl
from ..references import PublicationRef, verify_reference
from .choice import comparison, guard
from . import reports, recovery


def select(p, eid, split_id, batch_size, balance_atol, balance_rtol):
    test = dict(evl.options("val", batch_size, balance_atol, balance_rtol), partition="test")
    state = executions.read(p, eid, current=True)
    spec, _ = comparison(p, state, split_id, test)
    return sql.create(p, state, spec)


def decision(p, did):
    with sql.session(p) as (db, _, info):
        return sql.read(db, info.project_id, did)


def _sources(p, decision):
    spec = decision.specification
    target = spec["split"]["object_id"]
    splits = {}
    for value in spec["protected_sources"].values():
        ref = verify_reference(p, PublicationRef.from_dict(value), expected_type=T.SPLIT)
        split = p.splits.load(ref.object_id)
        ensure(split.registration.manifest_sha256 == ref.manifest_sha256, "Changed protected split")
        splits[ref.object_id] = split
    ensure(content_hash("test-guard", guard(splits, target)) == spec["guard_hash"],
           "Changed protection metadata")
    return splits, target


def check_history(p, current):
    with sql.session(p) as (db, _, info):
        snapshot = sql.history(db, info.project_id, current)
    if snapshot[0]:
        splits, target = _sources(p, current)
        for previous in snapshot[0]:
            guard(splits, target, previous=_sources(p, previous))
    return snapshot


def transition(p, did, *, disclose):
    current = decision(p, did)
    if disclose and not current.approved_at:
        raise PermissionError("Approve this decision explicitly before reading test")
    state = executions.read(p, current.execution_id, current=True)
    original = current.specification
    spec, tokens = comparison(p, state, original["split"]["object_id"], original["test"])
    ensure(canonical_bytes(original) == canonical_bytes(spec), "Selection evidence changed")
    if not disclose or current.opened_at:
        return sql.commit(p, current, state, tokens, disclose=disclose)
    for _ in range(3):
        snapshot = check_history(p, current)
        committed = sql.commit(p, current, state, tokens, disclose=True, snapshot=snapshot)
        if committed is not None:
            return committed
    raise RuntimeError("Disclosure history changed repeatedly. Retry the decision.")


def _one(p, current, selected):
    spec = current.specification
    ref = PublicationRef.from_dict(selected["model"])
    permit = dict(decision_id=current.decision_id, decision_hash=current.decision_hash, split=spec["split"],
                  model=selected["model"], procedure=spec["test"])
    key, previous, accessed, fresh = sql.claim(p, current, ref)
    base = sql.prefix(current.decision_id, ref.object_id)
    if fresh or key != base:
        permit["accessed_at"] = accessed
    if previous:
        checked = evl.checked(p, previous, permit=permit)[0]
        if key != base:
            sql.check_key(key, base, checked.reference.content_hash)
            reports.discard(p, permit, checked.bound)
        return checked

    if fresh:
        # A leftover report without its SQL receipt is not a new access.
        ensure(not any(reports.path(p, permit, suffix).exists() for suffix in (".json", ".part")),
               "Orphan test report")
        # Only a newly committed, unique claim may reach the physical reader.
        settings, predictor, split, info, _ = evl.bind(p, ref, spec["test"], permit=permit)
        ensure(info.model_hash == selected["model_hash"], "Changed selected model")
        report = evl.evaluate(predictor, split, allow_test=True, **spec["test"])
        data = report.to_dict()
        ensure(data["model_hash"] == info.model_hash, "Changed predictor")
        evl.validate_report(data, predictor.metadata, split.test, spec["test"])
        bound = evl._bound(dict(specification=dict(settings, result_hash=evaluation_hash(data)), evaluation=data))
        key = reports.save(p, current, ref, permit, bound)
    else:
        bound = reports.restore(p, permit, base, key)

    def attach(db, record, manifest):
        sql.attach(db, uid, current, ref, key, accessed, record)

    uid = UUID(ref.project_id)
    saved = evl.publish(p, bound, request_key=key, attach=attach, permit=permit)
    reports.discard(p, permit, bound)
    return evl.LoadedEvaluation(saved.evaluation_id, saved.reference, bound)


def evaluate_test(p, did):
    did = executions.identifier(did)
    with _owner(p.registry.path, recovery.current_project(p), "test-v1:"+did):
        current = transition(p, did, disclose=True)
        return tuple(_one(p, current, item) for item in current.specification["candidates"][0]["repeats"])
