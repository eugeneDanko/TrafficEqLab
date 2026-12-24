"""Child process for dataset interruption tests. No production fault switches."""

import json
import os
import sys
from pathlib import Path

from transport_equilibrium import Project
from transport_equilibrium.datasets import DatasetSpec
from transport_equilibrium.datasets import publication
from transport_equilibrium.datasets.service import DatasetService
from transport_equilibrium.publication_service import PublicationBusy, PublicationService
from transport_equilibrium.registry.exceptions import ObjectNotFoundError
from transport_equilibrium.registry.repositories import datasets as sql, publications
from transport_equilibrium.storage import Stage, Storage


def emit(data):
    print(json.dumps(data), flush=True)


def pause(point, **fields):
    if stop == point:
        emit(dict(point=point, worker_pid=os.getpid(), **identity, **fields))
        if sys.stdin.readline().strip() != "continue":
            raise RuntimeError("parent closed the channel")


def after(owner, name, point):
    original = getattr(owner, name)

    def call(*args, **kwargs):
        result = original(*args, **kwargs)
        pause(point)
        return result

    setattr(owner, name, call)


def instrument():
    original = publication._Publisher.reserve

    def reserve(self, db, op):
        original(self, db, op)
        pid, _ = sql.identity(db, op)
        identity.update(pid=pid, rid=op.reservation_id, ds=str(op.object_id), created_at=op.created_at,
                        uid=str(op.request.project_id), digest=op.request.content_hash,
                        plan_hash=sql.read_plan(db, pid)[-1])
        pause("reserve")

    publication._Publisher.reserve = reserve
    after(publications, "begin", "reserved")
    after(Stage, "write", "partial")
    after(publication._Publisher, "validate", "unsealed")
    after(Storage, "publish", "moved")
    after(sql, "insert_batch", "batch")
    after(sql, "delete_plan", "deleted")
    sql.BATCH = 1
    change = publications.change

    def changed(path, op, phase, **kwargs):
        if op.prepared:
            identity["manifest"] = op.prepared.sha256
        result = change(path, op, phase, **kwargs)
        if result.prepared:
            identity["manifest"] = result.prepared.sha256
        pause(phase.lower())
        return result

    publications.change = changed
    recover = PublicationService.recover

    def delayed(self, *args, **kwargs):
        pause("before_lock")
        return recover(self, *args, **kwargs)

    PublicationService.recover = delayed


def forbidden(*args, **kwargs):
    raise AssertionError("Recovery must not select or reserve")


def main():
    if stop:
        instrument()
    project = Project.open(Path.cwd())
    if mode == "publish":
        spec = DatasetSpec("original", description="z"*(4*1024**2) if key == "large" else "",
                           run_ids=["RUN-000001"]*2, selection="stratified", stratify_by="family",
                           quotas={"grid":2}, seed=2**64-1)
        p = project.datasets.preview(spec)
        return project.datasets.publish(p, request_key=key)
    # Observe the first snapshot inside recover, never connect before it.
    check_plan = publication._Publisher._plan

    def observed(self, db, op):
        plan, snapshot = check_plan(self, db, op)
        assert not db.execute("SELECT 1 FROM objects WHERE object_type='DS'").fetchall()
        assert not db.execute("SELECT 1 FROM datasets").fetchall()
        assert not db.execute("SELECT 1 FROM dataset_members").fetchall()
        assert not db.execute("SELECT 1 FROM files WHERE publication_id=?", (plan.publication_id,)).fetchall()
        print("STATE " + json.dumps([op.phase,plan.plan_hash]), file=sys.stderr, flush=True)
        return plan, snapshot

    if not stop:
        publication._Publisher._plan = observed
    DatasetService.preview = forbidden
    PublicationService.publish = forbidden
    publications.begin = forbidden
    return project.datasets.recover(request_key=key)


if __name__ == "__main__":
    key = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv)>2 else "recover"
    stop = sys.argv[3] if len(sys.argv)>3 else None
    identity = {}
    try:
        emit(main().to_dict())
    except (ObjectNotFoundError, PublicationBusy) as exc:
        emit(dict(error=type(exc).__name__))
