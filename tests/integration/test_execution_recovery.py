"""Interrupt the same execution several times. Each committed output survives exactly once."""

import subprocess
import sys
from pathlib import Path

import pytest

from test_persistent_execution import published, case, check, args
from transport_equilibrium.artifacts.evaluations import service as evl
from transport_equilibrium.core.identifiers import ObjectType as T
from transport_equilibrium.publication_service import _owner, PublicationBusy
from transport_equilibrium.registry.repositories import executions as sql, publications
from transport_equilibrium.registry.database import connection
from transport_equilibrium.training import Trainer


class Stop(BaseException):
    pass


def interrupt(monkeypatch, api, eid, role, phase):
    def after(fn):
        def wrapped(*args, **kwargs):
            if fn is publications_begin and phase == "work" and args[1].object_type is role:
                raise Stop
            result = fn(*args, **kwargs)
            if fn is attach or (result.object_id.object_type is role and result.phase == phase):
                raise Stop
            return result
        return wrapped
    publications_begin, attach = publications.begin, sql.attach
    with monkeypatch.context() as local:
        for name in ("begin", "change"):
            local.setattr(publications, name, after(getattr(publications, name)))
        if phase == "attach":
            local.setattr(sql, "attach", after(attach))
        with pytest.raises(Stop):
            api.resume(eid)


def test_durable(case, monkeypatch):
    p, saved = case
    api = p.experiments
    eid = api.start(saved.reference, policy="force_new")
    with _owner(p.registry.path, p.project_id, "execution-v1:"+eid):
        with pytest.raises(PublicationBusy):
            api.resume(eid)
    with monkeypatch.context() as local:
        local.setattr(Trainer, "fit", lambda *_: (_ for _ in ()).throw(Stop()))
        with pytest.raises(Stop):
            api.resume(eid)
    # Kill the actual worker after the complete training request, before reservation.
    code = """
import os, sys
sys.path.insert(0,sys.argv[1])
from transport_equilibrium import Project
from transport_equilibrium.artifacts.models import publication
publication._publish=lambda *_a,**_k: os._exit(25)
Project.open(sys.argv[2]).experiments.resume(sys.argv[3])
"""
    worker = subprocess.run([sys.executable, "-I", "-B", "-c", code,
                             str(Path(__file__).resolve().parents[2]/"src"), str(p.context.paths.project_root), eid])
    assert worker.returncode == 25
    monkeypatch.setattr(Trainer, "fit", lambda *_: pytest.fail("unexpected second fit"))
    for phase in ("Reserved", "Writing", "Prepared", "Published", "attach", "Registered"):
        interrupt(monkeypatch, api, eid, T.MODEL, phase)
    state = api.execution(eid)
    assert len(state.outputs) == 1 and state.attempts[0].status == "INTERRUPTED"
    interrupt(monkeypatch, api, eid, T.EVALUATION, "work")
    monkeypatch.setattr(evl, "evaluate", lambda *_a, **_kw: pytest.fail("unexpected prediction"))
    for phase in ("Prepared", "attach", "Registered"):
        interrupt(monkeypatch, api, eid, T.EVALUATION, phase)
    final = api.resume(eid)
    check(final, "SUCCEEDED")
    assert len(final.attempts) == 3 and final == api.resume(eid)
    assert not list(p.storage.resolve("data", "work/models").iterdir())
    assert not list(p.storage.resolve("data", "work/evaluations").iterdir())
    with connection(p.registry.path, mode="ro") as db:
        for table in ("models","trainings","evaluations"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM execution_outputs").fetchone() == (2,)


def test_partial(case, monkeypatch):
    p, _ = case
    api = p.experiments
    exp = api.publish(**args(2))
    original = Trainer.fit
    def fail(self, pipeline):
        if pipeline.seed == 42:
            raise ValueError("unavailable")
        return original(self, pipeline)
    monkeypatch.setattr(Trainer, "fit", fail)
    state = api.execute(exp.reference)
    assert state.status == "PARTIAL" and len(state.outputs) == 2
    assert any("unavailable" in (n.error or "") for n in state.nodes)
    model = next(n for n in state.outputs.values() if n.object_id.startswith("MDL"))
    file = p.storage.resolve("artifacts", f"models/{model.object_id}/bundle/weights.f64")
    data = file.read_bytes()
    file.write_bytes(data[::-1])
    with pytest.raises(ValueError):
        api.resume(state.execution_id)
    assert api.execution(state.execution_id).outputs == state.outputs
