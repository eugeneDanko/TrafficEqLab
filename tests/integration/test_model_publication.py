"""Persist the selected state of a real disposable TrainingResult, without test access."""

from dataclasses import replace
from uuid import uuid4

import shutil
import subprocess
import sys
from pathlib import Path
from transport_equilibrium.artifacts import PublicationReferenceError
from transport_equilibrium.storage import CorruptPackage

from transport_equilibrium import Project
from transport_equilibrium.artifacts.models import publication
from transport_equilibrium.core.identifiers import ObjectType as T
from transport_equilibrium.registry.repositories import models as sql, publications

import pytest

from test_flat_inspection import example, published
from test_flat_loader import prepared
from test_hetgat_pipeline import pipeline, torch
from test_experiment_planning import Repetitions, build_plan, compile_design, settings, validate_conditions
from test_artifact_reference_projects import snapshot
from transport_equilibrium.registry.database import connection
from transport_equilibrium.training import Trainer


MAX = 2**64 - 1


@pytest.fixture(scope="module")
def result(published):
    return Trainer(epochs=1).fit(prepared(published[1], seed=MAX, shuffle_seed=MAX))


def test_publish(published, result, tmp_path):
    p, split = published
    config = settings()
    config["training"].update(epochs=1, batch_size=3)
    report = validate_conditions(compile_design(condition=config), project=p)
    plan = build_plan(report, project=p, repetitions=Repetitions(pairs=[(MAX, MAX)]))
    node, = [op for op in plan.operations if op.kind == "TrainModel"]
    saved = p.models.publish(result)
    assert not saved.reused and saved.training_id == result.training_id
    info = p.models.info(saved.model_id)
    assert info.computation_key == node.computation_key
    assert info.training_id == result.training_id and info.best_epoch == result.best_epoch
    assert info.history == result.predictor.metadata["history"]
    assert p.models.load(saved.reference).model_hash == result.predictor.model_hash
    target = result.save(tmp_path/"solo")
    bundle = p.storage.resolve("artifacts", f"models/{saved.model_id}/bundle")
    assert {f.name: f.read_bytes() for f in target.iterdir()} == {f.name: f.read_bytes() for f in bundle.iterdir()}
    assert p.models.publish(result) == replace(saved, reused=True)
    again = Trainer(epochs=1).fit(prepared(split, seed=MAX, shuffle_seed=MAX))
    second = p.models.publish(again)
    assert again.training_id != result.training_id and second.model_id != saved.model_id
    assert second.model_hash == saved.model_hash
    with connection(p.registry.path, mode="ro") as db:
        assert db.execute("SELECT model_seed,shuffle_seed FROM trainings").fetchall() == [(str(MAX), str(MAX))]*2
        assert db.execute("SELECT count(*) FROM schemes").fetchone() == (1,)


def test_changes(published, result):
    p, _ = published
    before = snapshot(p)
    for altered in (replace(result, training_id=uuid4()), replace(result, best_epoch=1),
                    replace(result, history=()), replace(result, predictor=replace(
                        result.predictor, _description=result.predictor._description+b" "))):
        with pytest.raises(ValueError):
            p.models.publish(altered)
    assert snapshot(p) == before


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    p, split = example(tmp_path_factory.mktemp("base"))
    fit = Trainer(epochs=1).fit(prepared(split))
    return p.context.paths.project_root, fit


@pytest.fixture
def case(fresh, tmp_path):
    root, fit = fresh
    return Project.open(shutil.copytree(root, tmp_path/"p")), fit


def test_kan_after_fit(case):
    p, _ = case
    fit = Trainer(epochs=1).fit(pipeline(p.splits.load("SPL-0001"), "C", decoder="kan"))
    before = snapshot(p)
    param = next(v for k, v in fit.predictor.model.named_parameters() if "coefficients" in k)
    with torch.no_grad():
        original = param.clone()
        param.add_(1.)
    with pytest.raises(ValueError, match="weights"):
        p.models.publish(fit)
    assert snapshot(p) == before
    with torch.no_grad():
        param.copy_(original)
    saved = p.models.publish(fit)
    assert p.models.load(saved.model_id).model_hash == fit.predictor.model_hash
    fit.predictor.model.scheme = fit.predictor.scheme.replace(order="RV")
    with pytest.raises(ValueError):
        p.models.publish(fit)


@pytest.mark.parametrize("phase", ["work", "Reserved", "Writing", "Prepared", "Published", "register", "Registered"])
def test_restart(case, monkeypatch, phase):
    p, fit = case
    original = sql.register

    class Stop(BaseException):
        pass

    def stop_after(f):
        def wrapped(*args, **kwargs):
            if phase == "work" and f is begin and args[1].object_type is T.MODEL:
                raise Stop
            result = f(*args, **kwargs)
            if f is original or (result.object_id.object_type is T.MODEL and result.phase == phase):
                raise Stop
            return result
        return wrapped

    begin = publications.begin
    with monkeypatch.context() as patch:
        for name in ("begin", "change"):
            patch.setattr(publications, name, stop_after(getattr(publications, name)))
        if phase == "register":
            patch.setattr(sql, "register", stop_after(original))
        with pytest.raises(Stop):
            p.models.publish(fit)
    with connection(p.registry.path, mode="ro") as db:
        for table in ("models", "trainings"):
            assert db.execute("SELECT COUNT(*) FROM " + table).fetchone() == (int(phase == "Registered"),)
    reopened = Project.open(p.context.paths.project_root)
    saved = reopened.models.recover(str(fit.training_id))
    assert str(saved.model_id) == "MDL-0001" and saved.training_id == fit.training_id
    assert saved.reused == (phase == "Registered") and saved.model_hash == fit.predictor.model_hash


def test_bad_work(case, monkeypatch):
    p, fit = case
    with monkeypatch.context() as patch:
        patch.setattr(publication, "_publish", lambda *_: (_ for _ in ()).throw(InterruptedError()))
        with pytest.raises(InterruptedError):
            p.models.publish(fit)
    path = p.storage.resolve("data", f"work/models/{fit.training_id}/request.json")
    path.write_bytes(path.read_bytes().replace(b"best", b"BEST"))
    before = snapshot(p)
    for check in (lambda: p.models.recover(fit.training_id), lambda: p.models.publish(fit)):
        with pytest.raises(ValueError):
            check()
    assert snapshot(p) == before


def test_atomic_attach(case):
    p, fit = case
    from transport_equilibrium.training.identity import actual_inputs, operation_key
    import json
    params = actual_inputs(fit.predictor.metadata, json.loads(fit._snapshot)["fingerprints"])
    origin = dict(kind="experiment", experiment_id="EXP-001", execution_id="exec-1", node_id="op-1",
                  attempt_id="trial-1", request_key="attempt-output", computation_key=operation_key("TrainModel", params))

    def fail(db, record, manifest):
        assert db.in_transaction and db.execute("SELECT count(*) FROM models").fetchone() == (1,)
        db.execute("CREATE TABLE probe(id INTEGER)")
        raise ValueError("attach failed")

    with pytest.raises(ValueError, match="attach failed"):
        publication.publish(p, fit, origin=origin, attach=fail)
    with connection(p.registry.path, mode="ro") as db:
        assert not db.execute("SELECT name FROM sqlite_schema WHERE name='probe'").fetchall()
        assert not db.execute("SELECT * FROM trainings").fetchall()
        assert not db.execute("SELECT * FROM models").fetchall()
    assert p.publications.status("attempt-output").phase == "Published"
    attached = []
    saved = publication.publish(p, fit, origin=origin, attach=lambda db, r, m: attached.append(r.object_id))
    assert attached == [saved.model_id]


def test_upgrade_v9(case, tmp_path, monkeypatch):
    from transport_equilibrium.registry import migrations
    from transport_equilibrium.registry.exceptions import RegistryCompatibilityError

    scripts = migrations.load_scripts()
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "load_scripts", lambda: scripts[:9])
        p, split = example(tmp_path/"v9")
        pipe = prepared(split)
        saved = p.schemes.publish(pipe.architecture, pipe.scheme)
    before = snapshot(p)
    assert p.schemes.load(saved.reference).scheme == pipe.scheme
    assert p.splits.load(split.split_id).registration == split.registration
    with pytest.raises(RegistryCompatibilityError):
        p.schemes.publish(pipe.architecture, pipe.scheme)
    with pytest.raises(RegistryCompatibilityError):
        p.models.publish(case[1])
    assert snapshot(p) == before
    assert p.registry.migrations.apply().current_version == 14
    assert p.schemes.publish(pipe.architecture, pipe.scheme) == replace(saved, reused=True)


def test_foreign_and_corruption(case, tmp_path):
    p, fit = case
    p2, _ = example(tmp_path/"foreign")
    with pytest.raises(ValueError, match="foreign"):
        p2.models.publish(fit)
    saved = p.models.publish(fit)
    marker = p.storage.resolve("artifacts", f"models/{saved.model_id}/bundle/model.sha256")
    old = marker.read_bytes()
    marker.write_bytes(b"0"*64)
    with pytest.raises(PublicationReferenceError):
        p.models.info(saved.reference)
    marker.write_bytes(old)
    with connection(p.registry.path, mode="rw") as db:
        db.execute("UPDATE trainings SET model_seed='988'")
    before = snapshot(p)
    for check in (lambda: p.models.load(saved.model_id), lambda: p.models.publish(fit)):
        with pytest.raises(CorruptPackage):
            check()
    assert snapshot(p) == before


def test_recover_new_process(case, monkeypatch):
    p, fit = case
    original = publications.begin

    def stop(*args, **kwargs):
        op = original(*args, **kwargs)
        if op.object_id.object_type is T.MODEL:
            raise InterruptedError
        return op

    with monkeypatch.context() as local:
        local.setattr(publications, "begin", stop)
        with pytest.raises(InterruptedError):
            p.models.publish(fit)
    program = """
import sys
sys.path.insert(0,sys.argv[1])
from transport_equilibrium import Project
p=Project.open(sys.argv[2])
saved=p.models.recover(sys.argv[3])
assert saved.model_hash==sys.argv[4] and str(saved.model_id)=='MDL-0001'
assert p.models.load(saved.model_id).model_hash==saved.model_hash
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", program, str(Path(__file__).resolve().parents[2]/"src"),
                    str(p.context.paths.project_root), str(fit.training_id), fit.predictor.model_hash],
                   check=True)
