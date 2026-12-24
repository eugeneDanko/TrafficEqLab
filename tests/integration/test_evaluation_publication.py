"""An EVL belongs to a particular MDL even when another fit produces identical weights."""

from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from test_flat_inspection import example
from test_flat_loader import prepared
from test_artifact_reference_projects import snapshot
from transport_equilibrium import Project
from transport_equilibrium.artifacts.evaluations import service
from transport_equilibrium.artifacts.models import publication
from transport_equilibrium.core.identifiers import ObjectType as T
from transport_equilibrium.evaluation import evaluate
from transport_equilibrium.experiments.identity import evaluation_hash
from transport_equilibrium.registry import migrations
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import RegistryCompatibilityError, RegistryOpenError
from transport_equilibrium.storage import CorruptPackage, PublicationConflict
from transport_equilibrium.training import Trainer

pytest.importorskip("torch")


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    p, split = example(tmp_path_factory.mktemp("bound"))
    fit = Trainer(epochs=1).fit(prepared(split))
    mdl = p.models.publish(fit)
    other = p.models.publish(Trainer(epochs=1).fit(prepared(split)))
    assert not publication._work(p, fit.training_id).exists()
    assert mdl.model_hash == other.model_hash and mdl.model_id != other.model_id
    bound = p.evaluations.evaluate(mdl.reference, batch_size=2)
    return p.context.paths.project_root, mdl, other, bound


@pytest.fixture
def case(base, tmp_path):
    root, *data = base
    return Project.open(shutil.copytree(root, tmp_path/"p")), *data


def test_evl(case, monkeypatch):
    p, mdl, other, bound = case
    direct = evaluate(p.models.load(mdl.model_id), p.splits.load("SPL-0001"), batch_size=2)
    assert evaluation_hash(direct.to_dict()) == bound.result_hash
    changed = direct.to_dict()
    changed["seconds"]["total"] += 1
    assert evaluation_hash(changed) == bound.result_hash
    saved = p.evaluations.publish(bound, request_key="manual")
    before = snapshot(p)
    monkeypatch.setattr(service, "evaluate", lambda *_a, **_kw: pytest.fail("unexpected prediction"))
    loaded = p.evaluations.load(saved.reference)
    assert loaded.bound == bound and loaded.specification["model"] == mdl.reference.to_dict()
    assert p.evaluations.publish(bound, request_key="manual") == replace(saved, reused=True)
    with pytest.raises(TypeError):
        p.evaluations.publish(bound.report)
    with pytest.raises(ValueError):
        p.evaluations.evaluate(mdl.model_id, partition="test")
    assert snapshot(p) == before


def test_binding(case):
    p, mdl, other, bound = case
    saved = p.evaluations.publish(bound, request_key="first")
    different = p.evaluations.evaluate(other.reference, batch_size=2)
    assert different.result_hash == saved.result_hash
    with pytest.raises(PublicationConflict):
        p.evaluations.publish(different, request_key="first")
    for what in ("report", "model", "missing"):
        replacement = service._bound(json.loads(bound._bytes))
        docs = json.loads(bound._bytes)
        if what == "model":
            docs["specification"]["model"] = other.reference.to_dict()
        elif what == "report":
            docs["evaluation"]["summary"]["mae_smp"] += 1
        else:
            docs["evaluation"]["samples"].pop()
        object.__setattr__(replacement, "_bytes", service.canonical_bytes(docs))
        with pytest.raises(CorruptPackage):
            p.evaluations.publish(replacement)
    with connection(p.registry.path, mode="rw") as db:
        db.execute("UPDATE evaluations SET model_pk=(SELECT max(object_pk) FROM models)")
    with pytest.raises(CorruptPackage):
        p.evaluations.load(saved.evaluation_id)


def test_atomic_and_new_process(case):
    p, mdl, _, bound = case
    def fail(db, record, manifest):
        assert db.in_transaction and db.execute("SELECT COUNT(*) FROM evaluations").fetchone() == (1,)
        raise InterruptedError
    with pytest.raises(RegistryOpenError) as error:
        service.publish(p, bound, request_key="hook", attach=fail)
    assert isinstance(error.value.__cause__, InterruptedError)
    assert p.publications.status("hook").phase == "Published"
    with connection(p.registry.path, mode="ro") as db:
        assert not db.execute("SELECT * FROM evaluations").fetchall()
    result = service.publish(p, bound, request_key="hook", attach=lambda *_: None)
    program = """
import sys
sys.path.insert(0,sys.argv[1])
from transport_equilibrium import Project
p=Project.open(sys.argv[2])
assert p.evaluations.load(sys.argv[3]).result_hash==sys.argv[4]
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", program, str(Path(__file__).resolve().parents[2]/"src"),
                    str(p.context.paths.project_root), str(result.evaluation_id), bound.result_hash], check=True)


def test_foreign_file_retained(tmp_path, monkeypatch):
    p, split = example(tmp_path)
    fit = Trainer(epochs=1).fit(prepared(split))
    discard = publication._discard
    def extra(project, info):
        folder = publication._work(project, info.training_id)
        (folder/"keep").write_bytes(b"untouched")
        before = snapshot(project)
        discard(project, info)
        assert before == snapshot(project)
    monkeypatch.setattr(publication, "_discard", extra)
    saved = p.models.publish(fit)
    assert (publication._work(p, saved.training_id)/"keep").read_bytes() == b"untouched"


def test_v10_compatibility(tmp_path, monkeypatch):
    scripts = migrations.load_scripts()
    with monkeypatch.context() as local:
        local.setattr(migrations, "load_scripts", lambda: scripts[:10])
        p, split = example(tmp_path)
        fit = Trainer(epochs=1).fit(prepared(split))
        saved = p.models.publish(fit)
    before = snapshot(p)
    assert p.models.load(saved.reference).model_hash == saved.model_hash
    with pytest.raises(RegistryCompatibilityError):
        p.models.publish(fit)
    with pytest.raises(RegistryCompatibilityError):
        p.models.recover(fit.training_id)
    assert snapshot(p) == before
    assert p.registry.migrations.apply().current_version == len(scripts)
    assert p.models.load(saved.reference).model_hash == saved.model_hash
