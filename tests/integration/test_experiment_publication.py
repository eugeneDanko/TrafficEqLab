"""An EXP pins a validated plan; neither publication nor reload executes it."""

from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from test_artifact_reference_projects import snapshot
from test_experiment_validation import EXAMPLES, settings
from test_flat_inspection import example
from test_flat_loader import prepared
from transport_equilibrium import Project
from transport_equilibrium.experiments import Repetitions, build_plan, compile_design, validate_conditions
from transport_equilibrium.experiments import configuration
from transport_equilibrium.registry import migrations
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import RegistryCompatibilityError
from transport_equilibrium.storage import CorruptPackage, PublicationConflict
from transport_equilibrium.training import Trainer


MAX = 2**64 - 1


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    p, _ = example(tmp_path_factory.mktemp("exp"))
    return p.context.paths.project_root


@pytest.fixture
def case(base, tmp_path):
    p = Project.open(shutil.copytree(base, tmp_path/"p"))
    return p, dict(question="Compare", condition=settings(), repetitions=Repetitions(pairs=[(MAX, 0)]))


def direct(p, args):
    compiled = compile_design(condition=args["condition"], design=args.get("design"))
    return build_plan(validate_conditions(compiled, project=p), project=p, repetitions=args["repetitions"])


def test_publish_fork(case, monkeypatch):
    p, args = case
    monkeypatch.setattr(Trainer, "fit", lambda *_: pytest.fail("unexpected training"))
    expected = direct(p, args)
    saved = p.experiments.publish(**args, request_key="one")
    assert p.experiments.publish(**args, request_key="one") == replace(saved, reused=True)
    with pytest.raises(PublicationConflict):
        p.experiments.publish(**args, study="other", request_key="one")
    args["condition"]["training"]["epochs"] = 123
    loaded = p.experiments.load(saved.reference)
    assert loaded.plan.to_dict() == expected.to_dict()
    assert loaded.configuration["repetitions"] == {"pairs": [[str(MAX), "0"]]}
    assert loaded.configuration["condition"] == settings()
    assert not loaded.specification["selection"]["test_authorized"]
    loaded.specification.clear()
    loaded.configuration.clear()
    child = p.experiments.fork(saved.experiment_id, question="Follow-up", study="A")
    assert child.experiment_id != saved.experiment_id
    new = p.experiments.load(child.reference)
    assert new.specification["parent"] == saved.reference.to_dict()
    assert new.specification["study"] == "A" and new.plan_hash == saved.plan_hash
    assert p.experiments.load(saved.experiment_id).specification["question"] == "Compare"


def test_decoder(case):
    p, args = case
    args.update({k: EXAMPLES["decoder"][k] for k in ("condition", "design")})
    args["repetitions"] = Repetitions(count=3, parent_seed=MAX)
    saved = p.experiments.publish(**args)
    before = snapshot(p)
    loaded = p.experiments.load(saved.reference)
    assert loaded.plan.to_dict() == direct(p, args).to_dict()
    assert len(loaded.plan.operations) == 21 and len(loaded.plan.bindings) == 6
    with connection(p.registry.path, mode="ro") as db:
        for table, count in (("models", 0), ("evaluations", 0), ("experiment_runs", 6),
                             ("experiment_bindings", 6)):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone() == (count,)
    program = """
import sys
sys.path.insert(0,sys.argv[1])
from transport_equilibrium import Project
p=Project.open(sys.argv[2])
assert p.experiments.load(sys.argv[3]).plan_hash == sys.argv[4]
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", program, str(Path(__file__).resolve().parents[2]/"src"),
                    str(p.context.paths.project_root), str(saved.experiment_id), saved.plan_hash], check=True)
    assert snapshot(p) == before


def test_drift(case, monkeypatch):
    p, args = case
    saved = p.experiments.publish(**args)
    before = snapshot(p)
    with monkeypatch.context() as local:
        local.setattr(configuration, "_TRAIN_BATCH", 17)
        with pytest.raises(CorruptPackage, match="Recompiled"):
            p.experiments.load(saved.reference)
    assert snapshot(p) == before
    with connection(p.registry.path, mode="rw") as db:
        db.execute("UPDATE experiment_bindings SET train_id='incorrect'")
    with pytest.raises(CorruptPackage):
        p.experiments.load(saved.reference)
    with pytest.raises(CorruptPackage):
        p.experiments.publish(**args)


def test_ready_and_v11(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    scripts = migrations.load_scripts()
    with monkeypatch.context() as local:
        local.setattr(migrations, "load_scripts", lambda: scripts[:11])
        p, split = example(tmp_path)
        mdl, other = (p.models.publish(Trainer(epochs=1).fit(prepared(split))) for _ in range(2))
        bound = p.evaluations.evaluate(mdl.reference)
        evl = p.evaluations.publish(bound)
    args = dict(question="Ready", condition=settings(), repetitions=Repetitions(pairs=[(42, 7)]))
    args["condition"]["training"].update(epochs=1, batch_size=3)
    before = snapshot(p)
    assert p.evaluations.load(evl.reference).bound == bound
    for call in (lambda: p.evaluations.publish(bound), lambda: p.experiments.publish(**args)):
        with pytest.raises(RegistryCompatibilityError):
            call()
    assert snapshot(p) == before
    assert p.registry.migrations.apply().current_version == len(scripts)
    b, = direct(p, args).bindings
    before = snapshot(p)
    with pytest.raises(CorruptPackage):
        p.experiments.publish(**args, ready={b.train_id: other.reference, b.evaluate_id: evl.evaluation_id})
    assert before == snapshot(p)
    saved = p.experiments.publish(**args, ready={b.evaluate_id: evl.evaluation_id})
    loaded = p.experiments.load(saved.reference)
    assert loaded.configuration["ready"] == {b.evaluate_id: evl.reference.to_dict()}
    assert loaded.configuration["pinned"] == {b.train_id: mdl.reference.to_dict(), b.evaluate_id: evl.reference.to_dict()}
    args["condition"]["training"]["epochs"] = 2
    with pytest.raises(CorruptPackage):
        p.experiments.publish(**args, ready={b.train_id: mdl.model_id})


def test_distinct_bindings_and_closed_test(case):
    from transport_equilibrium.artifacts import PublicationReferenceError

    p, args = case
    args["condition"]["training"]["epochs"] = {"$vary": {"A": 1, "B": 1}}
    args["condition"]["evaluation"] = {"partition": "test"}
    args["design"] = {"combinations": {"C": {"grid": ["training.epochs"]}}, "result": "@C"}
    plan = direct(p, args)
    first, second = plan.bindings
    assert first.run_hash == second.run_hash and first.group_path != second.group_path
    before = snapshot(p)
    with pytest.raises(ValueError, match="test"):
        p.experiments.publish(**args, ready={first.evaluate_id: "EVL-0001"})
    assert snapshot(p) == before
    saved = p.experiments.publish(**args)
    assert p.experiments.load(saved.reference).plan.summary["requires_test_approval"]
    with connection(p.registry.path, mode="ro") as db:
        assert db.execute("SELECT COUNT(*) FROM experiment_runs").fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM experiment_bindings").fetchone() == (2,)
    path = p.storage.resolve("artifacts", f"experiments/{saved.experiment_id}/plan.json")
    data = path.read_bytes()
    path.write_bytes(data.replace(b'"case_index":0', b'"case_index":1', 1))
    assert data != path.read_bytes()
    with pytest.raises(PublicationReferenceError):
        p.experiments.load(saved.experiment_id)


def test_atomic_recovery(case, monkeypatch):
    from transport_equilibrium.registry.repositories import experiments as sql
    from transport_equilibrium.registry.exceptions import RegistryOpenError

    p, args = case
    verify = sql.verify

    def interrupt(db, uid, pk, context, *, insert=False):
        verify(db, uid, pk, context, insert=insert)
        if insert:
            assert db.in_transaction
            raise InterruptedError

    with monkeypatch.context() as local:
        local.setattr(sql, "verify", interrupt)
        with pytest.raises(RegistryOpenError) as error:
            p.experiments.publish(**args, request_key="retry")
        assert isinstance(error.value.__cause__, InterruptedError)
    assert p.publications.status("retry").phase == "Published"
    with connection(p.registry.path, mode="ro") as db:
        for table in ("experiments", "experiment_runs", "experiment_bindings"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
    result = p.experiments.publish(**args, request_key="retry")
    assert result.plan_hash == direct(p, args).plan_hash
