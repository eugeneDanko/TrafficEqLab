"""Real CPU fits and immutable read checks on disposable v13/v14 projects."""

from dataclasses import FrozenInstanceError, replace
import gc
import importlib.util
import shutil
import weakref

import pytest

from test_analysis_projects import decoder, grid, MAX, counters
from test_artifact_reference_projects import snapshot, forbidden
from test_experiment_validation import settings
from test_flat_inspection import example
from test_flat_loader import prepared
from transport_equilibrium import Project
from transport_equilibrium.analysis import AnalysisDataset, AnalysisError
from transport_equilibrium.analysis.summary.models import load_model_summaries
from transport_equilibrium.experiments import Repetitions
from transport_equilibrium.registry import migrations
from transport_equilibrium.registry.database import connection
from transport_equilibrium.training import Trainer


cpu = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="CPU fit requires PyTorch")


def flat():
    c = settings()
    c["training"].update(epochs=1, batch_size=3)
    return dict(question="Flat", condition=c, repetitions=Repetitions(pairs=[(42, 7)]))


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    p, _ = example(tmp_path_factory.mktemp("base"))
    return p.context.paths.project_root


@pytest.fixture
def project(template, tmp_path):
    return Project.open(shutil.copytree(template, tmp_path/"p"))


def index(state):
    return AnalysisDataset.from_execution(state)


def checked(p, ds, monkeypatch, *, calls, error=None):
    """The measured work starts after the execution has been read."""
    before = snapshot(p), counters(p)
    seen, alive = [], []
    original = type(p.models).info

    class Probe:
        def __init__(self, value):
            self.reference = value.reference
            self.provenance = value.provenance

    def track(self, ref):
        gc.collect()
        assert all(obj() is None for obj in alive)
        seen.append(ref)
        if error:
            raise error
        data = Probe(original(self, ref))
        alive.append(weakref.ref(data))
        return data

    with monkeypatch.context() as m:
        m.setattr(type(p.models), "info", track)
        m.setattr(Trainer, "fit", forbidden)
        for obj, methods in ((p.models, ("load", "publish", "recover")),
                             (p.evaluations, ("load", "evaluate", "publish")),
                             (p.experiments, ("execution", "load", "evaluate_test", "select", "resume"))):
            for name in methods:
                m.setattr(type(obj), name, forbidden)
        result = load_model_summaries(ds, p)
    gc.collect()
    assert all(obj() is None for obj in alive)
    assert seen == list(dict.fromkeys(r.training.reference for r in ds.observations() if r.training.reference))
    assert len(seen) == calls
    assert (snapshot(p), counters(p)) == before
    assert [u.key for u in result.positions] == [r.key for r in ds.observations()]
    assert result.reference == ds.reference and result.plan_hash == ds.plan_hash
    return result


def test_v13_and_foreign(project, tmp_path, monkeypatch):
    scripts = migrations.load_scripts()
    with monkeypatch.context() as local:
        local.setattr(migrations, "load_scripts", lambda: scripts[:13])
        p, _ = example(tmp_path/"v13")
        exp = p.experiments.publish(**flat())
        eid = p.experiments.start(exp.reference)
    ds = index(p.experiments.execution(eid))
    summary = checked(p, ds, monkeypatch, calls=0)
    use, = summary.positions
    assert (use.status, use.selection, use.verification, use.reason) == (
        "PENDING", "NO_OUTPUT", "NOT_CHECKED", "NO_OUTPUT")
    assert not summary.models and not summary.trainings and not summary.overview()["complete"]
    with connection(p.registry.path, mode="ro") as db:
        assert db.execute("SELECT max(version) FROM schema_migrations").fetchone() == (13,)
    monkeypatch.setattr(type(p.models), "info", forbidden)
    with pytest.raises(AnalysisError, match="Foreign project"):
        load_model_summaries(ds, project)
    with pytest.raises(AnalysisError):
        load_model_summaries(replace(ds, execution_id="other"), p)


@cpu
def test_a_manual(project, monkeypatch):
    p, api = project, project.experiments
    fit = Trainer(epochs=1).fit(prepared(p.splits.load("SPL-0001"), seed=42, shuffle_seed=7))
    mdl = p.models.publish(fit)
    exp = api.publish(**flat())
    plan = api.load(exp.reference).plan
    b, = plan.bindings
    options = next(op for op in plan.operations if op.node_id == b.evaluate_id).parameters["evaluation"]
    assert options.pop("requires_test_approval") is False
    evl = p.evaluations.publish(p.evaluations.evaluate(mdl.reference, **options))
    monkeypatch.setattr(Trainer, "fit", forbidden)
    for pin, expected in (({}, "AUTOMATIC"), ({b.train_id: mdl.reference}, "EXPLICIT_MODEL"),
                          ({b.evaluate_id: evl.reference}, "VIA_EVALUATION")):
        saved = api.publish(**flat(), ready=pin) if pin else exp
        eid = api.start(saved.reference, policy="reuse_only")
        old = index(api.execution(eid))
        assert not checked(p, old, monkeypatch, calls=0).models
        state = api.resume(eid)
        ds = index(state)
        result = checked(p, ds, monkeypatch, calls=1)
        use, = result.positions
        assert use.key == old.observations()[0].key and not old.observations()[0].training.reference
        assert use.status == "REUSED" and use.selection == expected and use.source_relation == "MANUAL"
        assert use.origin == {"kind": "manual"} and use.reference == mdl.reference
        assert use.training.training_id == fit.training_id and use.model.training_id == fit.training_id
        assert use.model.role == "best" and use.model.model_hash == mdl.model_hash
        assert use.training is result.trainings[(ds.project_id, fit.training_id)]
        assert result.models[mdl.reference] is use.model and result.position(use.key) is use
        assert use.training.best_epoch == 0 and use.training.best_val_mae_smp == fit.history[0].val.mae_smp
        assert use.training.seconds >= 0 and use.training.training["batch_size"] == 3
        assert (use.training.model_seed, use.training.shuffle_seed) == (42, 7)
        assert use.training.environment and use.training.versions and use.training.numerical_policy
        assert use.training.model["architecture"] == use.model.architecture == "flat-mlp-v1"
        assert use.verification == "VERIFIED" and not result.diagnostics
        s = result.overview()
        assert (s["confirmed_trainings"], s["new_trainings"], s["previous_trainings"]) == (1, 0, 1)
        assert not checked(p, old, monkeypatch, calls=0).trainings
    with connection(p.registry.path, mode="ro") as db:
        for table in ("trainings", "models", "evaluations"):
            assert db.execute("SELECT count(*) FROM "+table).fetchone() == (1,)
        assert not db.execute("SELECT * FROM test_disclosures").fetchall()


@cpu
def test_b_shared(project, monkeypatch):
    p, api = project, project.experiments
    c = decoder()
    c["model"]["scheme"]["decoder"] = "kan"
    c["evaluation"]["balance_atol"] = {"$vary": {"A": 1e-8, "B": 1e-6, "C": 1e-8}}
    saved = api.publish(question="Tolerances", condition=c, design=grid("evaluation.balance_atol"),
                        repetitions=Repetitions(pairs=[(42, 100)]))
    ds = index(api.execute(saved.reference, policy="force_new"))
    assert ds.overview()["evaluation"]["unique_references"] == 2
    result = checked(p, ds, monkeypatch, calls=1)
    assert result == checked(p, ds, monkeypatch, calls=1)
    a, b, c = result.positions
    assert a.training is b.training is c.training and a.model is b.model is c.model
    assert a.source_relation == "OWN" and a.status == "SUCCEEDED" and a.selection == "NEW"
    assert a.training.model["scheme"]["decoder"] == "kan" and a.model.epoch == 0
    assert a.origin["execution_id"] == ds.execution_id
    assert a.origin["attempt_id"] == ds.node(a.train_node_id).last_attempt.attempt_id
    s = result.overview()
    assert (s["positions"], s["unique_runs"], s["train_nodes"]) == (3, 2, 1)
    assert (s["verified_models"], s["new_trainings"], s["previous_trainings"]) == (1, 1, 0)
    assert s["source_by_training"] == {"OWN": 1} and s["selection_by_node"] == {"NEW": 1}
    with pytest.raises(FrozenInstanceError):
        a.training.model_seed = 0
    with pytest.raises(TypeError):
        result.models[a.reference] = None
    a.training.model["scheme"].clear()
    a.training.representation.clear()
    a.origin.clear()
    assert a.training.model["scheme"]["decoder"] == "kan" and a.origin["kind"] == "experiment"
    assert a.training.representation and not hasattr(a.training, "history")
    for ref, relation in ((saved.reference, "SAME_EXP"),
                          (api.fork(saved.experiment_id, question="Other").reference, "OTHER_EXP")):
        other = index(api.execute(ref, policy="reuse_only"))
        reused = checked(p, other, monkeypatch, calls=1)
        x = reused.positions[0]
        assert x.source_relation == relation and x.training == a.training
        assert x.key != a.key and x.origin == a.origin and x.selection == "AUTOMATIC"
        assert reused.overview()["new_trainings"] == 0
    for error in (PermissionError("temporary"), ModuleNotFoundError("torch")):
        failed = checked(p, ds, monkeypatch, calls=1, error=error)
        assert not failed.trainings and failed.diagnostics[0].verification == "NOT_CHECKED"
        assert failed.diagnostics[0].keys == tuple(u.key for u in result.positions)
    assert checked(p, ds, monkeypatch, calls=1) == result


@cpu
def test_c_partial(project, monkeypatch):
    from transport_equilibrium.experiments.execution import _prepare
    from transport_equilibrium.training import LossWeights
    p, api = project, project.experiments
    c = decoder()
    c["model"]["scheme"]["decoder"]["$vary"]["KAN_copy"] = "kan"
    pairs = [(0, 0), (MAX, MAX-1), (31, 101)]
    saved = api.publish(question="Partial", condition=c, design=grid("model.scheme.decoder"),
                        repetitions=Repetitions(pairs=pairs))
    plan = api.load(saved.reference).plan
    b = plan.bindings[1]
    ops = {op.node_id: op for op in plan.operations}
    params = ops[b.train_id].parameters
    train = params["training"]
    fit = Trainer(epochs=1, learning_rate=train["learning_rate"],
                  weights=LossWeights(**train["loss"])).fit(_prepare(p.splits.load("SPL-0001"), params))
    mdl = p.models.publish(fit)
    options = ops[b.evaluate_id].parameters["evaluation"]
    options.pop("requires_test_approval")
    p.evaluations.publish(p.evaluations.evaluate(mdl.reference, **options))
    ds = index(api.execute(saved.reference, policy="reuse_only"))
    assert ds.status == "PARTIAL"
    result = checked(p, ds, monkeypatch, calls=1)
    s = result.overview()
    assert (s["positions"], s["verified_positions"], s["positions_without_mdl"]) == (9, 2, 7)
    assert s["confirmed_trainings"] == 1 and not s["new_trainings"] and not s["complete"]
    assert result.positions[1].training is result.positions[4].training
    t = result.positions[1].training
    assert (t.model_seed, t.shuffle_seed) == pairs[1]
    assert all(u.reason == "NO_OUTPUT" for u in result.positions if not u.model)


@cpu
def test_mixed_retry_and_damage(project, monkeypatch, tmp_path):
    p, api = project, project.experiments
    raw = flat()
    raw["repetitions"] = Repetitions(pairs=[(0, 0), (1, 2)])
    raw["condition"]["evaluation"] = {"partition": {"$vary": {"a": "val", "b": "test"}}}
    raw["design"] = grid("evaluation.partition")
    exp = api.publish(**raw)
    eid = api.start(exp.reference, policy="force_new")
    with monkeypatch.context() as local:
        def fail(*args, **kwargs):
            raise ValueError("unavailable")
        local.setattr(Trainer, "fit", fail)
        assert not api.resume(eid).outputs
    with monkeypatch.context() as local:
        local.setattr(type(p.evaluations), "evaluate", fail)
        ds = index(api.resume(eid))
    assert [r.evaluation.status for r in ds.observations()] == ["FAILED"]*2+["WAITING_APPROVAL"]*2
    assert all(len(r.training.attempts) == 2 for r in ds.observations())
    good = checked(p, ds, monkeypatch, calls=2)
    assert good.overview()["new_trainings"] == 2 and good.overview()["verified_positions"] == 4
    first = good.positions[0]
    assert (first.training.model_seed, first.training.shuffle_seed) == (0, 0)
    fresh = checked(p, index(api.execute(exp.reference, policy="force_new")), monkeypatch, calls=2)
    assert fresh.positions[0].training.training_id != first.training.training_id
    assert fresh.positions[0].model.weights_sha256 == first.model.weights_sha256
    assert checked(p, ds, monkeypatch, calls=2) == good
    copied = Project.open(shutil.copytree(p.context.paths.project_root, tmp_path/"damaged"))
    path = copied.storage.resolve("artifacts", f"models/{first.model.model_id}/bundle/weights.f64")
    data = path.read_bytes()
    for payload in (data[:-1], None):
        if payload is None:
            path.unlink()
        else:
            path.write_bytes(payload)
        partial = checked(copied, ds, monkeypatch, calls=2)
        s = partial.overview()
        assert (s["verified_positions"], s["unverified_positions"], s["verified_models"]) == (2, 2, 1)
        assert s["new_trainings"] == 1 and not s["all_outputs_verified"]
        assert partial.positions[1] == good.positions[1]
        issue, = partial.diagnostics
        assert issue.keys == (first.key, good.positions[2].key) and issue.reference == first.reference
        assert (issue.stage, issue.reason, issue.verification) == ("files", "integrity_error", "NOT_CHECKED")
        assert issue.detail and partial.positions[0].status == "SUCCEEDED"
        assert partial.positions[0].model is None and not partial.positions[0].training
    path.write_bytes(data)
    assert checked(copied, ds, monkeypatch, calls=2) == good
