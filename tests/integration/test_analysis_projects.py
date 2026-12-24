"""EXP-004.1.1 uses only disposable projects, including the closed-file checks."""

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import sqlite3
import subprocess
import sys
from uuid import uuid4

import pytest

from test_artifact_reference_projects import snapshot, forbidden
from test_experiment_validation import EXAMPLES, settings
from test_flat_inspection import example, h5py
from transport_equilibrium.analysis import AnalysisDataset, AnalysisError
from transport_equilibrium.core.hashing import canonical_bytes
from transport_equilibrium.experiments import Repetitions
from transport_equilibrium.registry import migrations
from transport_equilibrium.registry.database import connection

MAX = 2**64-1


def grid(path):
    return {"combinations": {"G": {"grid": [path]}}, "result": "@G"}


def decoder():
    raw = deepcopy(EXAMPLES["decoder"]["condition"])
    raw["training"]["epochs"] = 1
    return raw


def counters(p):
    with connection(p.registry.path, mode="ro") as db:
        return tuple(db.execute("SELECT * FROM " + table).fetchall() for table in (
            "id_counters", "objects", "execution_nodes", "execution_attempts", "execution_outputs"))


def read(p, eid, monkeypatch):
    before = snapshot(p), counters(p)
    state = p.experiments.execution(eid)
    with monkeypatch.context() as m:
        m.setattr(sqlite3, "connect", forbidden)
        m.setattr(h5py, "File", forbidden)
        for service, names in ((p.models, ("info", "load")), (p.evaluations, ("load", "evaluate")),
                               (p.experiments, ("evaluate_test", "select", "approve_test", "execution"))):
            for name in names:
                m.setattr(type(service), name, forbidden)
        ds = AnalysisDataset.from_execution(state)
        assert ds == AnalysisDataset.from_execution(state)
        assert ds.observations() and ds.conditions() and ds.overview()
    assert before == (snapshot(p), counters(p))
    return ds


@pytest.fixture(scope="module")
def pending(tmp_path_factory):
    p, _ = example(tmp_path_factory.mktemp("pending"))
    c = decoder()
    c["model"]["scheme"]["decoder"] = "kan"
    c["evaluation"]["balance_atol"] = {"$vary": {"A": 1e-8, "B": 1e-6, "C": 1e-8}}
    saved = p.experiments.publish(question="A", condition=c, design=grid("evaluation.balance_atol"),
                                  repetitions=Repetitions(pairs=[(42, 100), (42, 101)]))
    return p, p.experiments.start(saved.reference)


def test_series_a(pending, monkeypatch):
    p, eid = pending
    before = snapshot(p)
    program = """
import sys
from transport_equilibrium import Project
from transport_equilibrium.analysis import AnalysisDataset
p = Project.open(sys.argv[1])
ds = AnalysisDataset.from_execution(p.experiments.execution(sys.argv[2]))
assert ds.status == "PENDING" and len(ds.observations()) == 6
assert "torch" not in sys.modules and "pandas" not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", program,
                    str(p.context.paths.project_root), eid], check=True)
    ds = read(p, eid, monkeypatch)
    assert snapshot(p) == before
    assert ds.execution_id == eid and ds.status == "PENDING" and ds.specification["question"] == "A"
    assert ds.experiment_id == ds.reference.object_id and ds.project_id == str(p.project_id)
    s = ds.overview()
    assert (s["positions"], s["conditions"], s["unique_runs"], s["operations"]) == (6, 2, 4, 10)
    assert s["training"]["statuses"] == {"PENDING": 2}
    assert s["evaluation"]["statuses"] == {"PENDING": 4}
    assert s["attempts"] == s["outputs"] == s["positions_with_evl"] == 0
    for condition in ds.conditions():
        assert condition.planned_pairs == ((42, 100), (42, 101)) and not condition.represented_pairs
        assert (condition.unique_model_seeds, condition.unique_shuffle_seeds) == (1, 2)
    for j in range(2):
        a, b, c = ds.observations()[j::2]
        assert a.key != c.key and a.run_hash == c.run_hash != b.run_hash
        assert a.training is b.training is c.training and a.evaluation is c.evaluation
        assert b.evaluation != a.evaluation and b.condition_hash != a.condition_hash
        assert a.group_path != c.group_path and a.choices != c.choices
        for i, row in enumerate((a, b, c)):
            assert ds.observation(case_index=i, repetition_index=j) is row
            assert row.key.case_index == i and row.key.repetition_index == j
            assert row.choices["evaluation.balance_atol"] == "ABC"[i]
            assert row.training.missing_reason == "PENDING"
            assert row.evaluation.verification == "NOT_CHECKED"
            assert row.evaluation.partition == "val" and row.evaluation.evaluation_key is None


def test_isolated(pending):
    p, eid = pending
    state = p.experiments.execution(eid)
    ds = AnalysisDataset.from_execution(state)
    row = ds.observations()[0]
    with pytest.raises(FrozenInstanceError):
        row.training.status = "FAILED"
    with pytest.raises(TypeError):
        row.choices["x"] = 1
    row.condition.to_dict()["condition"].clear()
    row.evaluation.procedure["evaluation"].clear()
    ds.overview()["training"].clear()
    ds.design.clear()
    object.__setattr__(state.experiment.plan.bindings[0].condition, "_document", b"{}")
    assert ds == AnalysisDataset.from_execution(p.experiments.execution(eid))
    for value, error in ((-1, ValueError), (False, TypeError), (1., TypeError), (6, KeyError)):
        with pytest.raises(error):
            ds.observation(case_index=value, repetition_index=0)
        with pytest.raises(error):
            ds.observation(case_index=0, repetition_index=value)


@pytest.fixture(scope="module")
def clean_state(pending):
    p, eid = pending
    return p.experiments.execution(eid)


@pytest.mark.parametrize("damage", ["missing", "extra", "type", "project", "scheme", "split", "plan",
                                    "duplicate", "seed", "origin", "hash", "role", "bool", "condition"])
def test_damage(clean_state, damage):
    state = deepcopy(clean_state)
    exp = state.experiment
    plan = exp.plan
    b = plan.bindings[0]
    if damage in ("missing", "extra"):
        state = replace(state, nodes=state.nodes[1:] if damage == "missing" else state.nodes*2)
    elif damage in ("type", "project", "scheme", "split"):
        config = exp.configuration
        source = config["sources"][b.load_id]
        if damage == "type":
            source["dataset"] = source["split"]
        elif damage == "project":
            source["split"]["project_id"] = str(uuid4())
        elif damage == "scheme":
            config["sources"][b.inspect_id]["scheme"]["content_hash"] = "0"*64
        else:
            source["split"]["manifest_sha256"] = "0"*64
        state = replace(state, experiment=replace(exp, _config=canonical_bytes(config)))
    elif damage == "duplicate":
        object.__setattr__(plan, "bindings", (b, b, *plan.bindings[2:]))
    elif damage == "role":
        object.__setattr__(b, "train_id", b.evaluate_id)
    elif damage == "plan":
        object.__setattr__(plan, "plan_hash", "0"*64)
    elif damage in ("origin", "condition"):
        doc = b.condition.to_dict()
        if damage == "origin":
            doc["origin"]["choices"].clear()
        else:
            doc["condition"]["training"]["epochs"] += 1
        object.__setattr__(b.condition, "_document", canonical_bytes(doc))
    else:
        field, value = {"seed": ("model_seed", 0), "bool": ("case_index", False),
                        "hash": ("run_hash", "1"*64)}[damage]
        object.__setattr__(b.run, field, value)
    with pytest.raises(AnalysisError) as error:
        AnalysisDataset.from_execution(state)
    assert error.value.reason
    if damage in ("duplicate", "role", "bool"):
        assert (error.value.case_index, error.value.repetition_index) == (0, 0)
    if damage == "role":
        assert error.value.node_id == b.evaluate_id


def test_series_b(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from transport_equilibrium.experiments.execution import _prepare
    from transport_equilibrium.training import LossWeights, Trainer
    p, split = example(tmp_path)
    api = p.experiments
    c = decoder()
    c["model"]["scheme"]["decoder"]["$vary"]["KAN_copy"] = "kan"
    pairs = [(0, 0), (MAX, MAX-1), (31, 101)]
    saved = api.publish(question="B", condition=c, design=EXAMPLES["decoder"]["design"],
                        repetitions=Repetitions(pairs=pairs))
    plan = api.load(saved.reference).plan
    b = plan.bindings[1]
    ops = {op.node_id: op for op in plan.operations}
    params = ops[b.train_id].parameters
    assert params["model"]["scheme"]["decoder"] == "kan"
    train = params["training"]
    fit = Trainer(epochs=1, learning_rate=train["learning_rate"],
                  weights=LossWeights(**train["loss"])).fit(_prepare(split, params))
    mdl = p.models.publish(fit)
    options = ops[b.evaluate_id].parameters["evaluation"]
    assert options.pop("requires_test_approval") is False
    evl = p.evaluations.publish(p.evaluations.evaluate(mdl.reference, **options))
    monkeypatch.setattr(Trainer, "fit", forbidden)
    state = api.execute(saved.reference, policy="reuse_only")
    ds = read(p, state.execution_id, monkeypatch)
    s = ds.overview()
    assert ds.status == "PARTIAL" and ds.policy == "reuse_only"
    assert (s["positions"], s["conditions"], s["unique_runs"], s["operations"]) == (9, 2, 6, 21)
    assert (s["positions_with_evl"], s["positions_without_evl"]) == (2, 7)
    assert (s["runs_with_evl"], s["runs_without_evl"]) == (1, 5)
    assert s["training"]["statuses"] == {"REUSED": 1, "FAILED": 5}
    assert s["evaluation"]["statuses"] == {"REUSED": 1, "BLOCKED": 5}
    assert s["training"]["unique_references"] == s["evaluation"]["unique_references"] == 1
    assert s["attempts"] == 7 and s["outputs"] == 2 and s["unique_trainings"] is None
    assert ds.conditions()[0].represented_pairs == (pairs[1],)
    assert not ds.conditions()[1].represented_pairs
    for i, row in enumerate(ds.observations()):
        assert (row.model_seed, row.shuffle_seed) == pairs[i % 3]
        if i in (1, 4):
            assert row.training.reference == mdl.reference and row.evaluation.reference == evl.reference
            assert row.training.training_id is None and row.training.last_attempt.status == "REUSED"
        else:
            assert ds.node(row.evaluation.blocked_by) is row.training
            assert "No compatible" in row.training.error
    raw = dict(question="Pinned", condition=c, design=EXAMPLES["decoder"]["design"],
               repetitions=Repetitions(pairs=pairs), ready={b.evaluate_id: evl.reference})
    pinned = api.publish(**raw)
    assert read(p, api.start(pinned.reference), monkeypatch).overview()["outputs"] == 0


def test_retry_and_waiting(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    p, _ = example(tmp_path)
    api = p.experiments
    c = settings()
    c["training"]["epochs"] = 1
    c["evaluation"] = {"partition": {"$vary": {"a": "val", "b": "val", "c": "test"}}}
    original = type(p.evaluations).evaluate

    def val_only(self, model, **kwargs):
        assert kwargs["partition"] == "val"
        return original(self, model, **kwargs)

    monkeypatch.setattr(type(p.evaluations), "evaluate", val_only)
    monkeypatch.setattr(type(api), "evaluate_test", forbidden)
    exp = api.publish(question="Mixed", condition=c, design=grid("evaluation.partition"),
                      repetitions=Repetitions(count=1, parent_seed=MAX))
    with monkeypatch.context() as local:
        def fail(self, model, **kwargs):
            assert kwargs["partition"] == "val"
            raise ValueError("temporary val error")
        local.setattr(type(p.evaluations), "evaluate", fail)
        state = api.execute(exp.reference)
    ds = read(p, state.execution_id, monkeypatch)
    a, b, waiting = ds.observations()
    assert a.training is b.training is waiting.training and a.training.status == "SUCCEEDED"
    assert a.evaluation.status == "FAILED" and "temporary val error" in a.evaluation.error
    assert ds.overview()["model_only"] == 3 and a.has_model_only and a.parent_seed == MAX
    assert waiting.evaluation.requires_test_approval and waiting.evaluation.status == "WAITING_APPROVAL"
    api.resume(ds.execution_id)
    current = read(p, ds.execution_id, monkeypatch)
    x, y, z = current.observations()
    assert x.evaluation is y.evaluation and x.evaluation.status == "SUCCEEDED"
    assert [t.status for t in x.evaluation.attempts] == ["FAILED", "SUCCEEDED"]
    assert x.evaluation.last_attempt.number == 2 and x.key == a.key and a.has_model_only
    assert z.evaluation.status == "WAITING_APPROVAL" and z.has_model_only
    other = api.execute(exp.reference, policy="reuse_only")
    reused = read(p, other.execution_id, monkeypatch)
    for left, right in zip(current.observations(), reused.observations(), strict=True):
        assert left.key != right.key and left.training.reference == right.training.reference
        assert left.evaluation.reference == right.evaluation.reference
    with connection(p.registry.path, mode="ro") as db:
        for table in ("selection_decisions", "test_results", "test_accesses"):
            assert db.execute("SELECT count(*) FROM "+table).fetchone() == (0,)
        assert db.execute("SELECT partition FROM evaluations").fetchall() == [("val",)]


def test_historical_read(tmp_path, monkeypatch):
    scripts = migrations.load_scripts()
    assert len(scripts) >= 14
    with monkeypatch.context() as local:
        local.setattr(migrations, "load_scripts", lambda: scripts[:13])
        p, _ = example(tmp_path)
        exp = p.experiments.publish(question="Earlier", condition=settings(), repetitions=Repetitions(pairs=[(0, MAX)]))
        eid = p.experiments.start(exp.reference)
    ds = read(p, eid, monkeypatch)
    assert ds.status == "PENDING" and ds.observations()[0].shuffle_seed == MAX
    with connection(p.registry.path, mode="ro") as db:
        assert db.execute("SELECT max(version) FROM schema_migrations").fetchone() == (13,)
