"""All paired repeats and all contenders remain in the comparison."""

import pytest
from test_persistent_execution import args
from transport_equilibrium.storage import CorruptPackage


def test_all_conditions_and_pairs(tmp_path, monkeypatch):
    from test_flat_inspection import example
    from transport_equilibrium.training import Trainer
    p, _ = example(tmp_path)
    api = p.experiments
    raw = args(2)
    raw["condition"]["training"]["learning_rate"] = {"$vary": {"a": 0.001, "b": 0.004, "c": 0.001}}
    raw["design"] = {"combinations": {"G": {"grid": ["training.learning_rate"]}}, "result": "@G"}
    saved = api.publish(**raw)
    original = Trainer.fit
    def fail_one(self, pipeline):
        if self.learning_rate == 0.004 and pipeline.seed == 43:
            raise ValueError("failed repeat")
        return original(self, pipeline)
    with monkeypatch.context() as local:
        local.setattr(Trainer, "fit", fail_one)
        state = api.execute(saved.experiment_id)
        assert state.status == "PARTIAL", state.nodes
        with pytest.raises(CorruptPackage, match="Incomplete"):
            api.select(state.execution_id)
    final = api.resume(state.execution_id)
    assert final.status == "SUCCEEDED"
    decision = api.select(state.execution_id)
    spec = decision.specification
    assert len(spec["candidates"]) == 2 and spec["weight"] == [1, 2]
    assert all(len(c["repeats"]) == 2 for c in spec["candidates"])
    assert spec["selected"] == min((c["mean"], c["condition_hash"]) for c in spec["candidates"])[1]
    loser = spec["candidates"][-1]["repeats"][0]["evaluation"]["object_id"]
    path = p.storage.resolve("artifacts", f"evaluations/{loser}/evaluation.json")
    path.write_bytes(path.read_bytes()+b" ")
    with pytest.raises(ValueError):
        api.approve_test(decision.decision_id)
    assert api.decision(decision.decision_id).status == "WAITING_APPROVAL"


def test_v13(tmp_path, monkeypatch):
    from test_flat_inspection import example
    from transport_equilibrium.registry import migrations
    from transport_equilibrium.registry.exceptions import RegistryCompatibilityError
    scripts = migrations.load_scripts()
    with monkeypatch.context() as local:
        local.setattr(migrations, "load_scripts", lambda: scripts[:13])
        p, _ = example(tmp_path)
        exp = p.experiments.publish(**args())
        eid = p.experiments.start(exp.reference)
    assert p.experiments.execution(eid).status == "PENDING"
    with pytest.raises(RegistryCompatibilityError):
        p.experiments.resume(eid)
    with pytest.raises(RegistryCompatibilityError):
        p.experiments.select(eid)
    p.registry.migrations.apply()
    assert p.experiments.execution(eid).status == "PENDING"
