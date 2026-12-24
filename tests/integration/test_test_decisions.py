"""Confirmatory evaluation on disposable fixtures only."""

import shutil
from types import SimpleNamespace as Record

import pytest

from test_persistent_execution import args, published
from transport_equilibrium import Project
from transport_equilibrium.artifacts.experiments.choice import guard, ranking
from transport_equilibrium.artifacts.evaluations import service as evl
from transport_equilibrium.registry.database import connection
from transport_equilibrium.storage import CorruptPackage


@pytest.fixture(scope="module")
def decided(published):
    project, saved = published
    p = Project.open(project)
    api = p.experiments
    state = api.execute(saved.experiment_id)
    assert state.status == "SUCCEEDED", state.nodes
    return project, api.select(state.execution_id)


@pytest.fixture
def case(decided, tmp_path):
    root, decision = decided
    return Project.open(shutil.copytree(root, tmp_path/"p")), decision


def test_access(case, monkeypatch):
    p, decision = case
    api, did = p.experiments, decision.decision_id
    original = evl.evaluate
    calls = []
    def probe(*a, **kw):
        assert kw["partition"] == "test" and kw["allow_test"]
        assert api.decision(did).status == "DISCLOSED"
        with connection(p.registry.path, mode="ro") as db:
            assert db.execute("SELECT COUNT(*) FROM test_accesses").fetchone() == (1,)
        calls.append(True)
        return original(*a, **kw)
    monkeypatch.setattr(evl, "evaluate", probe)
    assert decision.status == "WAITING_APPROVAL"
    with pytest.raises(PermissionError):
        api.evaluate_test(did)
    assert api.approve_test(did).status == "APPROVED" and calls == []
    result, = api.evaluate_test(did)
    assert result.report.to_dict()["partition"] == "test" and calls == [True]
    assert api.decision(did).status == "COMPLETED"
    with pytest.raises(CorruptPackage):
        p.evaluations.load(result.reference)
    with pytest.raises(CorruptPackage):
        p.evaluations.publish(result.bound)
    reopened = Project.open(p.context.paths.project_root)
    repeated, = reopened.experiments.evaluate_test(did)
    assert repeated.reference == result.reference and calls == [True]
    different = api.select(decision.execution_id, batch_size=3)
    api.approve_test(different.decision_id)
    with pytest.raises(PermissionError):
        api.evaluate_test(different.decision_id)
    assert calls == [True]


def test_interrupted_access(case, monkeypatch):
    p, decision = case
    api, did = p.experiments, decision.decision_id
    api.approve_test(did)
    def stop(*a, **kw):
        raise InterruptedError
    monkeypatch.setattr(evl, "evaluate", stop)
    with pytest.raises(InterruptedError):
        api.evaluate_test(did)
    api = Project.open(p.context.paths.project_root).experiments
    assert api.decision(did).status == "DISCLOSED"
    with pytest.raises(PermissionError):
        api.evaluate_test(did)


def test_paired_ranking():
    one, two = ("1", "2"), ("3", "4")
    values = {"b": {one: {"mae_smp": 2.}, two: {"mae_smp": 0.}}, "a": {two: {"mae_smp": 1.}}}
    with pytest.raises(CorruptPackage):
        ranking(values, [one, two])
    values["a"][one] = {"mae_smp": 1.}
    scores = ranking(values, [one, two])
    assert [s["condition_hash"] for s in scores] == ["a", "b"] and scores[0]["mean"] == 1.


def test_transitive():
    class View(list):
        @property
        def sample_ids(self):
            return [r.sample_id for r in self]

        def iter_metadata(self):
            return iter(self)

    class Split(Record):
        def __len__(self):
            return sum(map(len, (self.train, self.val, self.test)))

    def row(i):
        return Record(sample_id=i, problem_hash=str(i), sample_hash=str(i), pair_id=None, network_hash=str(i))

    def source(i):
        return Split(train=View([row(i)]), val=View([row(i+1)]), test=View([row(i+2)]),
                     spec=Record(effective_keys=("network_hash",)))

    a, b, c = source(1), source(4), source(7)
    splits = dict(a=a, b=b, c=c)
    a.test[0].pair_id = b.test[0].pair_id = "paired"
    b.test[0].problem_hash = c.test[0].problem_hash
    assert guard(splits, "a")
    for field in ("problem_hash", "sample_hash", "network_hash"):
        value = getattr(b.train[0], field)
        setattr(b.train[0], field, getattr(c.test[0], field))
        with pytest.raises(PermissionError):
            guard(splits, "a")
        setattr(b.train[0], field, value)
