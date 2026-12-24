"""Disposable persistent plans. No real data or automatic test access."""

import shutil
import pytest

from test_flat_inspection import example, SplitSpec
from test_flat_loader import prepared
from test_experiment_validation import settings
from transport_equilibrium import Project
from transport_equilibrium.experiments import Repetitions
from transport_equilibrium.registry import migrations
from transport_equilibrium.registry.exceptions import RegistryCompatibilityError
from transport_equilibrium.training import Trainer

pytest.importorskip("torch")


def args(count=1):
    condition = settings()
    condition["training"].update(epochs=1, batch_size=3)
    return dict(question="Trial", condition=condition,
                repetitions=Repetitions(pairs=[(42+i, 7) for i in range(count)]))


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    p, _ = example(tmp_path_factory.mktemp("persist"))
    saved = p.experiments.publish(**args())
    return p.context.paths.project_root, saved


@pytest.fixture
def case(published, tmp_path):
    root, saved = published
    return Project.open(shutil.copytree(root, tmp_path/"p")), saved


def check(state, expected):
    assert state.status == "SUCCEEDED", state.nodes
    assert len(state.outputs) == 2
    assert all(n.status == expected for n in state.nodes if n.reference)


def test_policies(case, monkeypatch):
    p, saved = case
    api = p.experiments
    empty = api.execute(saved.reference, policy="reuse_only")
    assert empty.status == "FAILED" and not empty.outputs
    assert "No compatible" in empty.attempts[0].error
    first = api.execute(saved.experiment_id, policy="force_new")
    check(first, "SUCCEEDED")
    assert api.execution(first.execution_id) == first
    other = api.execute(saved.reference, policy="force_new")
    check(other, "SUCCEEDED")
    assert set(first.outputs.values()).isdisjoint(other.outputs.values())
    monkeypatch.setattr(Trainer, "fit", lambda *_: pytest.fail("unexpected training"))
    for policy in ("reuse_only", "reuse_if_available"):
        repeated = api.execute(saved.reference, policy=policy)
        check(repeated, "REUSED")
        assert repeated.outputs == first.outputs and repeated.execution_id != first.execution_id


def test_manual_and_test(case, monkeypatch):
    p, saved = case
    split = p.splits.load("SPL-0001")
    manual = p.models.publish(Trainer(epochs=1).fit(prepared(split)))
    api = p.experiments
    monkeypatch.setattr(Trainer, "fit", lambda *_: pytest.fail("unexpected training"))
    result = api.execute(saved.reference)
    assert result.status == "SUCCEEDED", result.nodes
    assert result.attempts[0].status == "REUSED" and manual.reference in result.outputs.values()
    raw = args()
    raw["condition"]["evaluation"] = {"partition": "test"}
    waiting = api.execute(api.publish(**raw).reference)
    assert waiting.status == "WAITING_APPROVAL" and not waiting.outputs
    spec = SplitSpec("different", split.dataset_id, "random_problem", split.spec.seed,
                     counts=dict(train=4, val=2, test=2))
    preview = p.splits.preview(spec)
    new = p.splits.publish(preview, audit=p.splits.audit(preview), request_key="another")
    raw = args()
    raw["condition"]["data"]["split_id"] = str(new.split_id)
    foreign = api.execute(api.publish(**raw).reference, policy="reuse_only")
    assert not foreign.outputs and foreign.status == "FAILED"


def test_v12(tmp_path, monkeypatch):
    scripts = migrations.load_scripts()
    with monkeypatch.context() as local:
        local.setattr(migrations, "load_scripts", lambda: scripts[:12])
        p, _ = example(tmp_path)
        exp = p.experiments.publish(**args())
    assert p.experiments.load(exp.reference).plan_hash == exp.plan_hash
    with pytest.raises(RegistryCompatibilityError):
        p.experiments.start(exp.reference)
    p.registry.migrations.apply()
    eid = p.experiments.start(exp.reference)
    assert p.experiments.execution(eid).status == "PENDING"
