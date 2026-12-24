"""An installed pipeline running on a real eight-member disposable DS and SPL."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from test_flat_inspection import published, np
from test_flat_loader import prepared, Proxy
from transport_equilibrium.generation import BprSpec, GraphSpec, generate_bpr, generate_graph
from transport_equilibrium.pipelines import load_model
from transport_equilibrium.splitting import DatasetView
from transport_equilibrium.training import LossWeights, Trainer

torch = pytest.importorskip("torch")


def explicit():
    g = generate_graph(GraphSpec("grid", rows=1, cols=3), seed=42)
    p = generate_bpr(g, BprSpec(capacity=60., symmetric=False), seed=42)
    q = np.zeros((3, 3))
    q[0, 2] = 15
    return SimpleNamespace(graph=g, profile=p), q


@pytest.fixture(scope="module")
def trained(published, tmp_path_factory):
    _, split = published
    pipe = prepared(split, adapter=Proxy(), seed=2**64-1)
    result = Trainer(epochs=3, learning_rate=.01, weights=LossWeights(1, 8, .3)).fit(pipe)
    root = tmp_path_factory.mktemp("results")
    path = result.save(root/"best")
    return result, path, pipe


def test_best_epoch_and_complete_validation(trained, published):
    result, path, pipe = trained
    _, split = published
    best = min(result.history, key=lambda e: e.val.mae_smp)
    assert best.epoch == result.best_epoch
    assert all(e.train.count == 4 and e.val.count == 2 for e in result.history)
    model = result.predictor
    assert not model.model.training
    errors = []
    for sample in split.val.iter_samples():
        y = model.predict(sample.network, sample.demand)
        errors.append(np.abs(y-sample.equilibrium_flow).mean())
    assert np.mean(errors) == pytest.approx(best.val.mae_smp)
    assert model.metadata["source"]["split_hash"] == split.split_hash
    restored = load_model(path, expected_hash=model.model_hash)
    net, q = explicit()
    np.testing.assert_array_equal(restored.predict(net, q), model.predict(net, q))
    np.testing.assert_array_equal(restored.predict(net, q*0), np.zeros(4))
    with pytest.raises(FileExistsError):
        result.save(path)
    with pytest.raises(ValueError):
        load_model(path, expected_hash="0"*64)
    print("SPL", split.split_id, split.split_hash, "history", result.history, "best", best.epoch)


def test_clean_restore(trained, tmp_path):
    result, path, _ = trained
    dest = shutil.copytree(path, tmp_path/"export")
    net, q = explicit()
    y = result.predictor.predict(net, q)
    code = """
import json, sys
from types import SimpleNamespace
import numpy as np
from transport_equilibrium.generation import BprSpec, GraphSpec, generate_bpr, generate_graph
from transport_equilibrium.pipelines import load_model
g = generate_graph(GraphSpec("grid", rows=1, cols=3), seed=42)
p = generate_bpr(g, BprSpec(capacity=60., symmetric=False), seed=42)
q = np.zeros((3,3))
q[0,2] = 15
model = load_model("export", expected_hash=sys.argv[1])
print(json.dumps(model.predict(SimpleNamespace(graph=g, profile=p), q).tolist()))
assert not any(k.startswith("transport_equilibrium.training") for k in sys.modules)
"""
    raw = subprocess.check_output([sys.executable, "-I", "-B", "-c", code, result.predictor.model_hash],
                                  cwd=tmp_path, text=True)
    np.testing.assert_array_equal(json.loads(raw), y)
    assert set(tmp_path.iterdir()) == {dest}


def test_controls(trained, tmp_path):
    result, path, _ = trained
    dest = shutil.copytree(path, tmp_path/"copy")
    weights = dest/"weights.f64"
    orig = weights.read_bytes()
    for data in (orig[:-1], bytes([orig[0]^1])+orig[1:]):
        weights.write_bytes(data)
        with pytest.raises(ValueError):
            load_model(dest)
    weights.write_bytes(orig)
    doc = dest/"model.json"
    doc.write_bytes(doc.read_bytes()+b" ")
    with pytest.raises(ValueError):
        load_model(dest)
    for section, key, wrong in (("adapter", "format", "unknown"), ("scheme", "version", 10),
                                ("data_spec", "width", 99), ("transform", "count", 100)):
        meta = result.predictor.metadata
        meta[section][key] = wrong
        raw = json.dumps(meta, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        doc.write_bytes(raw)
        (dest/"model.sha256").write_text(hashlib.sha256(raw).hexdigest(), encoding="ascii")
        with pytest.raises(ValueError):
            load_model(dest)
    foreign = tmp_path/"foreign"
    foreign.mkdir()
    (foreign/"old").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        result.save(foreign)
    assert (foreign/"old").read_bytes() == b"keep"


def test_validation_does_not_change_train(trained, published, monkeypatch):
    prior, _, _ = trained
    _, split = published
    original = DatasetView.read_positions

    def change(view, positions):
        assert view.partition != "test"
        samples = original(view, positions)
        if view.partition == "val":
            return tuple(replace(s, equilibrium_flow=s.equilibrium_flow+1000, diagnostics={}) for s in samples)
        return samples

    monkeypatch.setattr(DatasetView, "read_positions", change)
    pipe = prepared(split, seed=2**64-1)
    new = Trainer(epochs=3, learning_rate=.01, weights=LossWeights(1, 8, .3)).fit(pipe)
    assert prior.predictor.transform == new.predictor.transform
    assert [r.train for r in new.history] == [r.train for r in prior.history]
    assert [r.val for r in new.history] != [r.val for r in prior.history]


def test_best_restores_first_tie(trained, monkeypatch):
    from transport_equilibrium.training import trainer

    _, _, pipeline = trained

    def controlled(model, data, partition, epoch, weights, optimizer=None):
        if partition == "train":
            with torch.no_grad():
                next(model.parameters()).fill_(epoch+1.)
        value = (1., 1., 2.)[epoch]
        return trainer.EpochResult(len(getattr(data.split, partition)), value, value, value, value, value)

    monkeypatch.setattr(trainer, "_pass", controlled)
    result = Trainer(epochs=3).fit(pipeline)
    assert result.best_epoch == 0
    assert (next(result.predictor.model.parameters()) == 1.).all()
