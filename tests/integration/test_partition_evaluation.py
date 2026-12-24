"""Full coverage, source identity, independence of ordering and clean inference."""

from dataclasses import replace
import json
import subprocess
import sys

import pytest

from test_flat_training import trained, published, np, torch
from test_graph_pipeline import mixed
from transport_equilibrium.evaluation import evaluate
from transport_equilibrium.pipelines import load_model
from transport_equilibrium.splitting import DatasetView


def test_val_and_export(trained, tmp_path, monkeypatch):
    result, path, pipe = trained
    split = pipe.data.split
    loaded = load_model(path)
    report = evaluate(loaded, split, batch_size=1)
    expected = result.history[result.best_epoch].val.mae_smp
    assert report.summary["mae_smp"] == pytest.approx(expected)
    assert report.summary["samples"] == 2 and report.summary["edges"] == 8
    assert [s["sample_id"] for s in report.samples] == list(map(str, split.val.sample_ids))
    assert report.summary["gap_count"] == 0
    assert all(s["physics"]["gap_reason"] for s in report.samples)
    file = report.save(tmp_path/"report.json")
    assert json.loads(file.read_bytes()) == report.to_dict()
    before = file.read_bytes()
    with pytest.raises(FileExistsError):
        report.save(file)
    assert file.read_bytes() == before
    with pytest.raises(ValueError):
        evaluate(loaded, split, partition="test")
    assert evaluate(loaded, split, partition="test", allow_test=True).summary["samples"] == len(split.test)
    original = DatasetView.iter_batches

    def reversed_rows(view, **kw):
        for rows in original(view, **kw):
            yield rows[::-1]

    monkeypatch.setattr(DatasetView, "iter_batches", reversed_rows)
    again = evaluate(result.predictor, split, batch_size=4)
    for key in ("mae_smp", "mae_edge", "rmse_smp", "rmse_edge", "mae_load_smp"):
        assert again.summary[key] == pytest.approx(report.summary[key], abs=1e-10)
    assert [s["sample_id"] for s in again.samples] == [s["sample_id"] for s in report.samples]


def test_fresh_process(trained, published, tmp_path):
    result, folder, pipe = trained
    p, split = published
    code = """
import sys
from transport_equilibrium import Project
from transport_equilibrium.evaluation import evaluate
from transport_equilibrium.pipelines import load_model
model = load_model(sys.argv[1], expected_hash=sys.argv[2])
split = Project.open(sys.argv[3]).splits.load(sys.argv[4])
report = evaluate(model, split, batch_size=1)
assert not any(k.startswith('transport_equilibrium.training') for k in sys.modules)
print(report.summary['mae_smp'])
"""
    value = subprocess.check_output([sys.executable, "-I", "-B", "-c", code, str(folder),
                                     result.predictor.model_hash, str(p.context.paths.project_root),
                                     str(split.split_id)], cwd=tmp_path, text=True)
    assert float(value) == pytest.approx(result.history[result.best_epoch].val.mae_smp)


def test_integrity(trained, mixed, monkeypatch):
    result, path, pipe = trained
    split = pipe.data.split
    model = load_model(path)
    with pytest.raises(ValueError, match="split mismatch"):
        evaluate(model, mixed[1])
    with torch.no_grad():
        next(model.model.parameters()).view(-1)[0] += 1
    with pytest.raises(ValueError, match="weights"):
        evaluate(model, split)
    model = load_model(path)
    first, last = split.val.read_positions([0, 1])
    for rows in ((), (first,), (first, first), (first, split.train[0]),
                 (first, replace(last, equilibrium_flow=last.equilibrium_flow[::-1].copy()+3))):
        monkeypatch.setattr(DatasetView, "iter_batches", lambda view, **kw: iter((rows,)))
        with pytest.raises(ValueError):
            evaluate(model, split)


def test_invalid_edge_map_or_weights_changed_during_forward(trained, monkeypatch):
    _, path, pipe = trained
    model = load_model(path)
    split = pipe.data.split
    from transport_equilibrium.dataloading import torch_backend
    original = torch_backend.convert

    def corrupt(*args, **kw):
        b = original(*args, **kw)
        return replace(b, mapping=replace(b.mapping, edge_ids=b.mapping.edge_ids.flip(0)))

    with monkeypatch.context() as local:
        local.setattr(torch_backend, "convert", corrupt)
        with pytest.raises(ValueError, match="edge mapping"):
            evaluate(model, split)

    def mutation(module, inputs, output):
        assert not module.training and not torch.is_grad_enabled()
        next(module.parameters()).view(-1)[0] += 1
    hook = model.model.register_forward_hook(mutation)
    with pytest.raises(ValueError, match="hooks"):
        evaluate(model, split)
    hook.remove()
    original_batches = DatasetView.iter_batches

    def change(view, **kwargs):
        for rows in original_batches(view, **kwargs):
            yield rows
            with torch.no_grad():
                next(model.model.parameters()).view(-1)[0] += 1

    monkeypatch.setattr(DatasetView, "iter_batches", change)
    with pytest.raises(ValueError, match="weights"):
        evaluate(model, split)


def test_same_weights_different_activation(trained):
    _, path, pipe = trained
    model = load_model(path)
    model.model.layers[1] = torch.nn.ReLU()
    with pytest.raises(ValueError, match="activation"):
        evaluate(model, pipe.data.split, partition="test", allow_test=True)
