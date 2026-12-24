"""CPU spike. Only numerical model checks need the optional torch dependency."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
script = Path(__file__).resolve().parents[2] / "prototypes" / "flat_cpu.py"
flat = SimpleNamespace(**runpy.run_path(str(script)))
perm = np.array([4, 1, 0, 5, 3, 2])


@pytest.fixture
def torch():
    if find_spec("torch") is None:
        pytest.skip("optional CPU prototype requires PyTorch")
    import torch

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(flat.SEED)
        yield torch


def shuffled(case):
    x = case.inputs
    inputs = replace(x, arcs=x.arcs[perm], edge_id=x.edge_id[perm], bpr=x.bpr[perm])
    return replace(case, inputs=inputs, target=case.target[perm])


def test_lazy_import_even_without_torch(tmp_path):
    config = Path("configs/project/default.json")
    (tmp_path / config.parent).mkdir(parents=True)
    (tmp_path / config).write_bytes((script.parents[1] / config).read_bytes())
    before = set(tmp_path.rglob("*"))
    code = """
import sys, runpy
from pathlib import Path
from transport_equilibrium import Project
root = Path(sys.argv[2])
Project.open(root)
ns = runpy.run_path(sys.argv[1])
ns['encode'](ns['example'](100).inputs)
assert 'torch' not in sys.modules
sys.modules['torch'] = None
try:
    ns['build_model']()
except RuntimeError as err:
    assert 'optional PyTorch' in str(err)
else:
    raise AssertionError('missing backend was not diagnosed')
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code, str(script), str(tmp_path)], check=True)
    assert set(tmp_path.rglob("*")) == before


def test_complete_demand_and_directional_bpr():
    a, b = [flat.example(t).inputs for t in (100, 900)]
    for axis in (0, 1):
        np.testing.assert_array_equal(a.q.sum(axis=axis), b.q.sum(axis=axis))
    np.testing.assert_array_equal(a.q > 0, b.q > 0)
    v, c, ids = flat.encode(a)
    assert v.shape == (40,)
    np.testing.assert_allclose(v[:16], [0, .9, .1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, .1, .9, 0])
    np.testing.assert_array_equal(np.flatnonzero(v != flat.encode(b)[0]), [1, 2, 13, 14])
    np.testing.assert_array_equal(ids, np.arange(6))
    np.testing.assert_array_equal(c, [800, 900, 1000, 1100, 1200, 1300])
    np.testing.assert_allclose(v[16:].reshape(6, 4) * [10, 1000, 1, 4], a.bpr)
    for k in range(4):
        other = a.bpr.copy()
        other[1, k] += 1
        changed = flat.encode(replace(a, bpr=other))[0]
        np.testing.assert_array_equal(np.flatnonzero(v != changed), [20+k])


def test_topology_and_index_contract():
    x = flat.example(100).inputs
    star = np.array([[0, 1], [1, 0], [0, 2], [2, 0], [0, 3], [3, 0]])
    for wrong in (star, x.arcs[:, ::-1], x.arcs[perm]):
        with pytest.raises(ValueError, match="Indexed topology"):
            flat.encode(replace(x, arcs=wrong))
    for ids in ([0, 1, 2, 2, 4, 5], np.arange(1, 7), np.arange(6.0), [True]*6):
        with pytest.raises(ValueError, match="edge_id"):
            flat.encode(replace(x, edge_id=ids))
    for key in ("origins", "destinations"):
        with pytest.raises(ValueError, match=key):
            flat.encode(replace(x, **{key: (0, 2, 1, 3)}))


@pytest.mark.parametrize("field, row, column, value", [
    ("q", 1, 1, 1), ("q", 0, 1, -1), ("q", 1, 0, np.nan),
    ("bpr", 1, 0, 0), ("bpr", 2, 1, 0), ("bpr", 3, 2, -.1),
    ("bpr", 5, 3, .9), ("bpr", 3, 0, np.inf),
])
def test_invalid_numbers(field, row, column, value):
    x = flat.example(100).inputs
    getattr(x, field)[row, column] = value
    with pytest.raises(ValueError, match=field.upper()):
        flat.encode(x)


def test_wrong_dimensions():
    x = flat.example(100).inputs
    for field in ("q", "arcs", "edge_id", "bpr"):
        with pytest.raises(ValueError):
            flat.encode(replace(x, **{field: getattr(x, field)[:-1]}))


def test_units_loss_gradient_and_inverse_order(torch):
    case = shuffled(flat.example(100))
    _, cap, ids = flat.batch([case.inputs])
    load = torch.tensor([[2., .5, .25, 1., 0., 1.5]], dtype=torch.float64, requires_grad=True)
    flow = flat.physical(load, cap, ids)
    expected = np.array([1600., 450., 250., 1100., 0., 1950.])
    np.testing.assert_array_equal(flow.detach().numpy()[0], expected[perm])
    error = flat.loss(flow, [case.target])
    difference = expected - np.array([1000, 0, 100, 100, 0, 1000])
    assert error.item() == pytest.approx((difference**2).mean())
    error.backward()
    np.testing.assert_allclose(load.grad.numpy()[0], 2 * difference * cap.numpy()[0] / 6)
    for target in (None, [-1]*6, [np.inf]*6, [0]*5):
        with pytest.raises(ValueError, match="target|nonnegative"):
            flat.loss(flow, [target])


def test_prediction_without_labels_and_eval_batch(torch):
    a, b = flat.example(100), flat.example(900)
    other = replace(a, target=b.target, diagnostics={"max_load": 999, "relative_gap": 99, "iterations": 11})
    cases = [a, b, shuffled(b), other, flat.Case(a.inputs)]
    model = flat.build_model().eval()
    tensors = flat.batch([c.inputs for c in cases])
    with torch.no_grad():
        flows = flat.predict(model, tensors)
        singles = torch.cat([flat.predict(model, flat.batch([c.inputs])) for c in cases])
    assert flows.shape == (5, 6) and torch.isfinite(flows).all() and (flows >= 0).all()
    torch.testing.assert_close(flows, singles, rtol=1e-12, atol=1e-10)
    torch.testing.assert_close(flows[2], flows[1][perm])
    for i in (3, 4):
        assert all(torch.equal(t[0], t[i]) for t in tensors)
        assert torch.equal(flows[0], flows[i])
    torch.testing.assert_close(flat.loss(flows[1:2], [b.target]), flat.loss(flows[2:3], [cases[2].target]))


def test_feature_paths_with_control_weights(torch):
    model = flat.build_model()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model[0].weight[0, 1] = 1  # Q[0, 1]
        model[0].weight[1, 20] = 1  # t0 of reverse arc
        model[2].weight[0, 0] = model[2].weight[1, 1] = 1
        x = flat.example(100).inputs
        roads = x.bpr.copy()
        roads[1, 0] += 1
        flows = flat.predict(model, flat.batch([x, flat.example(900).inputs, replace(x, bpr=roads)]))
    assert torch.nonzero(flows[0] != flows[1]).flatten().tolist() == [0]
    assert torch.nonzero(flows[0] != flows[2]).flatten().tolist() == [1]


def test_real_step_and_replay(torch):
    report = flat.run()
    assert report == flat.run()
    assert report["device"] == "cpu" and report["width"] == 40
    assert len(report["grad_norms"]) == 4
    for value in [report["mse_before"], report["max_weight_change"], *report["grad_norms"]]:
        assert np.isfinite(value) and value > 0
    assert np.isfinite(report["road_flow"]).all()
