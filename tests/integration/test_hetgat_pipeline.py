"""Directional V/R on real published flat-compatible and mixed-size splits."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from test_graph_pipeline import (mixed, published, chain, pack, exercise, inspect_model, prepare_model,
                                 load_model, np, torch)
from transport_equilibrium.models import HetGATArchitecture
from transport_equilibrium.models.common.adapters import HeterogeneousGraphAdapter
from transport_equilibrium.training import LossWeights
from transport_equilibrium.training.trainer import _pass


def pipeline(split, variant, **options):
    arch = HetGATArchitecture()
    scheme = arch.create_scheme(variant=variant, **options)
    return prepare_model(split=split, architecture=arch, scheme=scheme, batch_size=4,
                         adapter=HeterogeneousGraphAdapter())


@pytest.mark.parametrize("variant", ["A", "B"])
def test_fixed_destinations(published, mixed, variant, tmp_path):
    arch = HetGATArchitecture()
    report = inspect_model(split=mixed[1], architecture=arch, scheme=arch.create_scheme(variant=variant))
    assert not report.ok and any(i.reason == "topology_hash" for i in report.issues)
    pipe = pipeline(published[1], variant, order="RV" if variant == "B" else "VR")
    with pytest.raises(ValueError):
        pack(pipe.data, chain(4))
    x = chain(3)
    batch = pack(pipe.data, x).model_inputs
    np.testing.assert_array_equal(batch.features[:, :3], x.demand/1000)
    assert (batch.volume is None) == (variant == "A")
    exercise(pipe, tmp_path)


@pytest.fixture(scope="module")
def sparse(mixed):
    return pipeline(mixed[1], "C")


def test_sparse(sparse, tmp_path):
    exercise(sparse, tmp_path)
    from transport_equilibrium.evaluation import evaluate
    altered = load_model(tmp_path/"result")
    altered.model.scheme = altered.scheme.replace(order="RV")
    with pytest.raises(ValueError, match="scheme"):
        evaluate(altered, sparse.data.split, partition="test", allow_test=True)
    x, y = chain(4), chain(3)
    zero = replace(x, demand=x.demand*0)
    batch = pack(sparse.data, x, zero, y)
    b = batch.model_inputs
    assert batch.mapping.node_ptr == (0, 4, 8, 11)
    assert batch.mapping.road_ptr == (0, 6, 12, 16)
    assert batch.mapping.od_ptr == (0, 4, 4, 6)
    assert b.od[:, 4:].tolist() == [[8, 10], [10, 9]]
    assert b.od[:, 0].tolist() == [b.tail[0].item(), b.head[0].item()] == [0, 1]
    model = sparse.build()
    h = model.encode(b.features)
    updated = model.virtual(h, b.od, b.volume)
    assert torch.equal(updated[4:8], h[4:8])
    assert not model(b)[6:12].any()


def test_volume_at_uniform_attention(sparse):
    a, b = chain(4), chain(4, 900)
    x = pack(sparse.data, a, b).model_inputs
    assert torch.equal(x.features[:4], x.features[4:])
    assert torch.equal(x.od[:, :4], x.od[:, 4:]-4)
    layer = sparse.build().virtual
    with torch.no_grad():
        for p in layer.parameters():
            p.zero_()
        layer.value.weight[0, 0] = 1.
        state = torch.zeros(8, layer.hidden, dtype=torch.float64)
        state[:, 0] = torch.arange(4).repeat(2)
        _, weights, mixed = layer.messages(state, x.od, x.volume)
        assert torch.equal(weights, torch.full_like(weights, .5))
        assert mixed[[0, 4], 0].tolist() == pytest.approx([.55, .95])


@pytest.mark.parametrize("operation", ["add", "multiply"])
@pytest.mark.parametrize("use", ["modifier", "value", "both"])
def test_score_options(sparse, operation, use):
    scheme = sparse.scheme.replace(virtual_score=operation, road_score=operation, od_use=use)
    model = replace(sparse, scheme=scheme).build()
    x = pack(sparse.data, chain(4)).model_inputs
    h = torch.ones(4, scheme.hidden_dim, dtype=torch.float64)
    with torch.no_grad():
        for layer, index, features in ((model.virtual, x.od, x.volume),
                                       (model.road, (x.tail, x.head), x.road_features)):
            for p in layer.parameters():
                p.fill_(.1)
            scores, weights, mixed = layer.messages(h, index, features)
            changed = features.clone()
            changed[0, -1] += .2
            other, _, new = layer.messages(h, index, changed)
            assert bool(scores[0] != other[0]) == (layer.road or use != "value")
            if not layer.road:
                if use == "modifier":
                    torch.testing.assert_close(mixed, new, rtol=0, atol=1e-14)
                else:
                    assert abs(mixed[0, 0]-new[0, 0]) > .01
            for reader in index[0].unique():
                assert weights[index[0] == reader].sum().item() == pytest.approx(1.)
            if layer.road:
                assert weights[0].item() == 1.


def test_empty_vs_disconnected(sparse, monkeypatch):
    net = sparse.build()
    x = chain(4)
    b = pack(sparse.data, replace(x, demand=x.demand*0))
    assert b.model_inputs.od.shape == (2, 0) and b.model_inputs.volume.shape == (0, 1)

    def one(batch):
        ids = ("sample",)
        current = replace(batch, targets=torch.zeros_like(batch.model_inputs.capacity),
                          mapping=replace(batch.mapping, sample_ids=ids))
        data = SimpleNamespace(split=SimpleNamespace(train=SimpleNamespace(sample_ids=ids)),
                               batches=lambda *args, **kw: iter((current,)))
        return _pass(net, data, "train", 0, LossWeights(), torch.optim.Adam(net.parameters()))

    assert one(b).loss == 0
    assert all(p.grad is not None and not p.grad.any() for p in net.virtual.parameters())
    monkeypatch.setattr(net.virtual, "forward", lambda h, *args: h)
    with pytest.raises(ValueError, match="Missing"):
        one(pack(sparse.data, x))


def test_virtual_reachability_and_attention_gradient(sparse):
    # Both matrices have the same support, incoming/outgoing totals and coordinates.
    x = pack(sparse.data, chain(4, 100), chain(4, 900)).model_inputs
    assert (x.tail[2].item(), x.head[2].item()) == (1, 2)
    for order in ("VR", "RV"):
        model = replace(sparse, scheme=sparse.scheme.replace(order=order)).build().eval()
        flow = model(x).view(2, 6)
        delta = (flow[0]-flow[1]).detach().abs()
        print(order, "delta 1->2:", delta[2].item(), "max:", delta.max().item())
        assert delta.max() > 1e-8
        if order == "RV":
            assert delta[2] == 0
        else:
            assert delta[2] > 1e-8
            flow[0, 2].backward()
            for p in (model.virtual.query.weight, model.virtual.key.weight, model.virtual.modifier[0].weight):
                assert torch.isfinite(p.grad).all() and p.grad.norm() > 0


def test_kan_same_input_and_training(sparse, tmp_path):
    pipe = replace(sparse, scheme=sparse.scheme.replace(decoder="kan"))
    d = pipe.data
    model, base = pipe.build(), sparse.build()
    batch = next(d.batches("train"))
    before = model.decode.coefficients.detach().clone()
    grid = model.decode.grid.clone()
    features = []
    for net in (base, model):
        hook = net.decode.register_forward_pre_hook(lambda module, args: features.append(args[0].detach()))
        net(batch.model_inputs)
        hook.remove()
    assert torch.equal(*features)
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    (model(batch.model_inputs)-batch.targets).square().mean().backward()
    for p in (model.decode.coefficients, model.virtual.value.weight, model.road.value.weight):
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
    optimizer.step()
    assert not torch.equal(before, model.decode.coefficients)
    assert torch.equal(grid, model.decode.grid)
    run = exercise(pipe, tmp_path)
    fresh = load_model(tmp_path/"result")
    assert torch.equal(fresh.model.decode.coefficients, run.predictor.model.decode.coefficients)
    assert torch.equal(fresh.model.decode.grid, grid)


def test_basis_outside_and_at_knots():
    from transport_equilibrium.models.kan import SplineDecoder

    kan = SplineDecoder(1).double()
    values = torch.linspace(-5, 5, 201, dtype=torch.float64, requires_grad=True)
    b = kan.basis(values)
    assert torch.isfinite(b).all() and (b >= 0).all()
    knots = torch.cat((kan.grid[:1].repeat(2), kan.grid, kan.grid[-1:].repeat(2)))
    clamped = values.clamp(-4, 4)
    for coefficients, expected in ((torch.ones_like(knots[1:-2]), torch.ones_like(values)),
                                   ((knots[1:-2]+knots[2:-1])/2, clamped),
                                   (knots[1:-2]*knots[2:-1], clamped.square())):
        torch.testing.assert_close(b@coefficients, expected, rtol=0, atol=1e-14)
    assert b[0, 0] == 1 and b[-1, -1] == 1
    kan(values[:, None]).sum().backward()
    assert torch.isfinite(values.grad).all() and values.grad[0] == values.grad[-1] == 0
