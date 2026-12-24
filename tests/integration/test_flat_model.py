from dataclasses import replace

import pytest

from test_flat_inspection import published, np
from test_flat_loader import prepared
from transport_equilibrium.dataloading.loader import safe_inputs

torch = pytest.importorskip("torch")


def test_physical_output_and_masks(published):
    _, split = published
    pipe = prepared(split)
    d = pipe.data
    model = pipe.build()
    batch = next(d.batches("train"))
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.layers[-2].bias.fill_(np.log(np.expm1(1.5)))
    sample = split.train[0]
    x = safe_inputs(sample)
    nonzero = np.zeros_like(x.demand)
    nonzero[0, 1] = 100
    from transport_equilibrium.dataloading.torch_backend import convert
    pair = convert(d.adapter.collate((replace(x, demand=nonzero), replace(x, demand=nonzero*0)),
                                     d.spec, d.transform))
    output = model(pair.model_inputs)
    np.testing.assert_allclose(output.detach(), [90., 72., 90., 72., 0., 0., 0., 0.])
    output.sum().backward()
    np.testing.assert_allclose(model.layers[-2].bias.grad, np.array([60., 48.]*2)*(1-np.exp(-1.5)))
    assert batch.targets.shape == model(batch.model_inputs).shape == (12,)
    with pytest.raises(ValueError):
        model(replace(pair.model_inputs, capacity=torch.ones((8, 1))))
    with pytest.raises(ValueError):
        pipe.architecture.build(pipe.scheme, replace(d.spec, edges=6), seed=1)


def test_overfit_one_actual_train_batch(published):
    _, split = published
    pipe = prepared(split)
    state = torch.random.get_rng_state()
    model = pipe.build()
    assert torch.equal(state, torch.random.get_rng_state())
    batch = next(pipe.data.batches("train"))
    optimizer = torch.optim.Adam(model.parameters(), lr=.015)
    baseline = None
    for _ in range(250):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(batch.model_inputs)-batch.targets).square().mean()
        if baseline is None:
            baseline = loss.item()
        loss.backward()
        optimizer.step()
    print("Train batch", [str(x) for x in batch.mapping.sample_ids], baseline, loss.item())
    assert loss.item() < .001*baseline
    assert all(torch.isfinite(p).all() for p in model.parameters())
