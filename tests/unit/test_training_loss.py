from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from transport_equilibrium.dataloading.torch_backend import Mapping, ModelInputs, TensorBatch
from transport_equilibrium.training.losses import LossWeights, loss_terms


def test_two_chains():
    def d(values):
        return torch.tensor(values, dtype=torch.float64)

    y = d([13, 1, 6, 0, 10, 0]).requires_grad_()
    inputs = ModelInputs(d([]), d([10, 20, 10, 10, 10, 10]), torch.ones(6, dtype=torch.bool))
    mapping = Mapping(("A", "B"), torch.tensor([0, 1, 0, 1, 2, 3]), (0, 2, 5), (0, 2, 6))
    b = TensorBatch(inputs, mapping, torch.tensor([0, 1, 2, 3, 3, 4]),
                    torch.tensor([1, 0, 3, 2, 4, 3]), d([10, -10, 6, 0, -6]), d([10, 0, 6, 0, 6, 0]))
    result = loss_terms(y, b, LossWeights(1, 8, .3))
    assert {k: v.item() for k, v in result.items()} == pytest.approx(
        dict(mse=4.5, load_mae=.1375, balance_mae=7/3, loss=6.3, mae_smp=1.5))
    result["loss"].backward()
    assert y.grad.norm() > 0 and torch.isfinite(y.grad).all()
    for bad in (replace(b, targets=y[:, None]), replace(b, targets=d([float("nan")]*6)),
                replace(b, model_inputs=replace(inputs, capacity=d([0]*6))),
                replace(b, tail=torch.tensor([0, 1, 0, 3, 3, 4])),
                replace(b, mapping=replace(mapping, edge_ids=mapping.edge_ids.flip(0)))):
        with pytest.raises(ValueError):
            loss_terms(y, bad)


def test_weights():
    for value in (True, -1, 0, float("inf"), float("nan"), 10**400):
        with pytest.raises(ValueError):
            LossWeights(value)
