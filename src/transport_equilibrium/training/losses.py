"""Equal-weight task reductions over physical directed flows."""

from dataclasses import dataclass
from math import isfinite


def number(value):
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True, slots=True)
class LossWeights:
    flow: float = 1.
    load: float = 0.
    balance: float = 0.

    def __post_init__(self):
        values = (self.flow, self.load, self.balance)
        if not all(number(w) and w >= 0 for w in values) or not any(values):
            raise ValueError("Expected finite nonnegative loss weights, at least one positive")


def _axis(ptr, count, size):
    if (len(ptr) != count+1 or ptr[0] != 0 or ptr[-1] != size
            or any(type(i) is not int for i in ptr) or any(b <= a for a, b in zip(ptr, ptr[1:]))):
        raise ValueError("Invalid sample boundaries")


def loss_terms(y, batch, weights=LossWeights()):
    """Return differentiable per-batch means. Never broadcast target or capacity."""
    import torch

    m = batch.mapping
    k = len(m.sample_ids)
    x, c, balance = batch.targets, batch.model_inputs.capacity, batch.balance
    if (not k or len(set(m.sample_ids)) != k or x is None or y.ndim != 1 or x.shape != y.shape
            or c.shape != y.shape or balance.ndim != 1 or (c <= 0).any() or (x < 0).any()
            or any(t.dtype != torch.float64 or not torch.isfinite(t).all() for t in (x, y, c, balance))
            or any(t.dtype != torch.long or t.shape != y.shape for t in (batch.tail, batch.head, m.edge_ids))):
        raise ValueError("Invalid physical loss inputs")
    _axis(m.road_ptr, k, len(y))
    _axis(m.node_ptr, k, len(balance))
    for j in range(k):
        start, end = m.node_ptr[j:j+2]
        s = slice(*m.road_ptr[j:j+2])
        ids = m.edge_ids[s]
        if (not torch.equal(ids, torch.arange(len(ids), device=ids.device))
                or (batch.tail[s] == batch.head[s]).any()
                or any((a[s] < start).any() or (a[s] >= end).any() for a in (batch.tail, batch.head))):
            raise ValueError("Arc outside sample or wrong edge order")
    residual = (-balance).index_add(0, batch.tail, y).index_add(0, batch.head, -y)

    def mean(value, ptr):
        return torch.stack([value[i:j].mean() for i, j in zip(ptr, ptr[1:])]).mean()

    error = (y-x).abs()
    flow = mean(error.square(), m.road_ptr)
    load = mean(error/c, m.road_ptr)
    node = mean(residual.abs(), m.node_ptr)
    total = weights.flow*flow + weights.load*load + weights.balance*node
    result = dict(mse=flow, load_mae=load, balance_mae=node,
                  mae_smp=mean(error, m.road_ptr), loss=total)
    if not torch.isfinite(torch.stack(tuple(result.values()))).all():
        raise ValueError("Nonfinite loss")
    return result
