"""CPU feasibility check on one indexed network. No production API or project data."""

from dataclasses import dataclass
import json

import numpy as np


SEED = 42
NODES = (0, 1, 2, 3)
# Each row is the ordered (tail, head) for one canonical edge_id.
ARCS = ((0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2))
N, E = len(NODES), len(ARCS)
WIDTH = N*N + 4*E
Q_SCALE = 1000.0
ROAD_SCALES = (10.0, 1000.0, 1.0, 4.0)


@dataclass(frozen=True)
class Inputs:
    origins: tuple
    destinations: tuple
    q: np.ndarray
    edge_id: np.ndarray
    arcs: np.ndarray
    bpr: np.ndarray  # t0, capacity, alpha, beta in supplied road order


@dataclass(frozen=True)
class Case:
    inputs: Inputs
    target: np.ndarray | None = None
    diagnostics: object = None


def example(transit):
    """The two OD scenarios in model-families §2 have unique paths."""
    if transit not in (100, 900):
        raise ValueError("Expected transit 100 or 900")
    q = np.zeros((N, N))
    q[[0, 3], 1:3] = [[1000-transit, transit], [transit, 1000-transit]]
    bpr = np.array([[2, 800, .15, 4], [3, 900, .18, 3],
                    [4, 1000, .20, 4], [5, 1100, .22, 5],
                    [6, 1200, .25, 4], [7, 1300, .28, 3]])
    inputs = Inputs(NODES, NODES, q, np.arange(E), np.array(ARCS), bpr)
    target = np.array([1000, 0, transit, transit, 0, 1000], dtype=np.float64)
    return Case(inputs, target, {"max_load": float(max(target / bpr[:, 1]))})


def _array(a, shape, name, *, index=False):
    a = np.asarray(a)
    if a.shape != shape or a.dtype.kind not in ("iu" if index else "iuf"):
        raise ValueError(f"{name}: expected {shape} and {'integer' if index else 'real'} values")
    if not index:
        a = a.astype(np.float64, copy=False)
        if not np.isfinite(a).all():
            raise ValueError(f"{name}: nonfinite value")
    return a


def encode(x):
    """Return canonical features, physical capacities and source-to-canonical indices."""
    for name, axis in (("origins", x.origins), ("destinations", x.destinations)):
        if not np.array_equal(_array(axis, (N,), name, index=True), NODES):
            raise ValueError(f"{name}: expected node order {NODES}")
    q = _array(x.q, (N, N), "Q")
    if (q < 0).any() or q.diagonal().any():
        raise ValueError("Q: expected nonnegative entries and zero diagonal")
    ids = _array(x.edge_id, (E,), "edge_id", index=True)
    order = np.argsort(ids)
    if not np.array_equal(ids[order], np.arange(E)):
        raise ValueError("edge_id: expected a permutation of 0..E-1")
    arcs = _array(x.arcs, (E, 2), "arcs", index=True)[order]
    if not np.array_equal(arcs, ARCS):
        raise ValueError(f"Indexed topology mismatch: expected {ARCS}, got {arcs.tolist()}")
    bpr = _array(x.bpr, (E, 4), "BPR")[order]
    if (bpr[:, :2] <= 0).any() or (bpr[:, 2] < 0).any() or (bpr[:, 3] < 1).any():
        raise ValueError("BPR: require t0,c > 0, alpha >= 0, beta >= 1")
    features = np.concatenate((q.ravel(order="C") / Q_SCALE, (bpr / ROAD_SCALES).ravel(order="C")))
    return features, bpr[:, 1], ids.astype(np.int64, copy=True)


def _torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        raise RuntimeError("CPU prototype requires optional PyTorch. Use .venv-proto.") from exc
    return torch


def batch(inputs):
    encoded = [encode(x) for x in inputs]
    if not encoded:
        raise ValueError("Expected at least one input")
    torch = _torch()
    return tuple(torch.from_numpy(np.stack(column)) for column in zip(*encoded, strict=True))


def build_model():
    nn = _torch().nn
    return nn.Sequential(nn.Linear(WIDTH, 16), nn.SiLU(), nn.Linear(16, E), nn.Softplus()).double()


def physical(load, capacity, edge_id):
    """Once per arc, differentiably restore units and each example's input order."""
    if load.shape != capacity.shape or load.shape != edge_id.shape:
        raise ValueError("Load, capacity and edge indices must have identical shapes")
    return (load * capacity).gather(1, edge_id)


def predict(model, tensors):
    features, capacity, ids = tensors
    return physical(model(features), capacity, ids)


def loss(road_flow, targets):
    values = np.stack([_array(y, (E,), "target") for y in targets])
    if values.shape != tuple(road_flow.shape) or (values < 0).any():
        raise ValueError("Expected one nonnegative physical flow per input arc")
    return (road_flow - _torch().from_numpy(values)).square().mean()


def run():
    torch = _torch()
    torch.manual_seed(SEED)
    cases = [example(100), example(900)]
    tensors = batch([c.inputs for c in cases])
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = model[0].weight.detach().clone()
    optimizer.zero_grad(set_to_none=True)
    mse = loss(predict(model, tensors), [c.target for c in cases])
    mse.backward()
    gradients = [float(p.grad.norm()) for p in model.parameters()]
    optimizer.step()
    model.eval()
    with torch.no_grad():
        delta = float((model[0].weight - before).abs().max())
        road_flow = predict(model, tensors)
    return dict(seed=SEED, torch=str(torch.__version__), numpy=np.__version__,
                device=str(road_flow.device), width=WIDTH, mse_before=float(mse.detach()),
                grad_norms=gradients, max_weight_change=delta, road_flow=road_flow.tolist())


if __name__ == "__main__":
    try:
        print(json.dumps(run(), allow_nan=False))
    except RuntimeError as err:
        if isinstance(err.__cause__, ModuleNotFoundError):
            raise SystemExit(str(err)) from err
        raise
