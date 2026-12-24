"""One CPU step on a disjoint union of tiny graphs. No project or registry."""

from dataclasses import dataclass
import json

import numpy as np
import torch
from torch import nn


SEED = 42
H = 8


@dataclass(frozen=True)
class Roads:
    ids: np.ndarray
    arcs: np.ndarray
    parameters: np.ndarray  # t0, capacity, alpha, beta


@dataclass(frozen=True)
class Inputs:
    nodes: tuple  # semantic keys in Q row and column order
    xy: np.ndarray
    q: np.ndarray
    ids: np.ndarray
    arcs: np.ndarray
    bpr: Roads


@dataclass(frozen=True)
class Case:
    inputs: Inputs
    target: np.ndarray | None = None  # in supplied physical arc order
    diagnostics: object = None


def chain(n=4, transit=100):
    if n not in (3, 4) or transit not in (100, 900):
        raise ValueError("Expected the three- or four-node test chain")
    arcs = np.array([a for i in range(n-1) for a in ((i, i+1), (i+1, i))])
    ids = np.arange(len(arcs))
    xy = np.column_stack((np.arange(n), np.zeros(n)))
    q = np.zeros((n, n))
    if n == 4:
        q[[0, 3], 1:3] = [[1000-transit, transit], [transit, 1000-transit]]
    else:
        q[0, 2], q[2, 1] = 750, 250
    flow = [sum(q[i, j] for i in range(n) for j in range(n)
                if i <= u < v <= j or j <= v < u <= i) for u, v in arcs]
    params = np.column_stack((2+ids, 800+100*ids, .15+.01*ids, 3+ids%3))
    x = Inputs(tuple(range(n)), xy, q, ids, arcs, Roads(ids.copy(), arcs.copy(), params))
    return Case(x, np.array(flow), {"iterations": 1})


def array(x, shape, field, *, index=False):
    a = np.asarray(x)
    if a.shape != shape or a.dtype.kind not in ("iu" if index else "iuf"):
        raise ValueError(f"{field}: invalid shape or dtype, expected {shape}")
    if index:
        return a
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f"{field}: nonfinite")
    return a


def ordered(ids, arcs, n, e):
    ids = array(ids, (e,), "edge_id", index=True)
    order = np.argsort(ids)
    if not np.array_equal(ids[order], np.arange(e)):
        raise ValueError("Invalid edge_id permutation")
    arcs = array(arcs, (e, 2), "arcs", index=True)[order]
    pairs = set(map(tuple, arcs.tolist()))
    if (len(pairs) != e or any(not (0 <= i < n and 0 <= j < n) or i == j
                               or (j, i) not in pairs for i, j in pairs)):
        raise ValueError("Invalid directed arcs or missing reverse")
    return order, arcs.astype(np.int64)


@dataclass(frozen=True)
class GraphBatch:
    nodes: torch.Tensor
    road: torch.Tensor  # [2, E], canonical tail -> head, offset by node_ptr
    attrs: torch.Tensor
    capacity: torch.Tensor
    local_ids: torch.Tensor  # in supplied order
    restore: torch.Tensor  # indices into the union of canonical edges
    node_ptr: tuple
    road_ptr: tuple


def batch(inputs):
    nodes, edges, params, ids, restore = [], [], [], [], []
    nptr, rptr = [0], [0]
    for x in inputs:
        n, e = len(x.nodes), len(x.ids)
        if n < 2 or not e or len(set(x.nodes)) != n:
            raise ValueError("Expected distinct nodes and physical roads")
        xy = array(x.xy, (n, 2), "coordinates")
        q = array(x.q, (n, n), "Q")
        if (q < 0).any() or q.diagonal().any():
            raise ValueError("Invalid Q")
        _, arcs = ordered(x.ids, x.arcs, n, e)
        order, bpr_arcs = ordered(x.bpr.ids, x.bpr.arcs, n, e)
        if not np.array_equal(arcs, bpr_arcs):
            raise ValueError("BPR endpoints disagree with physical edge_id")
        p = array(x.bpr.parameters, (e, 4), "BPR")[order]
        if (p[:, :2] <= 0).any() or (p[:, 2] < 0).any() or (p[:, 3] < 1).any():
            raise ValueError("Invalid BPR parameters")
        nodes.append(np.column_stack((xy, q.sum(1)/1000, q.sum(0)/1000)))
        edges.append(arcs + nptr[-1])
        params.append(p[:, :2])
        ids.append(np.asarray(x.ids, dtype=np.int64))
        restore.append(ids[-1] + rptr[-1])
        nptr.append(nptr[-1]+n)
        rptr.append(rptr[-1]+e)
    if not nodes:
        raise ValueError("Empty batch")
    roads = np.concatenate(params)
    return GraphBatch(torch.from_numpy(np.concatenate(nodes)), torch.from_numpy(np.concatenate(edges).T),
                      torch.from_numpy(roads / [10, 1000]), torch.from_numpy(roads[:, 1]),
                      torch.from_numpy(np.concatenate(ids)), torch.from_numpy(np.concatenate(restore)),
                      tuple(nptr), tuple(rptr))


def ends(h, b):
    i, j = b.road
    return torch.cat((h[i], h[j], b.attrs), dim=1)


def decoder():
    return nn.Sequential(nn.Linear(2*H+2, H), nn.SiLU(), nn.Linear(H, 1), nn.Softplus())


def physical(load, b):
    if load.shape != b.capacity.shape:
        raise ValueError("Expected one load per physical arc")
    return (load * b.capacity)[b.restore]


class RoadNet(nn.Module):
    def __init__(self, *, mpnn):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(4, H), nn.SiLU())
        self.decode = decoder()
        self.mpnn = mpnn
        if mpnn:
            self.message = nn.Linear(2*H+2, H)
            self.update = nn.Sequential(nn.Linear(2*H, H), nn.SiLU())
        self.double()

    def forward(self, b):
        h = self.encode(b.nodes)
        if self.mpnn:
            # Incoming physical edges: i sends to j, using the attributes of i -> j.
            messages = self.message(ends(h, b))
            incoming = torch.zeros_like(h).index_add(0, b.road[1], messages)
            h = self.update(torch.cat((h, incoming), dim=1))
        return physical(self.decode(ends(h, b)).squeeze(1), b)


def step(model, b, targets):
    if len(targets) != len(b.road_ptr)-1:
        raise ValueError("Target count")
    rows = [array(y, (b.road_ptr[k+1]-b.road_ptr[k],), "target") for k, y in enumerate(targets)]
    target = torch.from_numpy(np.concatenate(rows))
    if (target < 0).any():
        raise ValueError("Negative target")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    flow = model(b)
    if flow.shape != target.shape:
        raise ValueError("Physical flow shape")
    loss = (flow-target).square().mean()
    loss.backward()
    norms = {name: float(p.grad.norm()) for name, p in model.named_parameters()}
    optimizer.step()
    delta = {name: float((p.detach()-before[name]).abs().max()) for name, p in model.named_parameters()}
    return dict(mse=float(loss.detach()), gradients=norms, changes=delta)


def run():
    cases = [chain(), chain(3)]
    inputs = [case.inputs for case in cases]
    b = batch(inputs)
    report = dict(seed=SEED, torch=str(torch.__version__), node_ptr=b.node_ptr, road_ptr=b.road_ptr)
    for name in ("edge", "mpnn"):
        torch.manual_seed(SEED)
        model = RoadNet(mpnn=name == "mpnn")
        stats = step(model, b, [c.target for c in cases])
        model.eval()
        with torch.no_grad():
            single = torch.cat([model(batch([x])) for x in inputs])
            stats["eval_max_diff"] = float((single-model(b)).abs().max())
        report[name] = stats
    return report


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
