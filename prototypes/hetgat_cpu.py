"""One virtual and one road attention block, with optional quadratic spline decoder."""

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if not __package__:  # Also support python -I prototypes/hetgat_cpu.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prototypes import graph_cpu as g


@dataclass(frozen=True)
class HetBatch(g.GraphBatch):
    variant: str
    destinations: tuple | None
    od: torch.Tensor
    volume: torch.Tensor | None
    od_ptr: tuple


def batch(inputs, variant):
    if variant not in ("A", "B", "C"):
        raise ValueError("Expected A, B or C")
    inputs = tuple(inputs)
    base = g.batch(inputs)
    axis = None if variant == "C" else inputs[0].nodes
    nodes, pairs, volumes, ptr = [], [], [], [0]
    for x, start in zip(inputs, base.node_ptr[:-1], strict=True):
        if axis is not None and x.nodes != axis:
            raise ValueError("Q destination order or width mismatch")
        q = np.asarray(x.q, dtype=np.float64)
        i, j = np.nonzero(q > 0)  # physical units, before scaling
        pairs.append(np.stack((i, j)) + start)
        ptr.append(ptr[-1]+len(i))
        if variant != "A":
            volumes.append(q[i, j, None]/1000)
        if axis is not None:
            nodes.append(np.column_stack((q/1000, x.xy)))
    fields = vars(base).copy()
    if nodes:
        fields["nodes"] = torch.from_numpy(np.concatenate(nodes))
    return HetBatch(**fields, variant=variant, destinations=axis, od_ptr=tuple(ptr),
                    od=torch.from_numpy(np.concatenate(pairs, axis=1)).long(),
                    volume=torch.from_numpy(np.concatenate(volumes)) if volumes else None)


class Attention(nn.Module):
    """For i -> j, i reads j. Attributes stay attached to i -> j."""

    def __init__(self, relation):
        super().__init__()
        self.road = relation == "road"
        self.explicit = relation in ("B", "C")
        self.query = nn.Linear(g.H, g.H, bias=False)
        self.key = nn.Linear(g.H, g.H, bias=False)
        self.value = nn.Linear(g.H, g.H, bias=False)
        width = 2 if self.road else 2*g.H + int(self.explicit)
        self.modifier = nn.Sequential(nn.Linear(width, g.H), nn.Tanh(), nn.Linear(g.H, 1, bias=False))
        self.norm1 = nn.LayerNorm(g.H)
        self.ffn = nn.Sequential(nn.Linear(g.H, 2*g.H), nn.SiLU(), nn.Linear(2*g.H, g.H))
        self.norm2 = nn.LayerNorm(g.H)

    def messages(self, h, index, attrs):
        i, j = index
        score = (self.query(h[i])*self.key(h[j])).sum(1) / g.H**.5
        if self.road:
            features = attrs
        else:
            features = torch.cat((h[i], h[j]), dim=1)
            if self.explicit:
                features = torch.cat((features, attrs), dim=1)
        score = score + self.modifier(features).squeeze(1)
        mx = h.new_full((len(h),), -torch.inf).scatter_reduce(0, i, score, "amax")
        weights = (score-mx[i]).exp()
        weights = weights / h.new_zeros(len(h)).index_add(0, i, weights)[i]
        value = self.value(h[j])
        if self.explicit:
            # Couple demand to its destination even under uniform attention.
            value = value * attrs
        mixed = torch.zeros_like(h).index_add(0, i, weights[:, None]*value)
        return score, weights, mixed

    def forward(self, h, index, attrs):
        _, _, mixed = self.messages(h, index, attrs)
        z = self.norm1(h+mixed)
        updated = self.norm2(z+self.ffn(z))
        active = torch.bincount(index[0], minlength=len(h)) > 0
        return torch.where(active[:, None], updated, h)


class SplineDecoder(nn.Module):
    """One KAN output. Sum of trainable univariate quadratic B-splines."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("grid", torch.linspace(-4., 4., 9))
        self.coefficients = nn.Parameter(.05*torch.randn(width, len(self.grid)+1))

    def basis(self, x):
        # Open knots, endpoint extension outside the grid. Avoid division by zero
        # on repeated boundary knots in the Cox-de Boor recurrence.
        grid = self.grid
        knots = torch.cat((grid[:1].repeat(2), grid, grid[-1:].repeat(2)))
        t = x.clamp(grid[0], grid[-1]).unsqueeze(-1)
        active = (knots[:-1] <= t) & (t < knots[1:])
        active = active | ((t == grid[-1]) & (knots[:-1] == grid[-2]))
        values = active.to(x.dtype)
        for degree in (1, 2):
            left = knots[degree:-1] - knots[:-degree-1]
            right = knots[degree+1:] - knots[1:-degree]
            a = (t-knots[:-degree-1]) / left.masked_fill(left == 0, 1)
            b = (knots[degree+1:]-t) / right.masked_fill(right == 0, 1)
            values = a*values[..., :-1] + b*values[..., 1:]
        return values

    def forward(self, features):
        score = (self.basis(features)*self.coefficients).sum((-1, -2))
        return F.softplus(score[:, None])


class HetNet(nn.Module):
    def __init__(self, example, *, kan=False):
        super().__init__()
        self.schema = (example.variant, example.destinations)
        self.encode = nn.Linear(example.nodes.shape[1], g.H)
        self.virtual = Attention(example.variant)
        self.road = Attention("road")
        self.decode = SplineDecoder(2*g.H+2) if kan else g.decoder()
        self.double()

    def forward(self, b):
        if (b.variant, b.destinations) != self.schema:
            raise ValueError("Incompatible variant or Q destination axis")
        h = self.encode(b.nodes)
        h = self.virtual(h, b.od, b.volume)
        h = self.road(h, b.road, b.attrs)
        return g.physical(self.decode(g.ends(h, b)).squeeze(1), b)


def restored(model, b):
    stream = BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    fresh = HetNet(b, kan=isinstance(model.decode, SplineDecoder))
    fresh.load_state_dict(torch.load(stream, map_location="cpu", weights_only=True))
    return fresh.eval()


def run():
    report = dict(seed=g.SEED, torch=str(torch.__version__))
    for variant in "ABC":
        cases = [g.chain(), g.chain(3) if variant == "C" else g.chain(transit=900)]
        b = batch([c.inputs for c in cases], variant)
        for kan in (False, True):
            torch.manual_seed(g.SEED)
            model = HetNet(b, kan=kan)
            result = g.step(model, b, [c.target for c in cases])
            model.eval()
            with torch.no_grad():
                individual = torch.cat([model(batch([c.inputs], variant)) for c in cases])
                flow = model(b)
                report[variant+("-KAN" if kan else "-MLP")] = dict(
                    mse=result["mse"], eval_max_diff=float((flow-individual).abs().max()),
                    restored_max_diff=float((flow-restored(model, b)(b)).abs().max()),
                    virtual_grad=result["gradients"]["virtual.value.weight"],
                    road_grad=result["gradients"]["road.value.weight"],
                    decoder_change=result["changes"]["decode.coefficients" if kan else "decode.0.weight"])
    return report


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
