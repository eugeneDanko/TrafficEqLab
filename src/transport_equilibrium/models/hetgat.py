"""Single-head virtual and road updates with separate reader normalizations."""

import torch
from torch import nn

from .road import decoder, endpoints, physical


class Attention(nn.Module):
    """For i -> j, i reads j. Attributes stay attached to i -> j."""

    def __init__(self, scheme, *, road=False):
        super().__init__()
        self.road = road
        self.hidden = scheme.hidden_dim
        self.with_volume = not road and scheme.od_use in ("modifier", "both")
        self.scale_value = not road and scheme.od_use in ("value", "both")
        self.operation = scheme.road_score if road else scheme.virtual_score
        self.query = nn.Linear(self.hidden, self.hidden, bias=False)
        self.key = nn.Linear(self.hidden, self.hidden, bias=False)
        self.value = nn.Linear(self.hidden, self.hidden, bias=False)
        width = (4 if scheme.all_bpr else 2) if road else 2*self.hidden + int(self.with_volume)
        self.modifier = nn.Sequential(nn.Linear(width, self.hidden), nn.Tanh(), nn.Linear(self.hidden, 1, bias=False))
        self.norm1 = nn.LayerNorm(self.hidden)
        self.ffn = nn.Sequential(nn.Linear(self.hidden, 2*self.hidden), nn.SiLU(), nn.Linear(2*self.hidden, self.hidden))
        self.norm2 = nn.LayerNorm(self.hidden)

    def messages(self, h, index, attrs):
        i, j = index
        score = (self.query(h[i])*self.key(h[j])).sum(1) / self.hidden**.5
        if self.road:
            features = attrs
        else:
            features = torch.cat((h[i], h[j]), dim=1)
            if self.with_volume:
                features = torch.cat((features, attrs), dim=1)
        modifier = self.modifier(features).squeeze(1)
        score = score + modifier if self.operation == "add" else score * modifier
        mx = h.new_full((len(h),), -torch.inf).scatter_reduce(0, i, score, "amax")
        weights = (score-mx[i]).exp()
        weights = weights / h.new_zeros(len(h)).index_add(0, i, weights)[i]
        value = self.value(h[j])
        if self.scale_value:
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


class HetNet(nn.Module):
    def __init__(self, scheme, spec):
        super().__init__()
        self.scheme = scheme
        self.encode = nn.Linear(spec.width, scheme.hidden_dim)
        self.virtual = Attention(scheme)
        self.road = Attention(scheme, road=True)
        width = 2*scheme.hidden_dim+len(spec.fields)
        if scheme.decoder == "kan":
            from .kan import SplineDecoder
            self.decode = SplineDecoder(width)
        else:
            self.decode = decoder(width, scheme.hidden_dim)

    def validate_state(self):
        if self.scheme.decoder == "kan":
            grid = self.decode.grid
            if not torch.equal(grid, torch.arange(-4, 5, dtype=grid.dtype)):
                raise ValueError("Invalid KAN v1 grid")

    def forward(self, x):
        h = self.encode(x.features)
        for block in self.scheme.order:
            if block == "V":
                # Keep the empty computation connected: its gradients are zero, not missing.
                h = self.virtual(h, x.od, x.volume)
            else:
                h = self.road(h, (x.tail, x.head), x.road_features)
        return physical(self.decode(endpoints(h, x)).squeeze(1), x)
