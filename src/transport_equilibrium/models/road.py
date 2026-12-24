"""Edge and one incoming directed message step, sharing a physical decoder."""

import torch
from torch import nn


def endpoints(h, x):
    return torch.cat((h[x.tail], h[x.head], x.road_features), dim=1)


def decoder(width, hidden):
    return nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, 1), nn.Softplus())


def physical(load, x):
    if (load.shape != x.capacity.shape or x.active.shape != load.shape or x.active.dtype != torch.bool
            or not torch.isfinite(x.capacity).all() or (x.capacity <= 0).any()):
        raise ValueError("Invalid physical road axes or capacity")
    flow = torch.where(x.active, load*x.capacity, 0.)
    if not torch.isfinite(flow).all():
        raise ValueError("Nonfinite road_flow")
    return flow


class RoadNet(nn.Module):
    def __init__(self, scheme, spec, messages):
        super().__init__()
        h = scheme.hidden_dim
        width = 2*h+len(spec.fields)
        self.encode = nn.Sequential(nn.Linear(spec.width, h), nn.SiLU())
        self.decode = decoder(width, h)
        self.messages = messages
        if messages:
            self.message = nn.Linear(width, h)
            self.update = nn.Sequential(nn.Linear(2*h, h), nn.SiLU())

    def forward(self, x):
        h = self.encode(x.features)
        if self.messages:
            messages = self.message(endpoints(h, x))
            incoming = torch.zeros_like(h).index_add(0, x.head, messages)
            h = self.update(torch.cat((h, incoming), dim=1))
        return physical(self.decode(endpoints(h, x)).squeeze(1), x)
