"""CPU PyTorch implementation. Inputs exclude labels, diagnostics and local IDs."""

import torch
from torch import nn


class FlatMLP(nn.Module):
    def __init__(self, scheme, spec):
        super().__init__()
        activation = {"silu": nn.SiLU, "relu": nn.ReLU}[scheme.activation]
        layers = []
        previous = spec.width
        for width in scheme.hidden_dims:
            layers.extend((nn.Linear(previous, width, dtype=torch.float64), activation()))
            previous = width
        layers.extend((nn.Linear(previous, spec.edges, dtype=torch.float64), nn.Softplus()))
        self.layers = nn.Sequential(*layers)
        self.spec = spec

    def forward(self, inputs):
        x, c, active = inputs.features, inputs.capacity, inputs.active
        if (x.ndim != 2 or not len(x) or x.shape[1] != self.spec.width
                or c.shape != (len(x)*self.spec.edges,) or active.shape != c.shape
                or active.dtype != torch.bool or x.dtype != torch.float64 or c.dtype != torch.float64
                or not torch.isfinite(x).all() or not torch.isfinite(c).all() or (c <= 0).any()):
            raise ValueError("Invalid features, capacities or demand mask")
        load = self.layers(x).flatten()
        road_flow = torch.where(active, load*c, 0.)
        if not torch.isfinite(road_flow).all():
            raise ValueError("Nonfinite physical prediction")
        return road_flow
