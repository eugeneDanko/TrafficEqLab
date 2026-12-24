"""An additive decoder with one trainable quadratic spline for each input."""

import torch
from torch import nn
from torch.nn import functional as F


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
