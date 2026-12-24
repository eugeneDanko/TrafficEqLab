"""Lightweight model descriptions. Backend modules are loaded by build()."""

from .graph import EdgeArchitecture, MPNNArchitecture, RoadScheme, HetGATArchitecture, HetGATScheme
from .mlp import MLPArchitecture, MLPScheme

__all__ = ["HetGATArchitecture", "HetGATScheme", "EdgeArchitecture", "MPNNArchitecture", "RoadScheme", "MLPArchitecture", "MLPScheme"]
