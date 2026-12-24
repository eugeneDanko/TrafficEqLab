"""The versioned flat scheme is independent of the optional tensor runtime."""

from dataclasses import dataclass, replace
import re

from ...dataloading.contracts import DataRequirements, OutputSpec
from ..common.adapters.flat import FlatAdapter


@dataclass(frozen=True, slots=True)
class MLPScheme:
    hidden_dims: tuple[int, ...] = (32, 16)
    activation: str = "silu"
    include_bpr: bool = True
    version: int = 1

    def __post_init__(self):
        if type(self.version) is not int or self.version != 1 or type(self.include_bpr) is not bool:
            raise ValueError("Invalid scheme version or include_bpr")
        if type(self.activation) is not str or self.activation not in ("silu", "relu"):
            raise ValueError("Expected silu or relu")
        if (type(self.hidden_dims) is not tuple or not self.hidden_dims
                or any(type(n) is not int or n <= 0 for n in self.hidden_dims)):
            raise ValueError("Expected a nonempty tuple of positive layer widths")

    def replace(self, **changes):
        return replace(self, **changes)


class MLPArchitecture:
    name = "flat-mlp-v1"

    @staticmethod
    def create_scheme(**kwargs):
        return MLPScheme(**kwargs)

    @staticmethod
    def get_requirements(scheme):
        if type(scheme) is not MLPScheme:
            raise TypeError("Expected MLPScheme")
        fields = ("Q[C]",) + (("t0", "capacity", "alpha", "beta") if scheme.include_bpr else ())
        return DataRequirements(FlatAdapter.name, fields, True, not scheme.include_bpr)

    @staticmethod
    def get_default_adapter(scheme):
        return FlatAdapter()

    @staticmethod
    def get_output_spec(scheme):
        return OutputSpec()

    def validate_data(self, scheme, spec):
        req = self.get_requirements(scheme)
        n, e = spec.nodes, spec.edges
        if (spec.adapter != req.adapter or spec.fields != req.fields
                or type(spec.version) is not int or spec.version != 1 or spec.dtype != "float64"
                or type(n) is not int or type(e) is not int or n < 2 or not 2*(n-1) <= e <= n*(n-1)
                or e % 2 or type(spec.width) is not int or spec.width != n*n + (4*e if scheme.include_bpr else 0)
                or spec.output != self.get_output_spec(scheme)
                or req.fixed_network != (spec.network_hash is not None)):
            raise ValueError("Incompatible flat DataSpec")
        for digest in (spec.topology_hash, spec.network_hash) if req.fixed_network else (spec.topology_hash,):
            if type(digest) is not str or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("Invalid indexed topology or network hash")

    def build(self, scheme, spec, *, seed):
        self.validate_data(scheme, spec)
        from ...dataloading.loader import uint64
        import torch
        from .model import FlatMLP

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(uint64(seed))
            return FlatMLP(scheme, spec)
