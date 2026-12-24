"""Lightweight road and heterogeneous graph architecture definitions."""

from dataclasses import dataclass, replace
import re

from ..dataloading.contracts import OutputSpec
from ..dataloading.loader import uint64
from .common.adapters.graph import GraphAdapter, GraphDataSpec, GraphRequirements, HeterogeneousGraphAdapter


@dataclass(frozen=True, slots=True)
class RoadScheme:
    hidden_dim: int = 8
    all_bpr: bool = False
    version: int = 1

    def __post_init__(self):
        if (type(self.version) is not int or self.version != 1 or type(self.all_bpr) is not bool
                or type(self.hidden_dim) is not int or self.hidden_dim < 2):
            raise ValueError("Expected graph scheme v1, boolean all_bpr and hidden_dim >= 2")

    def replace(self, **changes):
        return replace(self, **changes)


class EdgeArchitecture:
    name = "edge-v1"
    scheme_type = RoadScheme
    adapter_type = GraphAdapter
    spec_type = GraphDataSpec
    messages = False

    @classmethod
    def create_scheme(cls, **options):
        return cls.scheme_type(**options)

    @classmethod
    def get_requirements(cls, scheme):
        if type(scheme) is not cls.scheme_type:
            raise TypeError(f"Expected {cls.scheme_type.__name__}")
        variant = getattr(scheme, "variant", "road")
        warnings = []
        fields = ("t0", "capacity")
        if scheme.all_bpr:
            fields += ("alpha", "beta")
        else:
            warnings.append("Omitted alpha and beta: changes in these BPR fields are not observable")
        if variant == "road":
            warnings.append("OD totals cannot distinguish different Q with equal row and column sums")
        return GraphRequirements(cls.adapter_type.name, fields, variant in ("A", "B"), False,
                                 variant, tuple(warnings))

    @classmethod
    def get_default_adapter(cls, scheme):
        return cls.adapter_type()

    @staticmethod
    def get_output_spec(scheme):
        return OutputSpec()

    def validate_data(self, scheme, spec):
        req = self.get_requirements(scheme)
        if type(spec) is not GraphDataSpec or type(spec.width) is not int or type(spec.version) is not int:
            raise ValueError("Expected GraphDataSpec")
        if req.fixed_topology:
            n, e = spec.nodes, spec.edges
            if (type(n) is not int or type(e) is not int or n < 2 or e % 2 or not 2*(n-1) <= e <= n*(n-1)
                    or not isinstance(spec.topology_hash, str) or not re.fullmatch("[0-9a-f]{64}", spec.topology_hash)):
                raise ValueError("Expected fixed indexed topology")
        if spec != self.adapter_type.describe(spec, req, self.get_output_spec(scheme)):
            raise ValueError("Incompatible graph axes, field order or scales")

    def create_module(self, scheme, spec):
        from .road import RoadNet
        return RoadNet(scheme, spec, self.messages)

    def build(self, scheme, spec, *, seed):
        self.validate_data(scheme, spec)
        import torch
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(uint64(seed))
            return self.create_module(scheme, spec).double()


class MPNNArchitecture(EdgeArchitecture):
    name = "mpnn-v1"
    messages = True


@dataclass(frozen=True, slots=True)
class HetGATScheme(RoadScheme):
    variant: str = "C"
    od_use: str | None = None
    virtual_score: str = "add"
    road_score: str = "add"
    order: str = "VR"
    decoder: str = "mlp"

    def __post_init__(self):
        RoadScheme.__post_init__(self)
        if self.variant not in ("A", "B", "C") or self.order not in ("VR", "RV"):
            raise ValueError("Expected A/B/C and VR/RV")
        if self.variant == "A":
            if self.od_use is not None:
                raise ValueError("A has no explicit OD volume")
        elif self.od_use is None:
            object.__setattr__(self, "od_use", "both")
        elif self.od_use not in ("modifier", "value", "both"):
            raise ValueError("Expected modifier, value or both")
        if any(m not in ("add", "multiply") for m in (self.virtual_score, self.road_score)):
            raise ValueError("Expected add or multiply")
        if self.decoder not in ("mlp", "kan"):
            raise ValueError("Expected mlp or kan")


class HetGATArchitecture(EdgeArchitecture):
    name = "hetgat-v1"
    scheme_type = HetGATScheme
    adapter_type = HeterogeneousGraphAdapter

    def create_module(self, scheme, spec):
        from .hetgat import HetNet
        return HetNet(scheme, spec)
