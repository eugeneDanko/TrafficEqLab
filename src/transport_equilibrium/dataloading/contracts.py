"""Declarations shared by loading, architectures and inference."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from numpy import ndarray


@dataclass(frozen=True, slots=True, eq=False)
class SampleInputs:
    graph: object
    profile: object
    demand: "ndarray"

    @classmethod
    def from_network(cls, network, demand):
        return cls(network.graph, network.profile, demand)


@dataclass(frozen=True, slots=True)
class InputSignature:
    nodes: int
    edges: int
    topology_hash: str
    network_hash: str


@dataclass(frozen=True, slots=True)
class DataRequirements:
    adapter: str
    fields: tuple[str, ...]
    fixed_topology: bool
    fixed_network: bool


@dataclass(frozen=True, slots=True)
class OutputSpec:
    field: str = "road_flow"
    unit: str = "veh/h"
    order: str = "sample,edge_id"
    transform: str = "positive_load_times_capacity_zero_if_no_demand"


@dataclass(frozen=True, slots=True)
class DataSpec:
    adapter: str
    fields: tuple[str, ...]
    nodes: int | None
    edges: int | None
    topology_hash: str | None
    network_hash: str | None
    width: int
    output: OutputSpec
    dtype: str = "float64"
    version: int = 1


@dataclass(frozen=True, slots=True)
class CompatibilityIssue:
    partition: str
    sample_id: str | None
    reason: str
    expected: object
    actual: object


@dataclass(frozen=True, slots=True)
class CompatibilityReport:
    data_spec: DataSpec | None
    issues: tuple[CompatibilityIssue, ...]
    unverified: tuple[str, ...] = ("physical arrays and directed edge order",)
    warnings: tuple[str, ...] = ()

    @property
    def ok(self):
        return not self.issues and self.data_spec is not None

    @property
    def status(self):
        return "INCOMPATIBLE" if not self.ok else ("UNVERIFIED" if self.unverified else "VERIFIED")

    def require(self):
        if not self.ok:
            raise ValueError(f"Incompatible split: {self.issues}")
        return self.data_spec


@dataclass(frozen=True, slots=True, eq=False)
class PhysicalBatch:
    features: "ndarray"
    capacity: "ndarray"
    active: "ndarray"
    balance: "ndarray"
    node_ptr: tuple
    road_ptr: tuple
    edge_ids: "ndarray"
    tail: "ndarray"
    head: "ndarray"
    road_features: "ndarray | None" = None
    od: "ndarray | None" = None
    volume: "ndarray | None" = None
    od_ptr: tuple = ()


@runtime_checkable
class Adapter(Protocol):
    """name is a versioned representation key, independent of Python class identity."""
    name: str

    def describe(self, row: InputSignature, req: DataRequirements, output: OutputSpec) -> DataSpec: ...

    def statistics_rows(self, inputs: SampleInputs, spec: DataSpec): ...

    def collate(self, inputs: tuple[SampleInputs, ...], spec: DataSpec, transform) -> PhysicalBatch: ...
