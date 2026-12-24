"""Self-contained read-only transport task."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from ..core.identifiers import ObjectId

if TYPE_CHECKING:
    from numpy import ndarray
    from ..generation.service import Network


def _immutable(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _immutable(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_immutable(v) for v in value)
    return value


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class DatasetSample:
    dataset_id: ObjectId
    sample_id: ObjectId
    run_id: ObjectId
    network: "Network"
    demand_id: ObjectId
    block_id: ObjectId
    row_index: int
    sample_hash: str
    demand: "ndarray"
    equilibrium_flow: "ndarray"
    diagnostics: Mapping
    metadata: Mapping

    @property
    def network_id(self):
        return self.network.network_id

    @property
    def graph_id(self):
        return self.network.graph_id

    @property
    def bpr_id(self):
        return self.network.bpr_id

    def __repr__(self):
        return (f"DatasetSample({self.dataset_id}, {self.sample_id}, {self.graph_id}, "
                f"{self.network_id}, N={len(self.demand)}, E={len(self.equilibrium_flow)})")


def from_checked(dataset_id, net, sample):
    from ..generation.hashes import frozen

    # Generation already freezes Graph, BprProfile and Demand on bytes.
    flow = frozen(sample.equilibrium_flow, "<f8")
    return DatasetSample(dataset_id, sample.sample_id, sample.run_id, net, sample.demand_id,
                         sample.block_id, sample.row_index, sample.sample_hash, sample.demand,
                         flow, _immutable(sample.diagnostics), _immutable(sample.metadata))
