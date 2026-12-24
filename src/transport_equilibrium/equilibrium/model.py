"""Versioned input binding and immutable results for one static assignment."""

from dataclasses import asdict, dataclass, field
from math import isfinite

import numpy as np

from ..core.hashing import computation_key, content_hash
from ..generation.bpr import BprProfile, FIELDS, make_profile
from ..generation.demand import Demand, demand_from_matrix
from ..generation.hashes import fingerprint, topology_hash
from ..generation.topology import Graph, validate_topology

METHOD = "frank_wolfe"
VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class SolverSettings:
    relative_gap: float = 1e-4
    max_iterations: int = 1000
    line_search_tolerance: float = 1e-12
    balance_atol: float = 1e-8
    balance_rtol: float = 1e-10

    def __post_init__(self):
        if type(self.max_iterations) is not int or not 0 <= self.max_iterations < 2**63:
            raise ValueError("Invalid iteration limit")
        for key in ("relative_gap", "line_search_tolerance", "balance_atol", "balance_rtol"):
            x = getattr(self, key)
            if type(x) not in (int, float) or not isfinite(x) or x < 0:
                raise ValueError(key)
        if not 0 < self.line_search_tolerance < 1 or self.relative_gap >= 1 or self.balance_rtol >= 1:
            raise ValueError("Invalid tolerance")


@dataclass(frozen=True, slots=True)
class ValidationReport:
    issues: tuple[str, ...]
    relative_gap: float | None = None
    balance_residual: float | None = None
    source_residual: float | None = None

    @property
    def ok(self):
        return not self.issues


@dataclass(frozen=True, slots=True, eq=False)
class Solution:
    flow: np.ndarray
    by_source: np.ndarray
    settings: SolverSettings
    iterations: int
    elapsed_seconds: float
    reason: str
    detail: str
    objective: float | None
    total_cost: float | None
    shortest_cost: float | None
    relative_gap: float | None
    balance_residual: float
    source_residual: float
    max_load: float | None
    mean_load: float | None
    mean_delay: float | None
    problem_hash: str
    solution_hash: str
    sample_hash: str
    computation_key: str
    method: str = METHOD
    version: str = VERSION
    validation: ValidationReport | None = field(default=None, init=False)

    @property
    def accepted(self):
        return self.reason in ("converged", "zero_demand") and self.validation is not None and self.validation.ok


def check_inputs(graph, profile, demand):
    if not isinstance(graph, Graph) or not isinstance(profile, BprProfile) or not isinstance(demand, Demand):
        raise TypeError("Expected Graph, BprProfile and Demand")
    arrays = graph.node_id, graph.edge_id, graph.tail, graph.head
    validate_topology(*arrays)
    if not topology_hash(*arrays) == graph.topology_hash == profile.topology_hash == demand.topology_hash:
        raise ValueError("Topology mismatch")
    checked = make_profile(graph, profile.spec, profile.seed, profile.candidate, profile.edge_id,
                           *(getattr(profile, k) for k in FIELDS))
    if (checked.bpr_hash, checked.network_hash) != (profile.bpr_hash, profile.network_hash):
        raise ValueError("BPR or network hash mismatch")
    if demand.matrix.dtype != np.dtype("<f8"):
        raise ValueError("Expected float64 OD")
    actual = demand_from_matrix(graph, demand.matrix)
    if actual.demand_hash != demand.demand_hash or actual.metrics != demand.metrics:
        raise ValueError("Invalid demand binding")


def hashes(profile, demand, flow, settings):
    problem = content_hash("problem", {"network": profile.network_hash, "demand": demand.demand_hash})
    solution = content_hash("solution", {"problem": problem, "flow": fingerprint("flow", flow, "veh/h")})
    sample = content_hash("sample", {"problem": problem, "solution": solution})
    key = computation_key("solver", dict(problem=problem, method=METHOD, version=VERSION,
                                         settings=asdict(settings)))
    return problem, solution, sample, key
