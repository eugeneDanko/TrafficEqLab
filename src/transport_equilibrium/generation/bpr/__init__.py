"""Directional road parameters for a one-hour calculation period."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np

from ...core.hashing import content_hash
from ...core.randomness import child_seed
from ..hashes import bpr_hash, frozen
from ..topology import Graph

FIELDS = ("free_time", "capacity", "alpha", "beta")


def _number(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"Expected finite number: {value!r}")
    return value


def _parameters(values):
    if (type(values) is not tuple or len(values) != 4 or any(_number(x) < 0 for x in values)
            or not values[0] or not values[1] or values[3] < 1):
        raise ValueError("Invalid BPR parameters")


@dataclass(frozen=True, slots=True)
class BprSpec:
    scenario: Literal["constant", "road_classes", "random", "bottleneck"] = "constant"
    t0: float = 5.0
    capacity: float = 1200.0
    alpha: float = 0.15
    beta: float = 4.0
    symmetric: bool = True
    reverse_factor: float = 0.8
    classes: tuple[tuple[float, ...], ...] = ((3., 1800., 0.15, 4.), (7., 700., 0.2, 3.))
    variation: float = 0.25
    bottleneck_edges: tuple[int, ...] = ()
    capacity_factor: float = 0.4

    def __post_init__(self):
        if self.scenario not in ("constant", "road_classes", "random", "bottleneck"):
            raise ValueError("Unknown BPR scenario")
        _parameters((self.t0, self.capacity, self.alpha, self.beta))
        if type(self.symmetric) is not bool or not 0 < _number(self.reverse_factor) < 1:
            raise ValueError("Invalid directional settings")
        if type(self.classes) is not tuple or not self.classes:
            raise ValueError("Expected a tuple of road classes")
        for values in self.classes:
            _parameters(values)
        if not 0 < _number(self.variation) < 1 or not 0 < _number(self.capacity_factor) < 1:
            raise ValueError("Invalid variation or capacity factor")
        ids = self.bottleneck_edges
        if (type(ids) is not tuple or any(type(i) is not int or i < 0 for i in ids)
                or len(set(ids)) != len(ids) or bool(ids) != (self.scenario == "bottleneck")):
            raise ValueError("Specify distinct bottleneck edge indices only for a bottleneck")


@dataclass(frozen=True, slots=True, eq=False)
class BprProfile:
    spec: BprSpec
    seed: int
    candidate: int
    topology_hash: str
    edge_id: np.ndarray
    free_time: np.ndarray
    capacity: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    selected_edges: tuple[int, ...]
    bpr_hash: str
    network_hash: str

    @property
    def t0(self):
        return self.free_time


def make_profile(graph, spec, seed, candidate, edge_id, free_time, capacity, alpha, beta):
    if edge_id.dtype != np.dtype("<i8") or not np.array_equal(graph.edge_id, edge_id):
        raise ValueError("Incompatible arc order")
    arrays = (free_time, capacity, alpha, beta)
    for a in arrays:
        if a.shape != edge_id.shape or a.dtype != np.dtype("<f8") or not np.isfinite(a).all():
            raise ValueError("Expected a finite float64 vector per arc")
        if spec.symmetric and not np.array_equal(a[::2], a[1::2]):
            raise ValueError("Asymmetry in symmetric profile")
    if np.any(free_time <= 0) or np.any(capacity <= 0) or np.any(alpha < 0) or np.any(beta < 1):
        raise ValueError("Invalid BPR range")
    ids = set(spec.bottleneck_edges)
    if any(i >= len(edge_id) for i in ids):
        raise ValueError("Unknown bottleneck arc")
    if spec.symmetric:
        ids.update(i ^ 1 for i in spec.bottleneck_edges)
    digest = bpr_hash(graph.topology_hash, edge_id, *arrays)
    network = content_hash("network", {"topology": graph.topology_hash, "bpr": digest})
    return BprProfile(spec, seed, candidate, graph.topology_hash, edge_id, *arrays,
                      tuple(sorted(ids)), digest, network)


def generate_bpr(graph: Graph, spec: BprSpec, *, seed: int, candidate: int = 0) -> BprProfile:
    if not isinstance(graph, Graph) or not isinstance(spec, BprSpec):
        raise TypeError("Expected a Graph and a BprSpec")
    child = child_seed(seed, ["bpr", graph.topology_hash, spec.scenario, candidate])
    rng = np.random.Generator(np.random.PCG64(child))
    e = len(graph.edge_id)
    if any(i >= e for i in spec.bottleneck_edges):
        raise ValueError("Unknown bottleneck arc")
    count = e//2 if spec.symmetric else e
    if spec.scenario == "road_classes":
        values = np.asarray(spec.classes, dtype="<f8")[rng.integers(len(spec.classes), size=count)]
    else:
        values = np.tile(np.array([spec.t0, spec.capacity, spec.alpha, spec.beta], dtype="<f8"), (count, 1))
        if spec.scenario == "random":
            factors = rng.uniform(1-spec.variation, 1+spec.variation, values.shape)
            values[:, :3] *= factors[:, :3]
            values[:, 3] = 1 + (values[:, 3]-1)*factors[:, 3]
    if spec.symmetric:
        values = np.repeat(values, 2, axis=0)
    else:
        values[1::2, 1] *= spec.reverse_factor
    if spec.scenario == "bottleneck":
        ids = set(spec.bottleneck_edges)
        if spec.symmetric:
            ids.update(i ^ 1 for i in spec.bottleneck_edges)
        values[sorted(ids), 1] *= spec.capacity_factor
    return make_profile(graph, spec, seed, candidate, graph.edge_id, *(frozen(a, "<f8") for a in values.T))
