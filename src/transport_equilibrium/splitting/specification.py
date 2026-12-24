"""Version 1 split policies. No scientific imports or project access."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType

from ..core.identifiers import ObjectId, ObjectType

PARTS = ("train", "val", "test")
AXES = ("family", "scenario", "pattern", "regime")
FACTORS = ("graph_id", "network_id", "bpr_id", "demand_id", "topology_hash", "graph_hash",
           "network_hash", "demand_hash", *AXES, "q", "nodes", "edges")
PURPOSE = {
    "random_problem": "Generalization to new problems within the distribution",
    "unseen_demand": "Generalization to unseen OD demand",
    "unseen_network": "Generalization to unseen networks",
    "unseen_topology": "Generalization to unseen indexed topologies",
}
_UNSET = object()


def _text(value, label):
    if type(value) is not str:
        raise TypeError(f"Expected string for {label}")
    if not value.strip() or "\0" in value:
        raise ValueError(f"Invalid {label}")
    value.encode("utf-8")
    return value.strip()


def _labels(values, allowed, label):
    if type(values) not in (tuple, list) or any(type(v) is not str for v in values):
        raise TypeError(f"Expected list or tuple of names for {label}")
    if len(set(values)) != len(values) or not set(values) <= set(allowed):
        raise ValueError(f"Unknown or repeated {label}")
    return tuple(v for v in allowed if v in values)


def _decimal(value, label, maximum=100):
    if type(value) not in (int, float, Decimal):
        raise TypeError(f"Expected a number for {label}")
    d = Decimal(str(value))
    if not d.is_finite() or not 0 <= d <= maximum:
        raise ValueError(f"Invalid {label}")
    return d if d else Decimal(0)


def _sizes(values, counts):
    if not isinstance(values, Mapping):
        raise TypeError("Partition sizes must be a mapping")
    if set(values) != set(PARTS) or any(type(k) is not str for k in values):
        raise ValueError("Expected exactly train, val and test")
    data = {}
    for key in PARTS:
        v = values[key]
        if counts:
            if type(v) is not int:
                raise TypeError("Counts must be integers")
        else:
            v = _decimal(v, key, 1)
        if v <= 0:
            raise ValueError("Partitions must be positive")
        data[key] = v
    if not counts and sum(map(Fraction, data.values())) != 1:
        raise ValueError("Fractions must sum to exactly 1")
    return MappingProxyType(data)


@dataclass(frozen=True, slots=True)
class SplitSpec:
    name: str
    dataset_id: ObjectId | str
    strategy: str
    seed: int
    experiment_purpose: str = _UNSET
    fixed_factors: tuple[str, ...] = ()
    varying_factors: tuple[str, ...] = ()
    fractions: Mapping[str, Decimal] | None = None
    counts: Mapping[str, int] | None = None
    size_tolerance_pp: Decimal = _UNSET
    stratify_by: tuple[str, ...] = ()
    allocation_tolerance_pp: Decimal = 1
    keep_pairs: bool = True
    allow_pair_overlap: bool = False
    allow_demand_overlap: bool = _UNSET
    policy_version: int = field(init=False, default=1)
    size_unit: str = field(init=False)
    effective_keys: tuple[str, ...] = field(init=False)

    def __post_init__(self):
        def set_value(key, value):
            object.__setattr__(self, key, value)

        set_value("name", _text(self.name, "name"))
        oid = self.dataset_id
        if type(oid) is str:
            oid = ObjectId.parse(oid)
        if not isinstance(oid, ObjectId):
            raise TypeError("Expected DS ID")
        if oid.object_type is not ObjectType.DATASET:
            raise ValueError("Expected DS ID")
        set_value("dataset_id", oid)
        if type(self.strategy) is not str or self.strategy not in PURPOSE:
            raise ValueError("Unknown split strategy")
        if type(self.seed) is not int:
            raise TypeError("Expected integer seed")
        if not 0 <= self.seed < 2**64:
            raise ValueError("Expected uint64 seed")
        if type(self.keep_pairs) is not bool or type(self.allow_pair_overlap) is not bool:
            raise TypeError("Pair policy requires booleans")
        if self.keep_pairs == self.allow_pair_overlap:
            raise ValueError("Conflicting pair policy")
        if self.experiment_purpose is _UNSET:
            if self.allow_pair_overlap:
                raise ValueError("Justify pair overlap explicitly")
            set_value("experiment_purpose", PURPOSE[self.strategy])
        else:
            set_value("experiment_purpose", _text(self.experiment_purpose, "experiment_purpose"))

        if self.allow_demand_overlap is _UNSET:
            set_value("allow_demand_overlap", self.strategy not in ("unseen_network", "unseen_demand"))
        elif self.strategy != "unseen_network":
            raise ValueError("Only unseen_network accepts allow_demand_overlap")
        elif type(self.allow_demand_overlap) is not bool:
            raise TypeError("Expected boolean allow_demand_overlap")
        keys = ["sample_hash", "problem_hash"]
        if self.strategy == "unseen_network":
            keys.extend(("network_hash", "network_id", "graph_id+bpr_id"))
        if not self.allow_demand_overlap:
            keys.extend(("demand_hash", "graph_id+demand_id"))
        if self.strategy == "unseen_topology":
            keys.extend(("topology_hash", "graph_hash", "graph_id"))
        if self.keep_pairs:
            keys.append("pair_id")
        set_value("effective_keys", tuple(keys))

        for name in ("fixed_factors", "varying_factors", "stratify_by"):
            allowed = AXES if name == "stratify_by" else FACTORS
            set_value(name, _labels(getattr(self, name), allowed, name))
        if set(self.fixed_factors).intersection(self.varying_factors):
            raise ValueError("A factor cannot be both fixed and varying")
        exact = self.counts is not None
        if exact and self.fractions is not None:
            raise ValueError("Choose either counts or fractions")
        if not exact and self.fractions is None:
            set_value("fractions", dict(train=0.70, val=0.15, test=0.15))
        unit = "counts" if exact else "fractions"
        set_value("size_unit", unit)
        set_value(unit, _sizes(getattr(self, unit), exact))
        tol = self.size_tolerance_pp
        if tol is _UNSET:
            tol = 0 if exact else 1
        set_value("size_tolerance_pp", _decimal(tol, "size_tolerance_pp"))
        if exact and self.size_tolerance_pp:
            raise ValueError("Exact counts require zero size tolerance")
        set_value("allocation_tolerance_pp", _decimal(self.allocation_tolerance_pp, "allocation_tolerance_pp"))

    def to_dict(self):
        from .records import plain
        return plain(self)
