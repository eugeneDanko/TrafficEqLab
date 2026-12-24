"""Immutable input contract for metadata selection v1."""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from ..core.exceptions import IdentifierError
from ..core.identifiers import ObjectId, ObjectType as T


CATEGORIES = {
    "family": ("grid", "radial", "clustered", "random"),
    "scenario": ("constant", "road_classes", "random", "bottleneck"),
    "pattern": ("uniform", "to_center", "from_center", "intercluster", "distance_decay"),
    "regime": ("low", "medium", "high", "stress"),
}
Ids = tuple[ObjectId | str, ...] | list[ObjectId | str]
Labels = tuple[str, ...] | list[str]


def _choice(value, options, name):
    if type(value) is not str:
        raise TypeError(f"{name} must be a string")
    if value not in options:
        raise ValueError(f"Unknown {name}: {value!r}")
    return value


def _integer(value, name, minimum=1):
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


def _values(values, name, kind=None):
    if not isinstance(values, (tuple, list)):
        raise TypeError(f"{name} must be a list or tuple")
    if not values:
        raise ValueError(f"Empty {name}")
    result = set()
    for item in values:
        if kind is not None:
            if isinstance(item, str):
                try:
                    item = ObjectId.parse(item)
                except IdentifierError as exc:
                    raise ValueError(str(exc)) from exc
            if not isinstance(item, ObjectId):
                raise TypeError(f"Expected an identifier in {name}")
            if item.object_type != kind:
                raise ValueError(f"Expected {kind.prefix} in {name}")
        elif name == "topology_hashes":
            if type(item) is not str:
                raise TypeError("Expected a topology hash string")
            if not re.fullmatch("[0-9a-f]{64}", item):
                raise ValueError("Invalid topology hash")
        else:
            _choice(item, CATEGORIES[name], name)
        result.add(item)
    return tuple(sorted(result, key=(lambda oid: oid.number) if kind else None))


@dataclass(frozen=True, slots=True, kw_only=True)
class SampleFilter:
    graph_ids: Ids | None = None
    network_ids: Ids | None = None
    topology_hashes: Labels | None = None
    families: Labels | None = None
    scenarios: Labels | None = None
    patterns: Labels | None = None
    regimes: Labels | None = None
    nodes_min: int | None = None
    nodes_max: int | None = None
    edges_min: int | None = None
    edges_max: int | None = None
    q_min: float | None = None
    q_max: float | None = None
    max_relative_gap: float | None = None
    max_load_min: float | None = None
    max_load_max: float | None = None
    max_load_min_inclusive: bool = True
    max_load_max_inclusive: bool = True
    paired: bool | None = None
    side: int | None = None

    def __post_init__(self):
        for name, kind in (("graph_ids", T.GRAPH), ("network_ids", T.NETWORK),
                           ("topology_hashes", None), ("families", None), ("scenarios", None),
                           ("patterns", None), ("regimes", None)):
            values = getattr(self, name)
            if values is not None:
                key = "family" if name == "families" else name[:-1] if name[:-1] in CATEGORIES else name
                object.__setattr__(self, name, _values(values, key, kind))
        for flag in (self.max_load_min_inclusive, self.max_load_max_inclusive):
            if type(flag) is not bool:
                raise TypeError("Expected a boolean inclusion flag")
        if self.paired is not None and type(self.paired) is not bool:
            raise TypeError("paired must be bool or None")
        if self.side is not None:
            _integer(self.side, "side", 0)
            if self.side > 1 or self.paired is False:
                raise ValueError("side requires paired demand and must be 0 or 1")
        for key in ("nodes", "edges", "q", "max_load", "relative_gap"):
            lo, hi = ((None, self.max_relative_gap) if key == "relative_gap"
                      else (getattr(self, key + "_min"), getattr(self, key + "_max")))
            for value in (lo, hi):
                if value is None:
                    continue
                if key in ("nodes", "edges"):
                    _integer(value, key)
                elif type(value) not in (int, float):
                    raise TypeError(f"Expected numeric {key}")
                else:
                    try:
                        finite = math.isfinite(value)
                    except OverflowError as exc:
                        raise ValueError(f"{key} bound outside float range") from exc
                    if value < 0 or not finite:
                        raise ValueError(f"Invalid {key} bound")
            if lo is not None and hi is not None:
                if lo > hi or (lo == hi and key == "max_load" and not (
                        self.max_load_min_inclusive and self.max_load_max_inclusive)):
                    raise ValueError(f"Empty {key} interval")


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    name: str
    description: str = ""
    run_ids: Ids | None = None
    sample_ids: Ids | None = None
    filters: SampleFilter = field(default_factory=SampleFilter)
    deduplication: str = "problem_hash"
    selection: str = "all"
    size: int | None = None
    stratify_by: str | None = None
    quotas: Mapping[str, int] | None = None
    seed: int | None = None
    repeated_input_count: int = field(init=False)

    def __post_init__(self):
        if type(self.name) is not str or type(self.description) is not str:
            raise TypeError("Expected text name and description")
        if not self.name.strip():
            raise ValueError("Empty name")
        if not isinstance(self.filters, SampleFilter):
            raise TypeError("Expected SampleFilter")
        if (self.run_ids is None) == (self.sample_ids is None):
            raise ValueError("Specify exactly one source")
        name, kind = ("run_ids", T.RUN) if self.run_ids is not None else ("sample_ids", T.SAMPLE)
        source = getattr(self, name)
        ids = _values(source, name, kind)
        object.__setattr__(self, name, ids)
        object.__setattr__(self, "repeated_input_count", len(source) - len(ids))
        _choice(self.deduplication, ("problem_hash", "sample_hash", "sample_id"), "deduplication")
        _choice(self.selection, ("all", "random", "stratified"), "selection")
        if self.selection == "all":
            if self.seed is not None:
                raise ValueError("Unexpected seed")
        else:
            _integer(self.seed, "seed", 0)
            if self.seed >= 2**64:
                raise ValueError("seed outside uint64")
        if self.selection == "random":
            _integer(self.size, "size")
        elif self.size is not None:
            raise ValueError("Unexpected size")
        if self.selection == "stratified":
            key = _choice(self.stratify_by, CATEGORIES, "stratify_by")
            if not isinstance(self.quotas, Mapping):
                raise TypeError("Expected a quota mapping")
            if not self.quotas:
                raise ValueError("Empty quotas")
            for category, count in self.quotas.items():
                _choice(category, CATEGORIES[key], key)
                _integer(count, "quota")
            object.__setattr__(self, "quotas", MappingProxyType(dict(sorted(self.quotas.items()))))
        elif self.stratify_by is not None or self.quotas is not None:
            raise ValueError("Unexpected stratification parameters")
