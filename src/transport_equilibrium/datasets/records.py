"""Immutable preview results and independent JSON views."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING
from uuid import UUID

if TYPE_CHECKING:
    from ..generation.series.catalog import SampleRecord

from ..core.identifiers import ObjectId
from .specification import DatasetSpec


def _plain(value):
    if isinstance(value, (ObjectId, UUID)):
        return str(value)
    if is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


class _Result:
    __slots__ = ()

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, Mapping):
                object.__setattr__(self, f.name, MappingProxyType(dict(value)))

    def to_dict(self):
        return _plain(self)


@dataclass(frozen=True, slots=True)
class QuotaSummary(_Result):
    requested: int
    available: int
    selected: int
    deficit: int


@dataclass(frozen=True, slots=True)
class DatasetStatistics(_Result):
    sample_count: int
    unique_graphs: int
    unique_topologies: int
    unique_networks: int
    unique_demands: int
    unique_problems: int
    unique_samples: int
    families: Mapping[str, int]
    scenarios: Mapping[str, int]
    patterns: Mapping[str, int]
    regimes: Mapping[str, int]
    nodes_range: tuple[int, int] | None
    edges_range: tuple[int, int] | None
    q_range: tuple[float, float] | None
    relative_gap_range: tuple[float, float] | None
    max_load_range: tuple[float, float] | None
    overloaded_count: int
    complete_pairs: int
    incomplete_pairs: int
    singletons: int


@dataclass(frozen=True, slots=True)
class DatasetPreview(_Result):
    spec: DatasetSpec
    project_id: UUID
    selection_version: int
    sample_ids: tuple[ObjectId, ...]
    sample_hashes: tuple[str, ...]
    repeated_input_count: int
    source_count: int
    filtered_count: int
    excluded: Mapping[str, int]
    unique_count: int
    duplicate_count: int
    requested_count: int
    selected_count: int
    deficit: int
    quotas: Mapping[str, QuotaSummary]
    can_publish: bool
    reasons: tuple[str, ...]
    statistics: DatasetStatistics


@dataclass(frozen=True, slots=True)
class DatasetReport(_Result):
    repeated_input_count: int
    source_count: int
    filtered_count: int
    excluded: Mapping[str, int]
    unique_count: int
    duplicate_count: int
    requested_count: int
    selected_count: int
    deficit: int
    quotas: Mapping[str, QuotaSummary]
    can_publish: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DatasetMetadata(_Result):
    record: "SampleRecord"
    nodes: int
    edges: int

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "record"), name)


@dataclass(frozen=True, slots=True)
class DatasetPublicationResult(_Result):
    dataset_id: ObjectId
    project_id: UUID
    name: str
    sample_count: int
    specification_hash: str
    membership_hash: str
    dataset_hash: str
    publication_hash: str
    manifest_sha256: str
    created_at: str
    reused: bool
