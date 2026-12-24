"""Immutable analysis records with independent, strictly JSON-compatible views."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal
from types import MappingProxyType
from uuid import UUID

from ..core.identifiers import ObjectId
from .specification import SplitSpec


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(v) for v in value)
    return value


def plain(value):
    if isinstance(value, (ObjectId, UUID)):
        return str(value)
    if isinstance(value, Decimal):
        text = format(value, "f")
        return text.rstrip("0").rstrip(".") if "." in text else text
    if is_dataclass(value):
        return {f.name: plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [plain(v) for v in value]
    return value


class _Result:
    __slots__ = ()

    def __post_init__(self):
        for f in fields(self):
            object.__setattr__(self, f.name, _freeze(getattr(self, f.name)))

    def to_dict(self):
        return plain(self)


@dataclass(frozen=True, slots=True, repr=False)
class SplitGroup(_Result):
    min_sample_id: ObjectId
    sample_ids: tuple[ObjectId, ...]
    size: int
    category_counts: Mapping[str, Mapping[str, int]]

    def __repr__(self):
        return f"SplitGroup({self.min_sample_id}, size={self.size})"


@dataclass(frozen=True, slots=True)
class SplitIssue(_Result):
    code: str
    message: str
    factor: str | None = None
    partition: str | None = None
    category: str | None = None
    expected: object = None
    actual: object = None
    group_examples: tuple[ObjectId, ...] = ()


@dataclass(frozen=True, slots=True, repr=False)
class SplitAnalysis(_Result):
    spec: SplitSpec
    project_id: UUID
    dataset_id: ObjectId
    dataset_hash: str
    membership_hash: str
    publication_hash: str
    sample_count: int
    group_count: int
    largest_group: int
    groups: tuple[SplitGroup, ...]
    bounds: Mapping[str, Mapping[str, int | None]]
    statistics: Mapping[str, object]
    status: str
    reason_code: str | None
    issues: tuple[SplitIssue, ...]

    def __repr__(self):
        return (f"SplitAnalysis({self.dataset_id}, {self.spec.strategy}, {self.status}, "
                f"K={self.sample_count}, groups={self.group_count}, "
                f"largest={self.largest_group}, issues={len(self.issues)})")
