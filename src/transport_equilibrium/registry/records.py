"""Неизменяемые результаты чтения и обновления реестра."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum, auto
from pathlib import Path
from typing import Literal
from uuid import UUID

from ..core.identifiers import ObjectId, ObjectType
from .exceptions import ReservationArgumentError


@dataclass(frozen=True, slots=True)
class ProjectInfo:
    project_id: UUID
    project_name: str
    created_at: datetime
    created_with_version: str
    schema_version: int


@dataclass(frozen=True, slots=True)
class MigrationStep:
    version: int
    name: str
    checksum: str


@dataclass(frozen=True, slots=True)
class MigrationRecord(MigrationStep):
    applied_at: datetime


@dataclass(frozen=True, slots=True)
class RegistryStatus:
    path: Path
    state: Literal["absent", "empty", "current", "upgrade_required", "newer", "foreign", "invalid"]
    current_version: int | None
    supported_version: int
    detail: str

    @property
    def exists(self) -> bool:
        return self.state != "absent"

    @property
    def initialized(self) -> bool:
        return self.state in ("current", "upgrade_required", "newer")


@dataclass(frozen=True, slots=True)
class MigrationPlan:
    current_version: int
    target_version: int
    pending: tuple[MigrationStep, ...]


@dataclass(frozen=True, slots=True)
class MigrationReport:
    previous_version: int
    current_version: int
    applied: tuple[MigrationRecord, ...]


@dataclass(frozen=True, slots=True)
class ReservationRecord:
    reservation_id: int
    object_type: ObjectType
    first_number: int
    last_number: int
    request_key: str
    status: Literal["reserved", "committed", "cancelled"]
    reserved_at: datetime
    updated_at: datetime

    @property
    def count(self) -> int:
        return self.last_number - self.first_number + 1

    @property
    def object_id(self) -> ObjectId | None:
        return self.object_id_at(0) if self.count == 1 else None

    def object_id_at(self, index: int) -> ObjectId:
        if type(index) is not int:
            raise ReservationArgumentError("index", "требуется целочисленный индекс")
        if not 0 <= index < self.count:
            raise IndexError(index)
        return ObjectId(self.object_type, self.first_number + index)


@dataclass(frozen=True, slots=True)
class ObjectRegistration:
    object_id: ObjectId | str
    schema_version: int
    content_hash: str
    hash_protocol_version: int
    content_version: int
    created_at: datetime


@dataclass(frozen=True, slots=True)
class ObjectRecord(ObjectRegistration):
    object_id: ObjectId
    reservation_id: int
    registered_at: datetime
    status: Literal["available", "invalid", "missing", "archived"]
    status_updated_at: datetime
    status_reason: str | None


@dataclass(frozen=True, slots=True)
class ObjectPage:
    items: tuple[ObjectRecord, ...]
    next_cursor: str | None


class RegistryIssueCode(StrEnum):
    ABSENT = auto()
    EMPTY = auto()
    FOREIGN = auto()
    SCHEMA = auto()
    HISTORY = auto()
    UPGRADE_REQUIRED = auto()
    NEWER = auto()
    PASSPORT = auto()
    INTEGRITY = auto()
    FOREIGN_KEY = auto()
    COUNTER = auto()
    RESERVATION = auto()
    GAP = auto()
    OVERLAP = auto()
    COVERAGE = auto()
    OBJECT = auto()
    PUBLICATION = auto()
    GENERATION = auto()


@dataclass(frozen=True, slots=True)
class RegistryIssue:
    code: RegistryIssueCode
    address: str
    detail: str


@dataclass(frozen=True, slots=True)
class RegistryCheckReport:
    path: Path
    schema_version: int | None
    issues: tuple[RegistryIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues
