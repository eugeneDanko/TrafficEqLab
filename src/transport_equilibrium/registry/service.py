"""Операции реестра, привязанные к одному пути без постоянного соединения."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..core.identifiers import ObjectId, ObjectType
from . import registry
from .checks import check
from .records import (
    MigrationPlan, MigrationReport, ObjectPage, ObjectRecord, ObjectRegistration,
    ProjectInfo, RegistryCheckReport, RegistryStatus, ReservationRecord,
)
from .repositories import identifiers, objects


@dataclass(frozen=True, slots=True)
class RegistryMigrations:
    path: Path

    def plan(self) -> MigrationPlan:
        return registry.plan_migrations(self.path)

    def apply(self) -> MigrationReport:
        return registry.apply_migrations(self.path)


@dataclass(frozen=True, slots=True)
class RegistryIds:
    path: Path

    def reserve(self, object_type: ObjectType, *, request_key: str) -> ReservationRecord:
        return identifiers.reserve(self.path, object_type, request_key=request_key)

    def reserve_range(self, object_type: ObjectType, *, count: int, request_key: str) -> ReservationRecord:
        return identifiers.reserve_range(self.path, object_type, count=count, request_key=request_key)

    def get_reservation(self, reservation_id: int) -> ReservationRecord:
        return identifiers.get_reservation(self.path, reservation_id)

    def get_reservation_by_key(self, request_key: str) -> ReservationRecord:
        return identifiers.get_reservation_by_key(self.path, request_key)

    def cancel_reservation(self, reservation_id: int) -> ReservationRecord:
        return identifiers.cancel_reservation(self.path, reservation_id)

    def counters(self) -> Mapping[ObjectType, int]:
        return identifiers.counters(self.path)


@dataclass(frozen=True, slots=True)
class RegistryObjects:
    path: Path

    def register(self, reservation_id: int, item: ObjectRegistration) -> ObjectRecord:
        return objects.register(self.path, reservation_id, item)

    def register_many(self, reservation_id: int, items: Iterable[ObjectRegistration]) -> tuple[ObjectRecord, ...]:
        return objects.register_many(self.path, reservation_id, items)

    def get(self, object_id: ObjectId | str) -> ObjectRecord:
        return objects.get(self.path, object_id)

    def get_record(self, object_id: ObjectId | str) -> ObjectRecord:
        return objects.get_record(self.path, object_id)

    def exists(self, object_id: ObjectId | str) -> bool:
        return objects.exists(self.path, object_id)

    def set_status(
        self, object_id: ObjectId | str, *, expected_status: str, status: str,
        reason: str | None = None, verified: bool = False,
    ) -> ObjectRecord:
        return objects.set_status(
            self.path, object_id, expected_status=expected_status, status=status,
            reason=reason, verified=verified,
        )

    def find(
        self, *, object_type: ObjectType | None = None, status: str | None = "available",
        min_number: int | None = None, max_number: int | None = None, schema_version: int | None = None,
        registered_from: datetime | None = None, registered_to: datetime | None = None,
        content_hash: str | None = None, hash_protocol_version: int | None = None,
        content_version: int | None = None, limit: int = 100, cursor: str | None = None,
    ) -> ObjectPage:
        return objects.find(
            self.path, object_type=object_type, status=status, min_number=min_number,
            max_number=max_number, schema_version=schema_version, registered_from=registered_from,
            registered_to=registered_to, content_hash=content_hash, hash_protocol_version=hash_protocol_version,
            content_version=content_version, limit=limit, cursor=cursor,
        )

    def find_by_hash(
        self, *, object_type: ObjectType, content_hash: str, hash_protocol_version: int,
        content_version: int, status: str | None = "available", schema_version: int | None = None,
        limit: int = 100, cursor: str | None = None,
    ) -> ObjectPage:
        return objects.find_by_hash(
            self.path, object_type=object_type, content_hash=content_hash,
            hash_protocol_version=hash_protocol_version, content_version=content_version,
            status=status, schema_version=schema_version, limit=limit, cursor=cursor,
        )


@dataclass(frozen=True, slots=True)
class Registry:
    path: Path

    def check(self) -> RegistryCheckReport:
        return check(self.path)

    def status(self) -> RegistryStatus:
        return registry.inspect_registry(self.path)

    def initialize(self, *, project_name: str) -> ProjectInfo:
        return registry.initialize(self.path, project_name=project_name)

    def info(self) -> ProjectInfo:
        return registry.read_project_info(self.path)

    @property
    def migrations(self) -> RegistryMigrations:
        return RegistryMigrations(self.path)

    @property
    def ids(self) -> RegistryIds:
        return RegistryIds(self.path)

    @property
    def objects(self) -> RegistryObjects:
        return RegistryObjects(self.path)
