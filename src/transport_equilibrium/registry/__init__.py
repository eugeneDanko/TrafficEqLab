"""Управление реестром, резервирование идентификаторов и каталог объектов."""

from .records import ObjectPage, ObjectRecord, ObjectRegistration, RegistryCheckReport, RegistryIssue, RegistryIssueCode

from .registry import (
    apply_migrations,
    initialize,
    inspect_registry,
    plan_migrations,
    read_project_info,
)

from .repositories.identifiers import (
    cancel_reservation,
    counters,
    get_reservation,
    get_reservation_by_key,
    reserve,
    reserve_range,
)

from .repositories.objects import (
    exists, find, find_by_hash, get, get_record, register, register_many, set_status,
)

from .service import Registry

__all__ = [
    "Registry", "RegistryCheckReport", "RegistryIssue", "RegistryIssueCode",
    "ObjectPage", "ObjectRecord", "ObjectRegistration",
    "exists", "find", "find_by_hash", "get", "get_record", "register", "register_many", "set_status",
    "cancel_reservation", "counters", "get_reservation", "get_reservation_by_key", "reserve", "reserve_range",
    "apply_migrations", "initialize", "inspect_registry", "plan_migrations", "read_project_info",
]
