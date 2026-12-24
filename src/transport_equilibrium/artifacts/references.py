"""Strict publication identity and read-only, two-snapshot verification."""

from dataclasses import dataclass, fields
import re
from uuid import UUID

from ..core.exceptions import IdentifierError, ProjectError, ProjectPathError, VersionError
from ..core.identifiers import ObjectId, ObjectType
from ..core.versions import require_protocol
from ..project import Project
from ..registry.exceptions import (
    ObjectArgumentError, ObjectNotFoundError, RegistryCompatibilityError, RegistryError,
    RegistryIntegrityError, RegistryNotInitializedError, ReservationArgumentError, ReservationNotFoundError,
)
from ..registry.repositories import publications
from ..storage import StorageError


_TYPES = frozenset((ObjectType.DATASET, ObjectType.SPLIT, ObjectType.SCHEME,
                    ObjectType.MODEL, ObjectType.EVALUATION, ObjectType.EXPERIMENT))


class PublicationReferenceError(ProjectError, ValueError):
    """Failure of a reference check, without changing the registered status."""

    def __init__(self, object_id, stage, reason, detail):
        self.object_id = object_id
        self.stage = stage
        self.reason = reason
        self.detail = detail
        super().__init__(f"{object_id} [{stage}] {reason}: {detail}")


def _identifier(value):
    try:
        # Reconstruct even typed IDs to revalidate their fields before querying.
        if type(value) is ObjectId:
            oid = ObjectId(value.object_type, value.number)
        else:
            oid = ObjectId.parse(value)
    except (IdentifierError, AttributeError) as exc:
        raise PublicationReferenceError(value if type(value) is str else None,
                                        "input", "invalid_id", str(exc)) from exc
    if oid.object_type not in _TYPES:
        raise PublicationReferenceError(str(oid), "input", "unsupported_type", oid.object_type.name)
    return oid


@dataclass(frozen=True, slots=True)
class PublicationRef:
    """A portable v1 identity. Construction alone does not establish availability."""

    ref_version: int
    project_id: str
    object_id: str
    schema_version: int
    hash_protocol_version: int
    content_version: int
    content_hash: str
    manifest_sha256: str

    def __post_init__(self):
        oid = self.object_id
        if type(oid) is not str:
            raise PublicationReferenceError(None, "input", "invalid_id", "Expected canonical object_id string")
        _identifier(oid)
        if type(self.ref_version) is not int or self.ref_version != 1:
            raise PublicationReferenceError(oid, "input", "invalid_version", "Expected ref_version 1")
        try:
            uid = UUID(self.project_id) if type(self.project_id) is str else None
            if uid is None or uid.version != 4 or str(uid) != self.project_id:
                raise ValueError("Expected canonical UUIDv4")
        except ValueError as exc:
            raise PublicationReferenceError(oid, "input", "invalid_project_id", str(exc)) from exc
        for name in ("schema_version", "hash_protocol_version", "content_version"):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value < 2**63:
                raise PublicationReferenceError(oid, "input", "invalid_version", name)
        try:
            require_protocol("canonical", self.hash_protocol_version)
        except VersionError as exc:
            raise PublicationReferenceError(oid, "input", "unsupported_protocol", str(exc)) from exc
        for name in ("content_hash", "manifest_sha256"):
            value = getattr(self, name)
            if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
                raise PublicationReferenceError(oid, "input", "invalid_hash", name)

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict) -> "PublicationRef":
        if (type(data) is not dict or any(type(k) is not str for k in data)
                or data.keys() != {f.name for f in fields(cls)}):
            raise PublicationReferenceError(None, "input", "invalid_fields", "Expected exactly the v1 fields")
        return cls(**data)


def _snapshot(path, oid, expected_project, stage):
    label = str(oid)
    try:
        with publications.reference_session(path) as (db, _, info):
            uid = str(info.project_id)
            if expected_project is not None and uid != expected_project:
                reason = "registration_changed" if stage == "recheck" else "foreign_project"
                raise PublicationReferenceError(label, stage, reason, f"Unexpected project {uid}")
            return uid, publications.load(db, info.project_id, oid=oid)
    except RegistryNotInitializedError as exc:
        raise PublicationReferenceError(label, stage, "registry_absent", str(exc)) from exc
    except RegistryCompatibilityError as exc:
        raise PublicationReferenceError(label, stage, "incompatible_registry", str(exc)) from exc
    except (RegistryIntegrityError, ObjectArgumentError, ObjectNotFoundError, ReservationArgumentError,
            ReservationNotFoundError, StorageError, IdentifierError, ProjectPathError, VersionError) as exc:
        # The input ID was already checked. These errors concern the stored operation.
        raise PublicationReferenceError(label, stage, "integrity_error", str(exc)) from exc
    except RegistryError as exc:
        raise PublicationReferenceError(label, stage, "registry_error", str(exc)) from exc


def _check(project, oid, expected_type, expected):
    label = str(oid)
    if type(expected_type) is not ObjectType or expected_type not in _TYPES:
        raise PublicationReferenceError(label, "input", "unsupported_type", "Expected a supported ObjectType")
    if oid.object_type is not expected_type:
        raise PublicationReferenceError(label, "input", "wrong_type", f"Expected {expected_type.name}")
    if not isinstance(project, Project):
        raise PublicationReferenceError(label, "input", "invalid_project", "Expected Project")
    path = project.registry.path
    uid, op = _snapshot(path, oid, expected.project_id if expected else None, "registry")
    if op is None:
        raise PublicationReferenceError(label, "registry", "not_found", "No publication for this ID")
    if op.phase != "Registered" or op.status != "available":
        raise PublicationReferenceError(label, "registry", "unavailable", f"{op.phase}, status={op.status}")

    request, package = op.request, op.prepared
    actual = PublicationRef(1, uid, str(op.object_id), request.schema_version, request.hash_protocol_version,
                            request.content_version, request.content_hash, package.sha256)
    if expected is not None and expected != actual:
        changed = [f.name for f in fields(actual) if getattr(actual, f.name) != getattr(expected, f.name)]
        raise PublicationReferenceError(label, "registry", "mismatch", ", ".join(changed))

    # File I/O is outside both read snapshots. No recovery or status mutation.
    try:
        report = project.storage.verify(package.root, package.address,
                                        expected_sha256=actual.manifest_sha256, mode="full")
    except (ProjectError, OSError, ValueError) as exc:
        raise PublicationReferenceError(label, "files", "integrity_error", str(exc)) from exc
    if not report.ok:
        detail = "; ".join(f"{issue.address}: {issue.detail}" for issue in report.issues)
        raise PublicationReferenceError(label, "files", "integrity_error", detail)
    _, current = _snapshot(path, oid, uid, "recheck")
    if current != op:
        raise PublicationReferenceError(label, "recheck", "registration_changed",
                                        "Publication changed during verification")
    return actual


def capture_reference(project: Project, object_id: str | ObjectId, *, expected_type: ObjectType) -> PublicationRef:
    """Capture only this exact, available, fully checked publication."""
    return _check(project, _identifier(object_id), expected_type, None)


def verify_reference(project: Project, ref: PublicationRef, *, expected_type: ObjectType) -> PublicationRef:
    """Revalidate all supplied fields, including records altered outside the frozen API."""
    if type(ref) is not PublicationRef:
        raise PublicationReferenceError(None, "input", "invalid_reference", "Expected PublicationRef")
    try:
        expected = PublicationRef.from_dict(ref.to_dict())
    except AttributeError as exc:
        raise PublicationReferenceError(None, "input", "invalid_fields", str(exc)) from exc
    return _check(project, ObjectId.parse(expected.object_id), expected_type, expected)
