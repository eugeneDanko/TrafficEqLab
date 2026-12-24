"""Registration and exact lookup of a complete, stateless architecture description."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import PurePosixPath


from ...core.identifiers import ObjectId, ObjectType as T
from ...publication_service import PublicationHandler
from ...registry.exceptions import RegistryIntegrityError
from ...registry.repositories import publications, schemes as sql
from ...storage import CorruptPackage, FileSpec, PublicationConflict
from ...storage.formats.json import encode
from ...storage.manifest import NAME
from ..references import PublicationRef, capture_reference, verify_reference
from .records import describe_scheme

SPEC = FileSpec("scheme", ("architecture", "scheme", "format_version"))


@dataclass(frozen=True, slots=True)
class SchemePublication:
    scheme_id: ObjectId
    scheme_hash: str
    reference: PublicationRef
    reused: bool


@dataclass(frozen=True, slots=True)
class LoadedScheme:
    architecture: object
    scheme: object
    reference: PublicationRef

    @property
    def scheme_id(self):
        return ObjectId.parse(self.reference.object_id, expected_type=T.SCHEME)

    @property
    def scheme_hash(self):
        return self.reference.content_hash


def _check_manifest(manifest, descriptor):
    payload = encode(descriptor.to_dict())
    if (len(manifest.files) != 1 or manifest.files[0].path != "scheme.json"
            or manifest.files[0].spec != SPEC or manifest.files[0].size != len(payload)
            or manifest.files[0].sha256 != sha256(payload).hexdigest()):
        raise CorruptPackage("Unexpected SCH manifest or scheme digest")
    return payload


def _package(marker, manifest, descriptor):
    payload = _check_manifest(manifest, descriptor)
    file = marker.with_name("scheme.json")
    if (file.is_symlink() or file.is_junction() or file.stat().st_size != len(payload)
            or {p.name for p in marker.parent.iterdir()} != {NAME, "scheme.json"}
            or marker.read_bytes() != manifest.bytes()
            or file.read_bytes() != payload):
        raise CorruptPackage("Unexpected scheme.json or package contents")


def _final(project, op, descriptor):
    _package(project.storage.resolve(op.prepared.root, op.prepared.address), op.manifest, descriptor)


def _publish(project, descriptor):
    with sql.publication_session(project) as (db, _, info):
        request = sql.request(info.project_id, descriptor)
        if (request.content_hash != descriptor.scheme_hash
                or request.request_key != "scheme-v1:" + descriptor.scheme_hash):
            raise PublicationConflict("Original SCH description required")
        old = publications.load(db, info.project_id, key=request.request_key)
        if sql.find(db, descriptor.scheme_hash) and (not old or old.phase != "Registered"):
            raise PublicationConflict("Missing registered SCH operation")
        if old and (old.request != request or old.handler != sql.HANDLER):
            raise PublicationConflict("Conflicting SCH request")
    if old and old.phase == "Registered":
        return old.object_id, True

    def writer(stage):
        stage.write("scheme.json", descriptor.to_dict())
        return {"scheme.json": SPEC}

    def before_publish(op):
        _check_manifest(op.manifest, descriptor)
        target = project.storage.resolve(op.prepared.root, op.prepared.address)
        marker = target if target.exists() else project.storage.resolve(
            op.prepared.root, str(PurePosixPath(op.prepared.staging) / NAME))
        _package(marker, op.manifest, descriptor)

    handler = PublicationHandler(
        "scheme-v1", lambda stage, manifest: _package(stage.file(NAME), manifest, descriptor),
        lambda db, record, manifest: sql.register(db, record, manifest, request, descriptor),
        before_register=lambda op: _final(project, op, descriptor), before_publish=before_publish)
    try:
        result = project.publications.publish(request, writer=writer, validator=handler)
    except RegistryIntegrityError:
        with sql.session(project) as (db, _, info):
            if not sql.find(db, descriptor.scheme_hash):
                raise
            winner = publications.load(db, info.project_id, key=request.request_key)
            sql.check(winner, descriptor)
        return winner.object_id, True
    return result.object_id, result.reused


@dataclass(frozen=True, slots=True)
class SchemeService:
    project: object

    def publish(self, architecture, scheme):
        descriptor = describe_scheme(architecture, scheme)
        oid, reused = _publish(self.project, descriptor)
        loaded = self.load(oid)
        if describe_scheme(loaded.architecture, loaded.scheme) != descriptor:
            raise PublicationConflict("Different SCH description")
        return SchemePublication(oid, descriptor.scheme_hash, loaded.reference, reused)

    def load(self, scheme_id):
        project = self.project
        if type(scheme_id) is PublicationRef:
            ref = verify_reference(project, scheme_id, expected_type=T.SCHEME)
        else:
            ref = capture_reference(project, scheme_id, expected_type=T.SCHEME)
        oid = ObjectId.parse(ref.object_id, expected_type=T.SCHEME)

        def snapshot():
            with sql.session(project) as (db, _, info):
                op, descriptor = sql.read(db, info.project_id, oid)
                if (str(info.project_id), op.prepared.sha256, descriptor.scheme_hash) != (
                        ref.project_id, ref.manifest_sha256, ref.content_hash):
                    raise CorruptPackage("SCH reference changed")
                return op, descriptor

        op, descriptor = snapshot()
        _final(project, op, descriptor)
        if snapshot() != (op, descriptor):
            raise CorruptPackage("SCH registration changed during verification")
        return LoadedScheme(*descriptor.restore(), ref)
