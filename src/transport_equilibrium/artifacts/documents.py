"""Common protocol for immutable JSON packages. No decisions about their scientific contents."""

from pathlib import PurePosixPath

from ..core.hashing import content_hash
from ..core.identifiers import ObjectId
from ..publication_service import PublicationHandler
from ..registry.repositories import publications
from ..registry.repositories.identifiers import _session
from ..storage import CorruptPackage, FileSpec, PublicationConflict
from ..storage.formats.json import decode, encode
from ..storage.manifest import NAME
from .references import PublicationRef, capture_reference, verify_reference


def ensure(ok, reason):
    if not ok:
        raise CorruptPackage(reason)


def link(db, uid, ref, kind):
    oid = ObjectId.parse(ref.object_id, expected_type=kind)
    op = publications.load(db, uid, oid=oid)
    ensure(op and op.phase == "Registered" and op.status == "available"
           and str(uid) == ref.project_id and op.prepared.sha256 == ref.manifest_sha256
           and all(getattr(op.request, k) == getattr(ref, k) for k in (
               "schema_version", "hash_protocol_version", "content_version", "content_hash")),
           f"Missing or changed input {oid}")
    pk, = db.execute("SELECT object_pk FROM publications WHERE request_key=?", (op.request.request_key,)).fetchone()
    return op, pk


class Documents:
    def __init__(self, project, kind, name, minimum, fields):
        self.project, self.kind, self.name, self.minimum = project, kind, name, minimum
        self.specs = {k+".json": FileSpec(name+"-"+k, tuple(v)) for k, v in fields.items()}

    def session(self, *, current=False):
        phase = self.name + ("_publication" if current else "")
        return _session(self.project.registry.path, minimum_version=self.minimum, phase=phase)

    def request(self, uid, docs, key):
        digest = content_hash(self.name + "-publication", docs, version=1)
        return publications.PublicationRequest(uid, key, self.kind, digest)

    def package(self, folder, manifest, expected=None):
        ensure({f.path: f.spec for f in manifest.files} == self.specs
               and {f.name for f in folder.iterdir()} == set(self.specs) | {NAME}
               and (folder/NAME).read_bytes() == manifest.bytes(), "Unexpected package layout")
        docs = {}
        for entry in manifest.files:
            file = folder/entry.path
            ensure(not file.is_symlink() and file.is_file() and file.stat().st_size == entry.size, entry.path)
            data = file.read_bytes()
            value = decode(data)
            ensure(encode(value) == data, "Noncanonical document")
            docs[file.stem] = value
        if expected is not None:
            ensure(encode(expected) == encode(docs), "Changed prepared documents")
        return docs

    def snapshot(self, value):
        p = self.project
        ref = (verify_reference(p, value, expected_type=self.kind) if type(value) is PublicationRef
               else capture_reference(p, value, expected_type=self.kind))
        with self.session() as (db, _, info):
            op, pk = link(db, info.project_id, ref, self.kind)
        folder = p.storage.resolve(op.prepared.root, op.prepared.address).parent
        docs = self.package(folder, op.manifest)
        ensure(op.handler == f"register:{self.name}-v1:check" and
               op.request == self.request(info.project_id, docs, op.request.request_key),
               "Wrong document handler or publication hash")
        return ref, op, pk, docs

    def publish(self, uid, docs, key, prepare, register):
        request = self.request(uid, docs, key)
        with self.session(current=True) as (db, _, info):
            ensure(info.project_id == uid, "Wrong project")
            old = publications.load(db, uid, key=key)
        if old:
            if old.request != request or old.handler != f"register:{self.name}-v1:check":
                raise PublicationConflict("Different original request")
            if old.phase == "Registered":
                return old.object_id, True
        context = None

        def writer(stage):
            for name, value in docs.items():
                stage.write(name+".json", value)
            return self.specs

        def validate(stage, manifest):
            self.package(stage.file(NAME).parent, manifest, docs)

        def verify(op):
            nonlocal context
            ensure(op.request == request, "Changed publication request")
            marker = self.project.storage.resolve(op.prepared.root, op.prepared.address)
            if op.phase == "Prepared" and not marker.exists():
                marker = self.project.storage.resolve(op.prepared.root, str(PurePosixPath(op.prepared.staging)/NAME))
            self.package(marker.parent, op.manifest, docs)
            if op.phase == "Published":
                context = prepare()

        def commit(db, record, manifest):
            op = publications.load(db, uid, oid=record.object_id)
            ensure(context is not None and op and op.request == request and op.manifest == manifest
                   and op.status == "available" and op.handler == handler.identity, "Changed registration")
            pk, = db.execute("SELECT object_pk FROM publications WHERE request_key=?", (key,)).fetchone()
            register(db, pk, context, record, manifest)
            ensure(publications.load(db, uid, oid=record.object_id) == op, "Changed object after registration")

        handler = PublicationHandler(self.name+"-v1", validate, commit, before_register=verify, before_publish=verify)
        result = self.project.publications.publish(request, writer=writer, validator=handler)
        return result.object_id, result.reused
