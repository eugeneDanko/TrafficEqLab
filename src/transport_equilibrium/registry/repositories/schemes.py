"""Scheme registry. No file IO, model allocation or transaction management."""

from ...core.hashing import canonical_bytes
from ...core.identifiers import ObjectType as T
from ...storage import CorruptPackage, PublicationConflict
from ...storage.formats.json import decode
from . import identifiers, publications

HANDLER = "register:scheme-v1:check"


def session(project):
    return identifiers._session(project.registry.path, minimum_version=9, phase="scheme")


def publication_session(project):
    return identifiers._session(project.registry.path, minimum_version=9, phase="scheme_publication")


def request(uid, descriptor):
    digest = descriptor.scheme_hash
    return publications.PublicationRequest(uid, "scheme-v1:" + digest, T.SCHEME, digest)


def check(op, descriptor):
    if (op is None or op.handler != HANDLER or op.status != "available" or op.phase != "Registered"
            or op.request != request(op.request.project_id, descriptor)):
        raise CorruptPackage("Missing, unavailable or inconsistent SCH publication")


def values(descriptor):
    return (descriptor.architecture, descriptor.scheme["version"],
            canonical_bytes(descriptor.to_dict()["scheme"]).decode(), descriptor.scheme_hash)


def find(db, digest):
    row = db.execute("""SELECT p.request_key FROM schemes s LEFT JOIN publications p
                        ON p.object_pk=s.object_pk WHERE s.scheme_hash=?""", (digest,)).fetchone()
    if row and row[0] != "scheme-v1:" + digest:
        raise PublicationConflict("Different operation for registered scheme hash")
    return row is not None


def read(db, uid, oid):
    from ...artifacts.schemes import SchemeDescriptor

    op = publications.load(db, uid, oid=oid)
    row = db.execute("""SELECT s.architecture,s.scheme_version,s.parameters_json,s.scheme_hash
                        FROM schemes s JOIN publications p USING(object_pk)
                        WHERE p.object_type='SCH' AND p.object_number=?""", (oid.number,)).fetchone()
    if not row:
        raise CorruptPackage(f"{oid}: missing scheme registration")
    descriptor = SchemeDescriptor.from_dict(dict(format_version=1, architecture=row[0],
                                                 scheme=decode(row[2].encode())))
    if row != values(descriptor):
        raise CorruptPackage(f"{oid}: noncanonical scheme registration")
    check(op, descriptor)
    return op, descriptor


def register(db, record, manifest, expected, descriptor):
    op = publications.load(db, expected.project_id, oid=record.object_id)
    check(op, descriptor)
    if op.request != expected or op.manifest != manifest:
        raise CorruptPackage("Changed SCH registration")
    db.execute("""INSERT INTO schemes(object_pk,architecture,scheme_version,parameters_json,scheme_hash)
                  SELECT object_pk,?,?,?,? FROM publications WHERE request_key=?""",
               (*values(descriptor), expected.request_key))
    if read(db, expected.project_id, record.object_id) != (op, descriptor):
        raise CorruptPackage("Changed SCH descriptor")
