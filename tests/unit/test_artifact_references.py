"""Publication reference wire contract, independent of registry and backends."""

from dataclasses import FrozenInstanceError, replace
import json
import subprocess
import sys
from uuid import UUID

import pytest

from transport_equilibrium.artifacts import (
    PublicationRef, PublicationReferenceError, capture_reference, verify_reference,
)
from transport_equilibrium.core.hashing import canonical_bytes
from transport_equilibrium.core.identifiers import ObjectId, ObjectType as T
from transport_equilibrium.registry.repositories import publications


MAX = 2**63 - 1
UID = "eaf2bb74-f1a8-42fb-9822-3ad6ea7087b9"
DATA = dict(ref_version=1, project_id=UID, object_id="SCH-0001", schema_version=MAX,
            hash_protocol_version=1, content_version=MAX, content_hash="b"*64, manifest_sha256="0"*64)


class Text(str):
    pass


class Number(int):
    pass


@pytest.mark.parametrize("kind", [T.DATASET, T.SPLIT, T.SCHEME, T.MODEL, T.EVALUATION, T.EXPERIMENT])
def test_wire_identity_and_immutable_values(kind):
    data = dict(DATA, object_id=str(ObjectId(kind, MAX)))
    ref = PublicationRef(**data)
    assert ref.to_dict() == data
    exported = ref.to_dict()
    encoded = canonical_bytes(exported)
    exported.clear()
    assert canonical_bytes(ref.to_dict()) == encoded
    assert PublicationRef.from_dict(json.loads(encoded)) == ref
    with pytest.raises(FrozenInstanceError):
        ref.schema_version = 1
    with pytest.raises(PublicationReferenceError):
        replace(ref, content_version=False)


@pytest.mark.parametrize("field", ["ref_version", "schema_version", "content_version", "hash_protocol_version"])
@pytest.mark.parametrize("value", [True, False, 0, -1, 2**63, 1., "1", None, Number(1)])
def test_strict_version(field, value):
    invalid(dict(DATA, **{field: value}))


def invalid(doc):
    for make in (lambda: PublicationRef(**doc), lambda: PublicationRef.from_dict(doc)):
        with pytest.raises(PublicationReferenceError) as failure:
            make()
        assert failure.value.stage == "input" and failure.value.detail


@pytest.mark.parametrize("field,value", [
    ("ref_version", 2), ("hash_protocol_version", 2),
    ("project_id", UID.upper()), ("project_id", UID.replace("-", "")), ("project_id", UUID(UID)),
    ("project_id", "not a UUID"), ("project_id", UID.replace("-42fb-", "-12fb-")),
    ("project_id", Text(UID)), ("object_id", "SCH-01"), ("object_id", "sch-0001"),
    ("object_id", "SCH-00001"), ("object_id", "SCH-0000"), ("object_id", "SCH-0001 "),
    ("object_id", "G-0001"), ("object_id", "BLK-000001"), ("object_id", "NET-0001"),
    ("object_id", ObjectId(T.SCHEME, 1)), ("object_id", Text("SCH-0001")),
])
def test_identifier_or_protocol(field, value):
    invalid(dict(DATA, **{field: value}))


@pytest.mark.parametrize("field", ["content_hash", "manifest_sha256"])
@pytest.mark.parametrize("value", ["a"*63, "a"*65, "A"*64, "g"*64, "a"*64+"\n", Text("a"*64), b"a"*64, None])
def test_hashes(field, value):
    invalid(dict(DATA, **{field: value}))


def test_exact_fields_and_exact_key_types():
    for key in DATA:
        doc = DATA.copy()
        value = doc.pop(key)
        with pytest.raises(PublicationReferenceError):
            PublicationRef.from_dict(doc)
        doc[Text(key)] = value
        assert doc == DATA
        with pytest.raises(PublicationReferenceError):
            PublicationRef.from_dict(doc)
    for doc in (None, [], list(DATA.items()), dict(DATA, path="foreign"), {**DATA, 1: True}):
        with pytest.raises(PublicationReferenceError):
            PublicationRef.from_dict(doc)


def test_validate_inputs_again_before_io(monkeypatch):
    monkeypatch.setattr(publications, "session", lambda *a, **k: pytest.fail("database access"))
    for name in DATA:
        ref = PublicationRef(**DATA)
        object.__setattr__(ref, name, True)
        with pytest.raises(PublicationReferenceError) as error:
            verify_reference(None, ref, expected_type=T.SCHEME)
        assert error.value.stage == "input" and error.value.reason != "invalid_project"
    ref = PublicationRef(**DATA)
    object.__delattr__(ref, "project_id")
    with pytest.raises(PublicationReferenceError, match="invalid_fields"):
        verify_reference(None, ref, expected_type=T.SCHEME)
    with pytest.raises(PublicationReferenceError, match="invalid_reference"):
        verify_reference(None, DATA, expected_type=T.SCHEME)
    for expected in ("SCH", None, True, T.GRAPH, T.MODEL):
        with pytest.raises(PublicationReferenceError, match="type"):
            capture_reference(None, "SCH-0001", expected_type=expected)
    oid = ObjectId(T.SCHEME, 1)
    object.__setattr__(oid, "number", True)
    with pytest.raises(PublicationReferenceError, match="invalid_id"):
        capture_reference(None, oid, expected_type=T.SCHEME)


def test_import_and_deserialize_without_numerics_or_registry():
    code = """
import sys, json
def forbid(event, args):
    if event == 'sqlite3.connect':
        raise AssertionError('database access')
sys.addaudithook(forbid)
from transport_equilibrium.artifacts import PublicationRef
doc = json.loads(sys.argv[1])
assert PublicationRef.from_dict(doc).to_dict() == doc
assert not {'torch', 'numpy', 'h5py', 'networkx'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", code, json.dumps(DATA)],
                   check=True, timeout=30)
