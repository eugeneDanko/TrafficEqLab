"""Read-only publication checks on disposable projects and technical JSON fixtures."""

from dataclasses import replace
from datetime import UTC, datetime
import json
import shutil
import subprocess
import sys

import pytest

from test_publications import make, project, root, writer
from transport_equilibrium import Project
from transport_equilibrium.artifacts import (
    PublicationRef, PublicationReferenceError, capture_reference, verify_reference,
)
from transport_equilibrium.core.exceptions import ProjectPathError
from transport_equilibrium.core.hashing import canonical_bytes, file_sha256
from transport_equilibrium.core.identifiers import ObjectType as T
from transport_equilibrium.publication_service import PublicationRequest, PublicationService, RecoveryRequired
from transport_equilibrium.registry import ObjectRegistration, migrations
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import ObjectArgumentError, RegistryIntegrityError
from transport_equilibrium.storage import CorruptPackage, Storage


def snapshot(p):
    base = p.context.paths.project_root
    return {f.relative_to(base): file_sha256(f) if f.is_file() else None for f in base.rglob("*")}


def technical(p, kind=T.MODEL, key="technical", **versions):
    # Coordinator fixtures only. No subject-specific model, evaluation or scheme payload.
    request = PublicationRequest(p.project_id, key, kind, "a"*64, **versions)
    return p.publications.publish(request, writer=writer)


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected package access or status-changing read")


def test_six_types_real_ds_spl_portable_and_read_only(tmp_path, monkeypatch):
    from test_flat_inspection import example, h5py

    p, split = example(tmp_path / "source")
    ids = [split.dataset_id, split.split_id]
    for kind in (T.SCHEME, T.MODEL, T.EVALUATION, T.EXPERIMENT):
        ids.append(technical(p, kind, kind.name).object_id)
    before = snapshot(p)
    records = []
    calls = []
    original = Storage.verify

    def track(self, root, address, *, expected_sha256, mode):
        calls.append((root, address, expected_sha256, mode))
        return original(self, root, address, expected_sha256=expected_sha256, mode=mode)

    monkeypatch.setattr(Storage, "verify", track)
    monkeypatch.setattr(PublicationService, "get", forbidden)
    monkeypatch.setattr(h5py.h5f, "open", forbidden)
    for oid in ids:
        kind = oid.object_type
        ref = capture_reference(p, oid, expected_type=kind)
        assert capture_reference(p, str(oid), expected_type=kind) == ref
        doc = ref.to_dict()
        expected = canonical_bytes(doc)
        doc.clear()
        assert verify_reference(p, PublicationRef.from_dict(json.loads(expected)), expected_type=kind) == ref
        assert ref.project_id == str(p.project_id) and ref.object_id == str(oid)
        assert calls[-1][2:] == (ref.manifest_sha256, "full")
        assert len(set(calls[-3:])) == 1
        records.append(ref.to_dict())
    assert len(calls) == 18
    assert records[1]["manifest_sha256"] == split.registration.manifest_sha256
    assert snapshot(p) == before

    target = shutil.copytree(p.context.paths.project_root, tmp_path / "relocated")
    other = Project.open(target)
    moved_before = snapshot(other)
    code = """
import sys, json
from transport_equilibrium import Project
from transport_equilibrium.artifacts import PublicationRef, verify_reference
from transport_equilibrium.core.identifiers import ObjectType as T
from transport_equilibrium.core.hashing import canonical_bytes
project = Project.open(sys.argv[1])
rows = json.load(sys.stdin)
kinds = (T.DATASET, T.SPLIT, T.SCHEME, T.MODEL, T.EVALUATION, T.EXPERIMENT)
checked = [verify_reference(project, PublicationRef.from_dict(row), expected_type=kind).to_dict()
           for row, kind in zip(rows, kinds, strict=True)]
assert not {'torch', 'h5py'}.intersection(sys.modules)
sys.stdout.buffer.write(canonical_bytes(checked))
"""
    payload = canonical_bytes(records)
    proc = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", code, str(target)],
                          cwd=tmp_path, input=payload, capture_output=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == payload and snapshot(other) == moved_before and snapshot(p) == before


def test_exact_id_same_hash_and_max_versions(project):
    high = 2**63 - 1
    versions = dict(schema_version=high, content_version=high)
    a, b = [technical(project, key=key, **versions) for key in ("first", "second")]
    before = snapshot(project)
    one, two = [capture_reference(project, obj.object_id, expected_type=T.MODEL) for obj in (a, b)]
    assert one.content_hash == two.content_hash and one != two
    assert one.object_id != two.object_id and one.manifest_sha256 != two.manifest_sha256
    assert two.schema_version == two.content_version == high
    assert verify_reference(project, two, expected_type=T.MODEL) == two
    with pytest.raises(PublicationReferenceError, match="manifest_sha256"):
        verify_reference(project, replace(one, object_id=two.object_id), expected_type=T.MODEL)
    assert snapshot(project) == before


def test_invalid_expectations_never_read_package(project, root, monkeypatch):
    obj = technical(project)
    other = make(root / "other")
    other.registry.initialize(project_name="other")
    assert technical(other).object_id == obj.object_id
    ref = capture_reference(project, obj.object_id, expected_type=T.MODEL)
    before = snapshot(project), snapshot(other)
    monkeypatch.setattr(Storage, "verify", forbidden)
    with pytest.raises(PublicationReferenceError, match="foreign_project"):
        verify_reference(other, ref, expected_type=T.MODEL)
    with pytest.raises(PublicationReferenceError, match="wrong_type"):
        verify_reference(project, ref, expected_type=T.SCHEME)
    for key, value in (("schema_version", 2), ("content_version", 2),
                       ("content_hash", "c"*64), ("manifest_sha256", "d"*64)):
        with pytest.raises(PublicationReferenceError, match=key) as issue:
            verify_reference(project, replace(ref, **{key: value}), expected_type=T.MODEL)
        assert issue.value.reason == "mismatch"
    object.__setattr__(ref, "hash_protocol_version", 2)
    with pytest.raises(PublicationReferenceError, match="unsupported_protocol"):
        verify_reference(project, ref, expected_type=T.MODEL)
    assert (snapshot(project), snapshot(other)) == before


def test_absent_and_old_registry(root, monkeypatch):
    p = make(root / "empty")
    before = snapshot(p)
    with pytest.raises(PublicationReferenceError, match="registry_absent"):
        capture_reference(p, "MDL-0001", expected_type=T.MODEL)
    assert snapshot(p) == before and not p.registry.path.exists()
    scripts = migrations.load_scripts()
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "load_scripts", lambda: scripts[:7])
        p.registry.initialize(project_name="old")
    before = snapshot(p)
    with pytest.raises(PublicationReferenceError, match="incompatible_registry"):
        capture_reference(p, "MDL-0001", expected_type=T.MODEL)
    assert snapshot(p) == before


def test_no_publication_or_unfinished(project, monkeypatch):
    ids = project.registry.ids
    reserved = ids.reserve(T.MODEL, request_key="alone")
    standalone = ids.reserve(T.MODEL, request_key="standalone")
    project.registry.objects.register(standalone.reservation_id, ObjectRegistration(
        standalone.object_id, 1, "b"*64, 1, 1, datetime(2026, 1, 1, tzinfo=UTC)))
    req = PublicationRequest(project.project_id, "unfinished", T.MODEL, "a"*64)
    with pytest.raises(RecoveryRequired):
        project.publications.publish(req)
    op = project.publications.status(req.request_key)
    assert op.phase == "Reserved"
    before = snapshot(project)
    monkeypatch.setattr(Storage, "verify", forbidden)
    for oid in ("MDL-9999", reserved.object_id, standalone.object_id):
        with pytest.raises(PublicationReferenceError, match="not_found"):
            capture_reference(project, oid, expected_type=T.MODEL)
    with pytest.raises(PublicationReferenceError, match="unavailable"):
        capture_reference(project, op.object_id, expected_type=T.MODEL)
    assert snapshot(project) == before


@pytest.mark.parametrize("status", ["missing", "invalid", "archived"])
def test_initial_unavailable(project, monkeypatch, status):
    obj = technical(project)
    ref = capture_reference(project, obj.object_id, expected_type=T.MODEL)
    project.registry.objects.set_status(obj.object_id, expected_status="available", status=status, reason="fixture")
    before = snapshot(project)
    monkeypatch.setattr(Storage, "verify", forbidden)
    with pytest.raises(PublicationReferenceError, match=status) as issue:
        verify_reference(project, ref, expected_type=T.MODEL)
    assert (issue.value.stage, issue.value.reason) == ("registry", "unavailable")
    assert snapshot(project) == before


@pytest.mark.parametrize("statement, cause", [
    ("UPDATE files SET role='different'", RegistryIntegrityError),
    ("UPDATE publications SET manifest_json='{}'", CorruptPackage),
    ("UPDATE publications SET address='models//MDL-0001/files.manifest.json'", ProjectPathError),
    ("UPDATE publications SET staging='.'", ProjectPathError),
    ("UPDATE publications SET hash_protocol_version=2", ObjectArgumentError),
    ("UPDATE publications SET schema_version=2", RegistryIntegrityError),
    ("UPDATE publications SET content_version=2", RegistryIntegrityError),
])
def test_bad_registry_data_before_files(project, statement, cause, monkeypatch):
    obj = technical(project)
    ref = capture_reference(project, obj.object_id, expected_type=T.MODEL)
    with connection(project.registry.path, mode="rw") as db:
        db.execute(statement)
    before = snapshot(project)
    monkeypatch.setattr(Storage, "verify", forbidden)
    with pytest.raises(PublicationReferenceError) as issue:
        verify_reference(project, ref, expected_type=T.MODEL)
    error = issue.value
    assert (error.object_id, error.stage, error.reason) == ("MDL-0001", "registry", "integrity_error")
    assert isinstance(error.__cause__, cause)
    assert snapshot(project) == before


@pytest.mark.parametrize("damage", ["missing", "same_size", "manifest"])
def test_file_damage_never_changes_status(project, damage):
    obj = technical(project)
    ref = capture_reference(project, obj.object_id, expected_type=T.MODEL)
    marker = project.storage.resolve(obj.root, obj.address)
    path = marker.parent / "metadata.json"
    if damage == "missing":
        path.unlink()
    elif damage == "same_size":
        original = path.read_bytes()
        path.write_bytes(original.replace(b"2", b"3"))
        assert len(original) == path.stat().st_size and original != path.read_bytes()
    else:
        marker.write_bytes(b"{}")
    before = snapshot(project)
    for check, arg in ((capture_reference, obj.object_id), (verify_reference, ref)):
        with pytest.raises(PublicationReferenceError) as issue:
            check(project, arg, expected_type=T.MODEL)
        assert issue.value.stage == "files" and issue.value.reason == "integrity_error"
        assert issue.value.detail and issue.value.object_id == ref.object_id
    assert project.registry.objects.get(obj.object_id).status == "available"
    assert snapshot(project) == before


def test_change_between_snapshots(project, monkeypatch):
    obj = technical(project)
    ref = capture_reference(project, obj.object_id, expected_type=T.MODEL)
    original = Storage.verify
    after = []

    def external_writer(self, *args, **kwargs):
        report = original(self, *args, **kwargs)
        assert report.ok
        # A separate write transaction must be possible before the second snapshot.
        project.registry.objects.set_status(obj.object_id, expected_status="available",
                                            status="archived", reason="external writer")
        after.append(snapshot(project))
        return report

    monkeypatch.setattr(Storage, "verify", external_writer)
    with pytest.raises(PublicationReferenceError) as issue:
        verify_reference(project, ref, expected_type=T.MODEL)
    assert (issue.value.stage, issue.value.reason) == ("recheck", "registration_changed")
    assert after == [snapshot(project)]
