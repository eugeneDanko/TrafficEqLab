"""Historical read contracts with real, populated disposable registries."""

from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
import shutil
import sqlite3
from uuid import uuid4

import pytest

from test_artifact_reference_projects import forbidden, snapshot, technical
from test_dataset_migration import generate
from test_dataset_publication import create
from test_experiment_validation import settings
from test_flat_inspection import example, h5py
from test_publications import make, writer
from test_split_package import build, spec
from transport_equilibrium import Project
from transport_equilibrium.artifacts import PublicationReferenceError, capture_reference, verify_reference
from transport_equilibrium.core.identifiers import ObjectType as T
from transport_equilibrium.datasets import DatasetSpec
from transport_equilibrium.experiments import compile_design, validate_conditions
from transport_equilibrium.publication_service import PublicationRequest
from transport_equilibrium.registry import ObjectRegistration, migrations
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import (
    MigrationError, RegistryBusyError, RegistryCompatibilityError, RegistryIntegrityError,
)
from transport_equilibrium.registry.repositories import identifiers, publications, runs, splits
from transport_equilibrium.splitting.service import SplitService
from transport_equilibrium.storage import Storage


@pytest.fixture(autouse=True)
def original_supply(monkeypatch):
    # These probes exercise the v8 contract with a synthetic ninth resource.
    supply(monkeypatch, migrations.load_scripts()[:8])


def step(version=9, *, broken=False):
    name = f"probe_{version}"
    sql = f"CREATE TABLE {name} (id INTEGER PRIMARY KEY) STRICT;\n"
    if broken:
        sql += "INSERT INTO missing_table VALUES(1);\n"
    return migrations.Script(migrations.MigrationStep(version, name, sha256(sql.encode()).hexdigest()), sql)


def supply(patch, scripts):
    patch.setattr(migrations, "load_scripts", lambda: scripts)


def tables(p):
    with connection(p.registry.path, mode="ro") as db:
        names = db.execute("SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'")
        return {name: list(db.execute(f'SELECT * FROM "{name}" ORDER BY 1')) for name, in names}


def conditions(p, **expect):
    request = settings()
    request["data"].update(expect)
    return validate_conditions(compile_design(condition=request), project=p)


def references(p):
    return {t: capture_reference(p, oid, expected_type=t) for t, oid in (
        (T.DATASET, "DS-0001"), (T.SPLIT, "SPL-0001"), (T.SCHEME, "SCH-0001"))}


@pytest.fixture(scope="module")
def populated(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        supply(patch, migrations.load_scripts()[:8])
        p, _ = example(tmp_path_factory.mktemp("v8"))
        obj = technical(p, T.SCHEME)
        return p.context.paths.project_root, obj, references(p)


@pytest.fixture
def copy8(populated, tmp_path):
    root, obj, refs = populated
    return Project.open(shutil.copytree(root, tmp_path / "copy")), obj, refs


def assert_closed(p, request, reservation):
    path = p.registry.path
    for context in (runs.session(p), publications.session(path), identifiers._session(path)):
        with pytest.raises(RegistryCompatibilityError), context:
            pytest.fail("general historical read")
    registration = ObjectRegistration(reservation.object_id, 1, "b"*64, 1, 1, datetime(2026, 1, 1, tzinfo=UTC))
    for action in (p.registry.info, lambda: p.project_id,
                   lambda: p.registry.ids.reserve(T.MODEL, request_key="later"),
                   lambda: p.registry.objects.register(reservation.reservation_id, registration),
                   lambda: p.registry.objects.set_status("G-0001", expected_status="available",
                                                         status="invalid", reason="blocked"),
                   lambda: p.publications.publish(request, writer=writer),
                   lambda: p.publications.recover("technical"),
                   lambda: p.datasets.recover(request_key="absent"),
                   lambda: p.splits.recover(request_key="absent")):
        with pytest.raises(RegistryCompatibilityError):
            action()


@pytest.mark.parametrize("version", [6, 7, 8])
def test_matrix(tmp_path, monkeypatch, version):
    scripts = migrations.load_scripts()
    assert len(scripts) == 8
    with monkeypatch.context() as patch:
        supply(patch, scripts[:version])
        if version == 6:
            p = create(tmp_path)
            generate(p, "gen")
        elif version == 7:
            p = build(tmp_path)
        else:
            p, split = example(tmp_path)
            technical(p, T.SCHEME)
            refs = references(p)
            digest = conditions(p).require()[0].condition_hash
        request = PublicationRequest(p.project_id, "later", T.MODEL, "a"*64)
        reservation = p.registry.ids.reserve(T.MODEL, request_key="standalone")
        source = DatasetSpec("preview", run_ids=["RUN-000001"])
        records = list(p.generation.iter_samples(run_ids=source.run_ids))
        assert records
        preview = p.datasets.preview(source)
        if version >= 7:
            ds = p.datasets.load("DS-0001")
            split_spec = spec() if version == 7 else split.preview.spec
            plan = p.splits.preview(split_spec)
            audit = p.splits.audit(plan)
            assert audit.can_publish
    before, state = snapshot(p), tables(p)
    nine = (*scripts, step())
    supply(monkeypatch, nine)
    p = Project.open(tmp_path)
    assert p.registry.status().state == "upgrade_required"
    assert p.registry.migrations.plan().pending == tuple(s.step for s in nine[version:])
    assert_closed(p, request, reservation)
    monkeypatch.setattr(h5py.h5f, "open", forbidden)
    assert list(p.generation.iter_samples(run_ids=source.run_ids)) == records
    assert p.datasets.preview(source) == preview
    with pytest.raises(RegistryCompatibilityError):
        p.datasets.publish(preview, request_key="standalone")
    if version >= 7:
        assert p.datasets.load("DS-0001").publication_hash == ds.publication_hash
        again = p.splits.preview(split_spec)
        assert again == plan and p.splits.audit(again) == audit
    else:
        with pytest.raises(RegistryCompatibilityError):
            p.datasets.load("DS-0001")
    if version == 8:
        with pytest.raises(RegistryCompatibilityError):
            p.splits.publish(plan, audit=audit, request_key="technical")
        assert p.splits.load("SPL-0001").registration == split.registration
        assert conditions(p).require()[0].condition_hash == digest
        assert references(p) == refs
        for kind, ref in refs.items():
            assert verify_reference(p, ref, expected_type=kind) == ref
    else:
        with pytest.raises(RegistryCompatibilityError):
            p.splits.load("SPL-0001")
        with pytest.raises(PublicationReferenceError, match="incompatible_registry"):
            capture_reference(p, "SCH-0001", expected_type=T.SCHEME)
    assert tables(p) == state and snapshot(p) == before


def test_rollback_upgrade_and_newer_database(copy8, monkeypatch):
    p, obj, refs = copy8
    scripts = migrations.load_scripts()
    state, tree = tables(p), snapshot(p)
    uid = p.project_id
    original = p.splits.load("SPL-0001").registration
    digest = conditions(p).require()[0].condition_hash
    with monkeypatch.context() as patch:
        supply(patch, (*scripts, step(broken=True)))
        with pytest.raises(MigrationError) as failure:
            p.registry.migrations.apply()
        assert failure.value.version == 9 and failure.value.applied_versions == ()
    assert tables(p) == state and snapshot(p) == tree
    with monkeypatch.context() as patch:
        supply(patch, (*scripts, step()))
        assert p.registry.status().state == "upgrade_required" and references(p) == refs
        with pytest.raises(RegistryCompatibilityError):
            p.registry.ids.reserve(T.MODEL, request_key="later")
        assert snapshot(p) == tree
        report = p.registry.migrations.apply()
        assert (report.previous_version, report.current_version) == (8, 9)
        assert not p.registry.migrations.plan().pending and p.project_id == uid
        updated = tables(p)
        assert updated.pop("probe_9") == []
        assert updated["schema_migrations"].pop()[:3] == (9, "probe_9", step().step.checksum)
        assert updated == state
        db_path = p.registry.path.relative_to(p.context.paths.project_root)
        before = snapshot(p)
        assert before.keys() == tree.keys()
        assert {k for k in tree if tree[k] != before[k]} == {db_path}
        assert references(p) == refs
        for kind, ref in refs.items():
            assert verify_reference(p, ref, expected_type=kind) == ref
        assert p.splits.load("SPL-0001").registration == original
        assert conditions(p).require()[0].condition_hash == digest
        assert snapshot(p) == before
        assert p.registry.ids.reserve(T.MODEL, request_key="later").object_id is not None
        with connection(p.registry.path, mode="ro") as db:
            assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
            assert not db.execute("PRAGMA foreign_key_check").fetchall()
    before = snapshot(p)
    assert p.registry.status().state == "newer"
    with pytest.raises(RegistryCompatibilityError):
        p.splits.load("SPL-0001")
    with pytest.raises(PublicationReferenceError, match="incompatible_registry"):
        capture_reference(p, obj.object_id, expected_type=T.SCHEME)
    with pytest.raises(RegistryCompatibilityError):
        p.registry.ids.reserve(T.MODEL, request_key="newer")
    assert snapshot(p) == before


@pytest.mark.parametrize("damage", [
    "DELETE FROM schema_migrations WHERE version=2",
    "UPDATE schema_migrations SET name='changed' WHERE version=4",
    "UPDATE schema_migrations SET checksum=lower(hex(zeroblob(32))) WHERE version=8",
    "CREATE TABLE unexpected(id INTEGER PRIMARY KEY) STRICT",
    "UPDATE project_info SET created_at='invalidZ'",
    "DELETE FROM id_counters WHERE object_type='EVL'",
])
def test_corrupt_prefix(copy8, monkeypatch, damage):
    p, _, refs = copy8
    with connection(p.registry.path, mode="rw") as db:
        db.execute(damage)
    supply(monkeypatch, (*migrations.load_scripts(), step()))
    before = snapshot(p)
    monkeypatch.setattr(Storage, "verify", forbidden)
    with pytest.raises(RegistryIntegrityError):
        p.splits.load("SPL-0001")
    with pytest.raises(PublicationReferenceError, match="integrity_error") as error:
        verify_reference(p, refs[T.SCHEME], expected_type=T.SCHEME)
    assert isinstance(error.value.__cause__, RegistryIntegrityError)
    assert not conditions(p).ok
    assert snapshot(p) == before


def test_independent_passport(copy8, monkeypatch):
    p, _, refs = copy8
    supply(monkeypatch, (*migrations.load_scripts(), step()))
    before = snapshot(p)
    other = uuid4()
    with pytest.raises(PublicationReferenceError, match="foreign_project"):
        verify_reference(p, replace(refs[T.SCHEME], project_id=str(other)), expected_type=T.SCHEME)
    original = p.splits.load("SPL-0001")
    assert not conditions(p, split_hash="0"*64).ok
    assert not conditions(p, project_id=str(other)).ok
    monkeypatch.setattr(SplitService, "load", lambda self, oid: original)
    assert conditions(p, split_id="SPL-0002").summary["errors"][0]["reason"] == "wrong_split"
    foreign = replace(original, registration=replace(original.registration, project_id=other))
    monkeypatch.setattr(SplitService, "load", lambda self, oid: foreign)
    report = conditions(p)
    assert not report.ok and report.summary["errors"][0]["reason"] == "foreign_project"
    assert snapshot(p) == before


def test_recheck_after_concurrent_change(copy8, monkeypatch):
    p, obj, refs = copy8
    scripts = migrations.load_scripts()
    supply(monkeypatch, (*scripts, step()))
    verify = Storage.verify
    after = []

    def external_writer(self, *args, **kwargs):
        result = verify(self, *args, **kwargs)
        assert result.ok
        with monkeypatch.context() as patch:
            supply(patch, scripts)
            p.registry.objects.set_status(obj.object_id, expected_status="available",
                                          status="archived", reason="external")
        after.append(snapshot(p))
        return result

    monkeypatch.setattr(Storage, "verify", external_writer)
    with pytest.raises(PublicationReferenceError) as error:
        verify_reference(p, refs[T.SCHEME], expected_type=T.SCHEME)
    assert (error.value.stage, error.value.reason) == ("recheck", "registration_changed")
    assert after == [snapshot(p)]


def test_ro_snapshots_and_same_size_change(copy8, monkeypatch):
    p, obj, refs = copy8
    supply(monkeypatch, (*migrations.load_scripts(), step()))
    original = sqlite3.connect
    modes = []

    def inspect(uri, /, *args, **kwargs):
        if str(uri).partition("?")[0] == p.registry.path.as_uri():
            modes.append(uri.partition("?")[2])
            assert modes[-1] == "mode=ro"
        return original(uri, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", inspect)
    before = snapshot(p)
    assert verify_reference(p, refs[T.SCHEME], expected_type=T.SCHEME) == refs[T.SCHEME]
    assert len(modes) == 2 and snapshot(p) == before
    file = p.storage.resolve(obj.root, obj.address).parent / "metadata.json"
    old = file.read_bytes()
    file.write_bytes(old.replace(b"2", b"3"))
    assert file.read_bytes() != old and file.stat().st_size == len(old)
    after = snapshot(p)
    with pytest.raises(PublicationReferenceError, match="integrity_error") as error:
        verify_reference(p, refs[T.SCHEME], expected_type=T.SCHEME)
    assert error.value.stage == "files" and len(modes) == 3
    assert snapshot(p) == after


def test_empty_and_unsupported(tmp_path, monkeypatch):
    scripts = migrations.load_scripts()
    p = make(tmp_path)
    empty = snapshot(p)
    with monkeypatch.context() as patch:
        supply(patch, (*scripts, step()))
        assert p.registry.status().state == "absent"
        with pytest.raises(PublicationReferenceError, match="registry_absent"):
            capture_reference(p, "SCH-0001", expected_type=T.SCHEME)
        assert not conditions(p).ok
        assert snapshot(p) == empty and not p.registry.path.exists()
    with monkeypatch.context() as patch:
        supply(patch, scripts[:5])
        p.registry.initialize(project_name="legacy")
    before = snapshot(p)
    supply(monkeypatch, (*scripts, step()))
    assert p.registry.migrations.plan().current_version == 5
    with pytest.raises(RegistryCompatibilityError), runs.catalog_session(p):
        pytest.fail("catalog on v5")
    assert snapshot(p) == before


def test_closed_by_default(copy8, monkeypatch):
    p, _, refs = copy8
    before = snapshot(p)
    nine = (*migrations.load_scripts(), step())
    supply(monkeypatch, nine)
    for phase, minimum, write in (("other", 8, False), ("split", 7, False), ("dataset", 6, False),
                                  ("publication_reference", 8, True), ("sample_catalog", 6, True),
                                  ("split", 8, True), ("dataset", 7, True)):
        with pytest.raises(RegistryCompatibilityError), identifiers._session(
            p.registry.path, phase=phase, minimum_version=minimum, write=write
        ):
            pytest.fail("historical access outside policy")
    supply(monkeypatch, (*nine, step(10), step(11), step(12), step(13), step(14), step(15)))
    with pytest.raises(RegistryCompatibilityError), splits.session(p):
        pytest.fail("untested package")
    with pytest.raises(PublicationReferenceError, match="incompatible_registry"):
        verify_reference(p, refs[T.SCHEME], expected_type=T.SCHEME)
    assert snapshot(p) == before


@pytest.mark.parametrize("change", ["UPDATE project_info SET project_name='replaced'",
                                    "CREATE TABLE unexpected(id INTEGER PRIMARY KEY) STRICT"])
def test_write_rechecks_live_database(copy8, monkeypatch, change):
    p, _, _ = copy8
    supply(monkeypatch, (*migrations.load_scripts(), step()))
    p.registry.migrations.apply()
    after = []

    def switch(path, *, mode):
        if mode == "rw":
            with connection(path, mode="rw") as db:
                db.execute(change)
            after.append(snapshot(p))
        return connection(path, mode=mode)

    monkeypatch.setattr(identifiers, "connection", switch)
    with pytest.raises(RegistryIntegrityError):
        p.registry.ids.reserve(T.MODEL, request_key="raced")
    assert after == [snapshot(p)]


def test_busy_is_not_incompatibility(copy8, monkeypatch):
    p, _, refs = copy8
    supply(monkeypatch, (*migrations.load_scripts(), step()))
    before = snapshot(p)
    monkeypatch.setattr(identifiers, "connection", lambda path, *, mode: connection(
        path, mode=mode, timeout_seconds=0))
    with connection(p.registry.path, mode="rw") as db:
        db.execute("BEGIN EXCLUSIVE")
        with pytest.raises(RegistryBusyError), splits.session(p):
            pytest.fail("locked registry")
        with pytest.raises(PublicationReferenceError, match="registry_error") as error:
            verify_reference(p, refs[T.SCHEME], expected_type=T.SCHEME)
        assert isinstance(error.value.__cause__, RegistryBusyError)
        db.execute("ROLLBACK")
    assert snapshot(p) == before


def test_non_v4_passport(tmp_path, monkeypatch):
    p = create(tmp_path)
    with connection(p.registry.path, mode="rw") as db:
        db.execute("UPDATE project_info SET project_id='00000000-0000-1000-8000-000000000001'")
    supply(monkeypatch, (*migrations.load_scripts(), step()))
    before = snapshot(p)
    with pytest.raises(RegistryIntegrityError), splits.session(p):
        pytest.fail("invalid passport UUID")
    assert snapshot(p) == before
