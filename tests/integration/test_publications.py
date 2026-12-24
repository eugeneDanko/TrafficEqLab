"""Coordinator invariants on isolated local projects."""

import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium import Project
from transport_equilibrium.core.identifiers import ObjectType
from transport_equilibrium.publication_service import (
    PublicationBusy, PublicationHandler, PublicationRequest, RecoveryRequired,
)
from transport_equilibrium.registry import ObjectRegistration, RegistryIssueCode, migrations
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import (
    ObjectNotFoundError, ObjectReservationError, ObjectUnavailableError, RegistryCompatibilityError, RegistryOpenError,
    ReservationConflictError,
)
from transport_equilibrium.registry.repositories import identifiers, publications as repo
from transport_equilibrium.storage import CorruptPackage, FileSpec, PublicationConflict, Storage, publication

G = ObjectType.GRAPH


def make(root):
    cfg = Path("configs/project/default.json")
    (root / cfg).parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[2] / cfg, root / cfg)
    return Project.open(root)


@pytest.fixture
def root():
    with TemporaryDirectory() as temp:
        yield Path(temp).resolve()


@pytest.fixture
def project(root):
    p = make(root / "проект")
    p.registry.initialize(project_name="demo")
    return p


@pytest.fixture
def request_data(project):
    return PublicationRequest(project.project_id, "graph/1", G, "a"*64, run_id="RUN-000001", job_id="JOB-00000001")


def writer(stage):
    stage.write("metadata.json", {"n": 2})
    return {"metadata.json": FileSpec("metadata", ("n",))}


def counts(project):
    with connection(project.registry.path, mode="ro") as db:
        return tuple(db.execute("SELECT COUNT(*) FROM " + name).fetchone()[0]
                     for name in ("id_reservations", "publications", "objects", "files"))


def test_v3(root, monkeypatch):
    p = make(root / "old")
    scripts = migrations.load_scripts()[:4]
    monkeypatch.setattr(migrations, "load_scripts", lambda: scripts)
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "load_scripts", lambda: scripts[:3])
        old = p.registry.initialize(project_name="old")
        res = p.registry.ids.reserve(G, request_key="old")
        record = p.registry.objects.register(res.reservation_id, ObjectRegistration(
            res.object_id, 1, "b"*64, 1, 1, datetime(2026, 1, 1, tzinfo=UTC)))
    with pytest.raises(RegistryCompatibilityError):
        p.publications.status("old")
    assert p.registry.migrations.apply().current_version == 4
    assert p.registry.info() == replace(old, schema_version=4)
    assert p.registry.objects.get(record.object_id) == record and p.registry.check().ok
    with pytest.raises(ObjectNotFoundError):
        p.publications.get(record.object_id)
    assert counts(p) == (1, 0, 1, 0)


def test_lifecycle(project, request_data):
    service = project.publications
    result = service.publish(request_data, writer=writer)
    op = service.status(request_data.request_key)
    assert op.phase == "Registered" and op.request == request_data
    assert result.content_hash != result.manifest_sha256
    assert result.status == "available" and not result.reused
    assert service.publish(request_data, writer=pytest.fail) == replace(result, reused=True)
    assert service.get("G-0001") == service.recover(request_data.request_key)
    assert counts(project) == (1, 1, 1, 1)
    assert project.registry.check().ok
    for changes in (dict(content_hash="b"*64), dict(content_version=2), dict(schema_version=2),
                    dict(run_id=None), dict(job_id=None), dict(object_type=ObjectType.NETWORK)):
        with pytest.raises(PublicationConflict):
            service.publish(replace(request_data, **changes), writer=pytest.fail)
    assert counts(project) == (1, 1, 1, 1)


def test_foreign_request_and_payload(root, project, request_data):
    other = make(root / "other")
    other.registry.initialize(project_name="other")
    with pytest.raises(PublicationConflict):
        other.publications.publish(request_data, writer=writer)
    assert counts(other) == (0, 0, 0, 0)
    result = project.publications.publish(request_data, writer=writer)
    src = project.storage.resolve("data", result.address).parent
    dst = other.storage.resolve("data", result.address).parent
    shutil.copytree(src, dst)
    before = (dst / "files.manifest.json").read_bytes()
    with pytest.raises(PublicationConflict):
        other.publications.publish(replace(request_data, project_id=other.project_id), writer=writer)
    assert (dst / "files.manifest.json").read_bytes() == before
    assert counts(other) == (1, 1, 0, 0)


def test_unrelated_key(project, request_data):
    r = project.registry.ids.reserve(G, request_key=request_data.request_key)
    with pytest.raises(PublicationConflict):
        project.publications.publish(request_data, writer=writer)
    assert project.registry.ids.get_reservation(r.reservation_id) == r
    assert counts(project) == (1, 0, 0, 0)


def test_no_gap(project, request_data, monkeypatch):
    original = identifiers._allocate

    def stop(*args):
        original(*args)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(identifiers, "_allocate", stop)
        with pytest.raises(RegistryOpenError) as failure:
            project.publications.publish(request_data, writer=writer)
        assert isinstance(failure.value.__cause__, InterruptedError)
    assert counts(project) == (0, 0, 0, 0)
    assert project.registry.ids.counters()[G] == 0
    assert project.publications.publish(request_data, writer=writer).object_id.number == 1


def test_reserved_and_writing(project, request_data):
    service = project.publications
    with pytest.raises(RecoveryRequired):
        service.publish(request_data)
    op = service.status(request_data.request_key)
    assert op.phase == "Reserved" and op.error
    with pytest.raises(ReservationConflictError):
        project.registry.ids.cancel_reservation(op.reservation_id)
    with pytest.raises(ObjectReservationError):
        project.registry.objects.register(op.reservation_id, op.registration)

    def stop(stage):
        writer(stage)
        raise InterruptedError

    with pytest.raises(InterruptedError):
        service.recover(request_data.request_key, writer=stop)
    assert service.status(request_data.request_key).phase == "Writing"
    assert service.recover(request_data.request_key, writer=writer).object_id == op.object_id
    assert counts(project) == (1, 1, 1, 1)


def test_concurrent(project, request_data):
    other = Project.open(project.context.paths.project_root, overrides={"paths": {"cache": "other-cache"}})
    started, release = threading.Event(), threading.Event()

    def hold(stage):
        started.set()
        assert release.wait(15)
        return writer(stage)

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(project.publications.publish, request_data, writer=hold)
        try:
            assert started.wait(10)
            with connection(project.registry.path, mode="rw", timeout_seconds=0) as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("ROLLBACK")
            with pytest.raises(PublicationBusy):
                other.publications.publish(request_data, writer=writer)
            with pytest.raises(PublicationBusy):
                other.publications.recover(request_data.request_key, writer=writer)
        finally:
            release.set()
        assert future.result(timeout=10).status == "available"
    assert counts(project) == (1, 1, 1, 1)


@pytest.mark.parametrize("after", [False, True])
def test_prepared(project, request_data, after, monkeypatch):
    original = Storage.publish

    def stop(*args, **kwargs):
        if after:
            original(*args, **kwargs)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(Storage, "publish", stop)
        with pytest.raises(InterruptedError):
            project.publications.publish(request_data, writer=writer)
    op = project.publications.status(request_data.request_key)
    assert op.phase == "Prepared" and op.error and project.registry.check().ok
    assert counts(project) == (1, 1, 0, 0)
    with pytest.raises(ObjectUnavailableError):
        project.publications.get(op.object_id)
    assert project.publications.recover(request_data.request_key).object_id == op.object_id
    assert counts(project) == (1, 1, 1, 1)


def test_rollback_and_required_handler(project, request_data):
    extra = project.registry.ids.reserve(ObjectType.SAMPLE, request_key="sample")
    service = project.publications
    calls = []

    def validate(stage, manifest):
        calls.append(manifest.object_id)

    def register(db, record, manifest):
        identifiers._commit_reservation(db, extra.reservation_id)
        assert db.execute("SELECT COUNT(*) FROM files").fetchone() == (1,)
        calls.append(record.object_id)
        if len(calls) == 2:
            raise InterruptedError

    handler = PublicationHandler("graph-v1", validate, register)
    with pytest.raises(RegistryOpenError) as failure:
        service.publish(request_data, writer=writer, validator=handler)
    assert isinstance(failure.value.__cause__, InterruptedError)
    assert counts(project) == (2, 1, 0, 0)
    assert project.registry.ids.get_reservation(extra.reservation_id).status == "reserved"
    assert service.status(request_data.request_key).phase == "Published"
    assert project.registry.check().ok
    for wrong in (None, replace(handler, name="other"), replace(handler, register=None)):
        with pytest.raises(RecoveryRequired):
            service.recover(request_data.request_key, validator=wrong)
    result = service.recover(request_data.request_key, validator=handler)
    assert project.registry.ids.get_reservation(extra.reservation_id).status == "committed"
    assert project.registry.check().ok and counts(project) == (2, 1, 1, 1)
    assert service.recover(request_data.request_key).reused
    assert calls == ["G-0001", result.object_id, result.object_id]


@pytest.mark.parametrize("damage", ["missing", "changed", "marker"])
def test_damage(project, request_data, damage):
    service = project.publications
    result = service.publish(request_data, writer=writer)
    marker = project.storage.resolve("data", result.address)
    data = marker.parent / "metadata.json"
    if damage == "missing":
        data.unlink()
    elif damage == "changed":
        data.write_bytes(data.read_bytes().replace(b"2", b"3"))
        assert service.get(result.object_id).status == "available"
    else:
        marker.write_bytes(b"{}")
    with pytest.raises(CorruptPackage):
        service.get(result.object_id, verify="full")
    record = project.registry.objects.get_record(result.object_id)
    assert record.status == ("missing" if damage == "missing" else "invalid")
    assert record.status_reason and service.status(request_data.request_key).error
    assert not project.registry.objects.exists(result.object_id)
    with pytest.raises(ObjectUnavailableError):
        service.recover(request_data.request_key)
    assert project.registry.check().ok


def test_access_failure(project, request_data, monkeypatch):
    service = project.publications
    result = service.publish(request_data, writer=writer)

    def denied(*args, **kwargs):
        raise PermissionError

    monkeypatch.setattr(Storage, "read_manifest", denied)
    with pytest.raises(PermissionError):
        service.get(result.object_id)
    assert project.registry.objects.exists(result.object_id)


@pytest.mark.parametrize("sql", [
    "DELETE FROM files", "UPDATE files SET size=size+1",
    "UPDATE publications SET updated_at='2025-02-29T00:00:00Z'",
    "UPDATE publications SET address='wrong/files.manifest.json'",
    "UPDATE publications SET manifest_sha256=lower(hex(zeroblob(32)))",
    "UPDATE publications SET content_version=2",
])
def test_check(project, request_data, sql):
    project.publications.publish(request_data, writer=writer)
    with connection(project.registry.path, mode="rw") as db:
        db.execute(sql)
    assert RegistryIssueCode.PUBLICATION in {i.code for i in project.registry.check().issues}


def test_block_resume(project, request_data, monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("h5py")
    from transport_equilibrium.storage import ArraySpec

    request_data = replace(request_data, object_type=ObjectType.SAMPLE_BLOCK,
                           network_id="NET-0001", block_number=7)
    name = "block_0007.h5"

    def block(stage):
        stage.write(name, {"flow": np.ones((1, 2))})
        return {name: FileSpec("block", arrays={"flow": ArraySpec("float64", (1, 2))})}

    original = publication._move

    def stop(source, target):
        if target.name != name:
            raise InterruptedError
        original(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(publication, "_move", stop)
        with pytest.raises(InterruptedError):
            project.publications.publish(request_data, writer=block)
    path = project.storage.resolve("data", "networks/NET-0001/samples/" + name)
    before = path.stat()
    service = Project.open(project.context.paths.project_root).publications
    result = service.recover(request_data.request_key)
    assert str(result.object_id) == "BLK-000001"
    assert (path.stat().st_ino, path.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert counts(project) == (1, 1, 1, 1) and project.registry.check().ok
    with pytest.raises(PublicationConflict):
        service.publish(replace(request_data, request_key="other"), writer=block)
    assert counts(project) == (1, 1, 1, 1)


def test_domain_rejection(project, request_data):
    handler = PublicationHandler("reject", lambda stage, manifest: False)
    service = project.publications
    with pytest.raises(ValueError, match="Domain validation"):
        service.publish(request_data, writer=writer, validator=handler)
    assert service.status(request_data.request_key).phase == "Writing"
    assert not project.storage.resolve("data", "graphs/G-0001").exists()
    with pytest.raises(RecoveryRequired):
        service.recover(request_data.request_key, writer=writer)
    assert counts(project) == (1, 1, 0, 0)


def test_lost_commit_response(project, request_data, monkeypatch):
    original = repo.change

    def stop(path, op, phase, **kwargs):
        result = original(path, op, phase, **kwargs)
        if phase == "Registered":
            raise InterruptedError
        return result

    with monkeypatch.context() as patch:
        patch.setattr(repo, "change", stop)
        with pytest.raises(InterruptedError):
            project.publications.publish(request_data, writer=writer)
    reopened = Project.open(project.context.paths.project_root)
    assert reopened.publications.recover(request_data.request_key).reused
    assert counts(reopened) == (1, 1, 1, 1)
    assert reopened.registry.check().ok


def test_lazy_and_no_lock_creation(root):
    p = make(root / "lazy")
    service = p.publications
    assert service.paths == p.context.paths
    assert not p.context.paths.registry_root.exists()
    assert not p.context.paths.data_root.exists()
