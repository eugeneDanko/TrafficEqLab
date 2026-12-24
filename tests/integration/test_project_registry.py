"""Публичный доступ к реестру только через одноразовые проекты."""

import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium import Project
from transport_equilibrium.core.hashing import file_sha256
from transport_equilibrium.core.identifiers import ObjectType
from transport_equilibrium.registry import ObjectRegistration, migrations
from transport_equilibrium.registry.exceptions import (
    RegistryCompatibilityError, RegistryConflictError, RegistryNotInitializedError,
)

G = ObjectType.GRAPH


def make_project(root):
    relative = Path("configs/project/default.json")
    target = root / relative
    target.parent.mkdir(parents=True)
    target.write_bytes((Path(__file__).resolve().parents[2] / relative).read_bytes())
    return Project.open(root)


@pytest.fixture
def project():
    with TemporaryDirectory() as temp:
        yield make_project(Path(temp).resolve() / "Проект #1")


def test_lazy_access_from_nested_cwd(project):
    root = project.context.paths.project_root
    script = """
import sys
from pathlib import Path

def guard(event, args):
    if event == 'sqlite3.connect':
        raise AssertionError('unexpected database connection')
sys.addaudithook(guard)
from transport_equilibrium import Project
p = Project.open(sys.argv[1])
r = p.registry
assert r.path == p.context.paths.registry_path
assert r.objects.path == r.ids.path == r.migrations.path == r.path
assert not r.path.parent.exists()
"""
    before = set(root.rglob("*"))
    subprocess.run([sys.executable, "-I", "-B", "-c", script, str(root)], cwd=root / "configs", check=True)
    assert set(root.rglob("*")) == before


def test_absent_and_invalid_name(project):
    service = project.registry
    status = service.status()
    assert status.state == "absent" and not status.exists and not status.initialized
    for operation in (service.info, lambda: project.project_id, service.ids.counters,
                      service.objects.find, service.migrations.plan, service.migrations.apply):
        with pytest.raises(RegistryNotInitializedError):
            operation()
    with pytest.raises(RegistryConflictError):
        service.initialize(project_name=" ")
    assert not service.path.parent.exists()


def test_override_and_independent_projects(project):
    root = project.context.paths.project_root
    another = make_project(root.parent / "other")
    external = root.parent / "Отдельный путь"
    trial = Project.open(root, overrides={"paths": {"registry": str(external)}})
    assert trial.registry.path == external / "project.sqlite"
    ids = set()
    for current in (project, another, trial):
        registry = current.registry
        info = registry.initialize(project_name="demo")
        assert registry.status().initialized and registry.status().exists
        assert registry.info() == registry.initialize(project_name="demo") == info
        assert current.project_id == info.project_id
        ids.add(info.project_id)
        with pytest.raises(RegistryConflictError):
            registry.initialize(project_name="other")
        record = registry.ids.reserve(G, request_key="first")
        assert str(record.object_id) == "G-0001"
    assert len(ids) == 3
    original = project.project_id
    moved = root.rename(root.parent / "moved")
    assert Project.open(moved).project_id == original
    assert not project.registry.status().exists


def test_migration_is_explicit(project, monkeypatch):
    reg = project.registry
    scripts = migrations.load_scripts()
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "load_scripts", lambda: scripts[:2])
        old = reg.initialize(project_name="demo")
    before = file_sha256(reg.path)
    assert reg.status().state == "upgrade_required" and reg.status().initialized
    assert [s.version for s in reg.migrations.plan().pending] == [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    for operation in (reg.info, lambda: project.project_id, lambda: reg.initialize(project_name="demo"),
                      reg.objects.find, reg.ids.counters):
        with pytest.raises(RegistryCompatibilityError):
            operation()
    assert file_sha256(reg.path) == before
    assert reg.migrations.apply().current_version == 14
    assert reg.migrations.apply().applied == ()
    assert project.project_id == old.project_id


def test_lifecycle(project):
    reg = project.registry
    reg.initialize(project_name="demo")
    ids, objects = reg.ids, reg.objects
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    first = ids.reserve(G, request_key="first")
    item = ObjectRegistration(first.object_id, 1, "a"*64, 1, 1, stamp)
    row = objects.register(first.reservation_id, item)
    assert objects.get("G-0001") == row and objects.exists(row.object_id)
    assert ids.get_reservation(first.reservation_id).status == "committed"
    batch = ids.reserve_range(G, count=2, request_key="next")
    items = [ObjectRegistration(batch.object_id_at(i), 1, "b"*64, 1, 1, stamp) for i in range(2)]
    rows = objects.register_many(batch.reservation_id, items)
    page = objects.find(object_type=G, min_number=2, limit=1)
    assert page.items == rows[:1]
    assert objects.find(object_type=G, min_number=2, cursor=page.next_cursor).items == rows[1:]
    assert objects.find_by_hash(object_type=G, content_hash="b"*64, hash_protocol_version=1,
                                content_version=1).items == rows
    archived = objects.set_status("G-0001", expected_status="available", status="archived", reason="test")
    assert objects.get_record("G-0001") == archived and not objects.exists("G-0001")
    last = ids.reserve(G, request_key="last")
    assert ids.cancel_reservation(last.reservation_id) == ids.get_reservation_by_key("last")
    assert ids.counters()[G] == 4
