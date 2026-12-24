from dataclasses import FrozenInstanceError
from datetime import UTC
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium.core.hashing import file_sha256
from transport_equilibrium.registry import (
    apply_migrations, initialize, inspect_registry, migrations, plan_migrations, read_project_info,
)
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import (
    RegistryCompatibilityError, RegistryConflictError, RegistryIntegrityError, RegistryNotInitializedError,
)


@pytest.fixture
def path():
    with TemporaryDirectory() as temp:
        yield Path(temp) / "проект # %" / "sample.sqlite"


def test_create_repeat_move(path, monkeypatch):
    assert inspect_registry(path).state == "absent"
    for operation in (read_project_info, plan_migrations, apply_migrations):
        with pytest.raises(RegistryNotInitializedError):
            operation(path)
    assert not path.parent.exists()
    info = initialize(str(path), project_name="  Имя ")
    assert info.project_id.version == 4 and info.project_name == "Имя"
    assert info.created_with_version == version("transport-equilibrium")
    assert info.created_at.tzinfo is UTC and not info.created_at.microsecond
    with pytest.raises(FrozenInstanceError):
        info.project_name = "x"
    before = file_sha256(path)
    assert inspect_registry(path).state == "current"
    assert initialize(path, project_name="Имя") == info
    with pytest.raises(RegistryConflictError):
        initialize(path, project_name="имя")
    assert plan_migrations(path).pending == ()
    assert apply_migrations(path).applied == ()
    with connection(path, mode="ro") as db:
        assert db.execute("SELECT COUNT(*) FROM project_info").fetchone() == (1,)
        assert db.execute("SELECT version, name, checksum FROM schema_migrations ORDER BY version").fetchall() == [
            (1, "initial_registry", migrations.load_scripts()[0].step.checksum),
            (2, "id_reservations", migrations.load_scripts()[1].step.checksum),
            (3, "objects", migrations.load_scripts()[2].step.checksum),
            (4, "publications", migrations.load_scripts()[3].step.checksum),
            (5, "graphs_networks", migrations.load_scripts()[4].step.checksum),
            (6, "generation_runs", migrations.load_scripts()[5].step.checksum),
            (7, "datasets", migrations.load_scripts()[6].step.checksum),
            (8, "splits", migrations.load_scripts()[7].step.checksum),
            (9, "schemes", migrations.load_scripts()[8].step.checksum),
            (10, "models", migrations.load_scripts()[9].step.checksum),
            (11, "evaluations", migrations.load_scripts()[10].step.checksum),
            (12, "experiments", migrations.load_scripts()[11].step.checksum),
            (13, "executions", migrations.load_scripts()[12].step.checksum),
            (14, "decisions", migrations.load_scripts()[13].step.checksum),
        ]
        assert db.execute("SELECT name FROM sqlite_schema WHERE type='table' ORDER BY name").fetchall() == [
            ("block_plans",), ("bpr_profiles",), ("dataset_members",), ("dataset_publication_plans",),
            ("datasets",), ("demand_pairs",), ("demands",), ("evaluations",),
            ("execution_attempts",), ("execution_nodes",), ("execution_outputs",),
            ("experiment_bindings",), ("experiment_executions",), ("experiment_runs",), ("experiments",), ("files",),
            ("generation_runs",), ("graphs",), ("id_counters",), ("id_reservations",),
            ("models",), ("networks",), ("objects",), ("project_info",),
            ("publications",), ("sample_blocks",), ("samples",), ("schema_migrations",),
            ("schemes",), ("selection_decisions",), ("solver_attempts",), ("solver_jobs",),
            ("split_members",), ("split_publication_plans",), ("splits",),
            ("test_accesses",), ("test_approvals",), ("test_disclosures",), ("test_guard_keys",),
            ("test_results",), ("trainings",),
        ]
    moved = path.rename(path.with_name("moved.sqlite"))
    with monkeypatch.context() as patch:
        patch.chdir(path.parent)
        assert read_project_info(moved) == info
    assert file_sha256(moved) == before
    assert initialize(path, project_name="Имя").project_id != info.project_id


def assert_rejected(path, state, error):
    before = file_sha256(path)
    assert inspect_registry(path).state == state
    for operation in (read_project_info, plan_migrations, apply_migrations,
                      lambda p: initialize(p, project_name="test")):
        with pytest.raises(error) as caught:
            operation(path)
        assert caught.value.path == path
        assert file_sha256(path) == before


@pytest.mark.parametrize("kind,state", [
    ("zero", "empty"), ("sqlite", "empty"), ("other", "foreign"),
    ("partial", "invalid"), ("broken", "invalid"),
])
def test_conflicting_files(path, kind, state):
    path.parent.mkdir()
    if kind == "broken":
        path.write_bytes(b"broken" * 100)
    elif kind == "zero":
        path.touch()
    else:
        with connection(path, mode="rwc") as db:
            if kind == "sqlite":
                db.execute("CREATE TABLE sample(id)")
                db.execute("DROP TABLE sample")
            elif kind == "other":
                db.execute("CREATE TABLE sample(id)")
            else:
                db.execute("CREATE TABLE project_info(id)")
    assert_rejected(path, state, RegistryIntegrityError if state == "invalid" else RegistryConflictError)


@pytest.mark.parametrize("sql", [
    "DELETE FROM project_info",
    "UPDATE project_info SET project_id='00000000-0000-0000-0000-000000000000'",
    "UPDATE project_info SET created_at='2026-02-29T00:00:00Z'",
    "UPDATE project_info SET project_name=' extra '",
    "UPDATE schema_migrations SET applied_at='2026-12-15T24:00:00Z'",
    "UPDATE schema_migrations SET checksum=lower(hex(zeroblob(32)))",
    "UPDATE schema_migrations SET version=99 WHERE version=8",
    "UPDATE schema_migrations SET name='other' WHERE version=1",
    "DELETE FROM schema_migrations",
    "CREATE TABLE extra(id)",
    "CREATE INDEX extra ON project_info(project_name)",
    "CREATE VIEW extra AS SELECT * FROM project_info",
    "CREATE TRIGGER extra AFTER DELETE ON project_info BEGIN SELECT 1; END",
])
def test_tampering(path, sql):
    initialize(path, project_name="test")
    with connection(path, mode="rw") as db:
        db.execute(sql)
    assert_rejected(path, "invalid", RegistryIntegrityError)


@pytest.mark.parametrize("old,new", [
    (" CHECK (singleton = 1)", ""), (" UNIQUE", ""), (" STRICT", ""),
    ("singleton INTEGER", "singleton INT"), ("project_name TEXT NOT NULL", "project_name TEXT"),
])
def test_changed_structure(path, old, new):
    initialize(path, project_name="test")
    with connection(path, mode="rw") as db:
        db.execute("ALTER TABLE project_info RENAME TO original")
        ddl = migrations.load_scripts()[0].sql.partition(";")[0]
        db.execute(ddl.replace(old, new))
        db.execute("INSERT INTO project_info SELECT * FROM original")
        db.execute("DROP TABLE original")
    assert_rejected(path, "invalid", RegistryIntegrityError)


def test_newer_and_historical_version(path):
    initialize(path, project_name="test")
    with connection(path, mode="rw") as db:
        db.execute("UPDATE project_info SET created_with_version='0.0.1'")
    assert initialize(path, project_name="test").created_with_version == "0.0.1"
    with connection(path, mode="rw") as db:
        db.execute("INSERT INTO schema_migrations SELECT 15, 'extra', checksum, applied_at FROM schema_migrations WHERE version=3")
    assert inspect_registry(path).current_version == 15
    assert_rejected(path, "newer", RegistryCompatibilityError)
