"""Only disposable registries. No DS publication coordinator."""

import json
import sqlite3
from dataclasses import astuple, replace

import pytest

from transport_equilibrium import Project
from transport_equilibrium.core.hashing import file_sha256
from transport_equilibrium.core.identifiers import ObjectId, ObjectType as T
from transport_equilibrium.datasets import DatasetSpec
from transport_equilibrium.datasets.files import read_package, write_package
from transport_equilibrium.datasets.plan import DatasetPlan, decode_plan, encode_plan
from transport_equilibrium.datasets.snapshot import HANDLER, make_snapshot
from transport_equilibrium.registry import migrations
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import MigrationError, RegistryCompatibilityError, RegistryIntegrityError
from transport_equilibrium.registry.repositories import runs
from transport_equilibrium.registry.repositories.publications import Operation, PublicationRequest
from transport_equilibrium.storage.manifest import NAME, parse

STAMP = "2026-12-22T00:00:00Z"


@pytest.fixture
def project(tmp_path):
    cfg = tmp_path / "configs/project/default.json"
    cfg.parent.mkdir(parents=True)
    names = ("data", "artifacts", "registry", "logs", "cache")
    cfg.write_text(json.dumps(dict(schema_version=1, paths={k:k for k in names})), encoding="utf-8")
    return Project.open(tmp_path)


def v6(project, monkeypatch):
    scripts = migrations.load_scripts()
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "load_scripts", lambda: scripts[:6])
        return project.registry.initialize(project_name="v6").project_id


def api(project):
    for lib in ("numpy", "h5py", "networkx"):
        pytest.importorskip(lib)
    return project.generation


def generate(project, key):
    gen = api(project)
    from transport_equilibrium.generation import GraphSpec, BprSpec
    from transport_equilibrium.generation.demand import DemandSpec
    from transport_equilibrium.generation.series import GraphGroup, DemandGroup, GenerationRecipe

    recipe = GenerationRecipe(
        (GraphGroup(GraphSpec("grid", rows=2, cols=3)),), (BprSpec(),),
        (DemandGroup(DemandSpec("uniform", 200, active_pairs=2), evening_q=400),),
        seed=42, block_size=3,
    )
    rid = gen.start(recipe, request_key=key).run_id
    return rid, gen.resume(rid).sample_ids


def operation(snapshot, number=1):
    req = PublicationRequest(snapshot.preview.project_id, f"ds/{number}", T.DATASET, snapshot.publication_hash)
    return Operation(req, ObjectId(T.DATASET, number), 100+number, "Writing", HANDLER, STAMP, None, None, None, None)


def test_upgrade_populated(project, monkeypatch):
    scripts = migrations.load_scripts()
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "load_scripts", lambda: scripts[:6])
        uid = project.registry.initialize(project_name="v6").project_id
        a, ids = generate(project, "a")
        b, extra = generate(project, "b")
    path = project.registry.path
    initial = file_sha256(path)
    assert project.registry.migrations.plan().current_version == 6
    with pytest.raises(RegistryCompatibilityError):
        with runs.session(project, write=True):
            pytest.fail("unmigrated write")
    with pytest.raises(RegistryCompatibilityError):
        with runs.session(project):
            pytest.fail("general session on v6")
    gen = api(project)
    rows = list(gen.iter_samples(run_ids=[a,b]))
    assert len(rows) == 4
    spec = DatasetSpec("Снимок", run_ids=[a,b,a], deduplication="sample_id")
    p = project.datasets.preview(spec)
    assert p.statistics.complete_pairs == 2 and p.statistics.unique_samples == 2
    assert file_sha256(path) == initial
    with connection(path, mode="ro") as db:
        tables = [t for t, in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")]
        old = {t: db.execute(f"SELECT * FROM {t}").fetchall() for t in tables}
    assert project.registry.migrations.apply().current_version == 14
    assert project.registry.migrations.plan().pending == ()
    with connection(path, mode="ro") as db:
        for t in tables:
            assert db.execute(f"SELECT * FROM {t}").fetchall()[:len(old[t])] == old[t]
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    assert project.project_id == uid
    assert list(gen.iter_samples(run_ids=[a,b])) == rows
    assert p == project.datasets.preview(spec, batch_size=1)
    for s in (spec, DatasetSpec("part", sample_ids=ids+extra, selection="random", size=1, seed=0),
              DatasetSpec("quota", run_ids=[b,a], selection="stratified", stratify_by="family",
                          quotas={"grid":2}, seed=2**64-1)):
        snap = make_snapshot(project.datasets.preview(s, batch_size=2), project_id=uid)
        assert snap == make_snapshot(project.datasets.preview(s, batch_size=1), project_id=uid)
        op = operation(snap)
        plan = encode_plan(snap, op, publication_id=55)
        saved = decode_plan(plan, op, publication_id=55)
        assert saved == snap
        stage = replace(project.storage.prepare("data", "datasets/DS-0001", op.object_id), project_id=str(uid))
        prepared = stage.build_manifest(write_package(stage, saved, op))
        manifest = parse(stage.file(NAME).read_bytes(), prepared.sha256)
        assert read_package(stage, manifest, replace(op, prepared=prepared, manifest=manifest)) == snap
        with pytest.raises(ValueError):
            decode_plan(plan, replace(op, prepared=replace(prepared, address="other")), publication_id=55)


@pytest.mark.parametrize("damage", ["CREATE TABLE fake(a)", "UPDATE schema_migrations SET checksum="
                                   "lower(hex(zeroblob(32))) WHERE version=6"])
def test_invalid_v6(project, monkeypatch, damage):
    v6(project, monkeypatch)
    with connection(project.registry.path, mode="rw") as db:
        db.execute(damage)
    rid = "RUN-000001"
    with pytest.raises(RegistryIntegrityError):
        list(api(project).iter_samples(run_ids=[rid]))
    with pytest.raises(RegistryIntegrityError):
        project.datasets.preview(DatasetSpec("bad", run_ids=[rid]))


def test_bad_upgrade(project, monkeypatch):
    v6(project, monkeypatch)
    scripts = migrations.load_scripts()
    broken = replace(scripts[6], sql=scripts[6].sql+"INSERT INTO absent VALUES(1);\n")
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "load_scripts", lambda: (*scripts[:6], broken))
        with pytest.raises(MigrationError):
            project.registry.migrations.apply()
    with connection(project.registry.path, mode="ro") as db:
        assert db.execute("SELECT max(version) FROM schema_migrations").fetchone() == (6,)
        assert not db.execute("SELECT name FROM sqlite_schema WHERE name LIKE 'dataset%'").fetchall()
    assert project.registry.migrations.apply().current_version == 14


def test_fresh_sql(project):
    uid = project.registry.initialize(project_name="v7").project_id
    rid, ids = generate(project, "original")
    snap = make_snapshot(project.datasets.preview(DatasetSpec("ds", run_ids=[rid])), project_id=uid)
    with connection(project.registry.path, mode="rw") as db:
        assert db.execute("PRAGMA foreign_keys").fetchone() == (1,)
        foreign_obj = db.execute("SELECT min(object_pk) FROM objects").fetchone()[0]
        foreign_pub = db.execute("SELECT min(publication_id) FROM publications").fetchone()[0]
        for number in (1,2):
            op = operation(snap, number)
            pk, pid = 200+number, 300+number
            db.execute("INSERT INTO id_reservations VALUES (?,'DS',?,?,?,'reserved',?,?)",
                       (op.reservation_id,number,number,op.request.request_key,STAMP,STAMP))
            db.execute("""INSERT INTO publications(
                publication_id, request_key, project_id, reservation_id, object_type, object_number,
                root, address, schema_version, content_hash, hash_protocol_version, content_version,
                handler, phase, created_at, updated_at) VALUES (?,?,?,?,'DS',?,?,?,1,?,1,?,?,'Reserved',?,?)""",
                       (pid,op.request.request_key,str(uid),op.reservation_id,number,
                        *op.request.destination(op.object_id),snap.publication_hash,1,HANDLER,STAMP,STAMP))
            plan = encode_plan(snap, op, publication_id=pid, db=db)
            insert = "INSERT INTO dataset_publication_plans VALUES (?,?,?,?,?,?,?,?)"
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(insert, astuple(replace(plan, publication_id=foreign_pub)))
            db.execute(insert, astuple(plan))
            row = db.execute("SELECT * FROM dataset_publication_plans WHERE publication_id=?", (pid,)).fetchone()
            assert decode_plan(DatasetPlan(*row), op, publication_id=pid, db=db) == snap
            db.execute("INSERT INTO objects VALUES (?,'DS',?,?,1,?,1,1,?,?,'available',?,NULL)",
                       (pk,number,op.reservation_id,snap.publication_hash,STAMP,STAMP,STAMP))
            insert = "INSERT INTO datasets VALUES (?,?,?,?,?,?,?,?,1,1,1,2,2,2)"
            values = ("ds","",snap.specification_hash,snap.membership_hash,snap.dataset_hash,1,2)
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(insert, (foreign_obj,*values))
            db.execute(insert, (pk,*values))
            for oid in ids:
                db.execute("INSERT INTO dataset_members VALUES (?,?)", (pk, oid.number))
        assert db.execute("SELECT count(*) FROM dataset_members").fetchone() == (4,)
        for sql in [
            "INSERT INTO dataset_members VALUES (201,999)",
            "INSERT INTO dataset_members SELECT * FROM dataset_members LIMIT 1",
            "DELETE FROM samples", "DELETE FROM datasets", "DELETE FROM objects WHERE object_pk=201",
            "DELETE FROM publications WHERE publication_id=301",
            "UPDATE objects SET object_type='EXP' WHERE object_pk=201",
            "UPDATE publications SET object_type='EXP' WHERE publication_id=301",
            f"UPDATE datasets SET object_pk={foreign_obj} WHERE object_pk=201",
            f"UPDATE dataset_publication_plans SET publication_id={foreign_pub} WHERE publication_id=301",
            "UPDATE datasets SET name='  '", "UPDATE datasets SET dataset_hash=dataset_hash||char(0)",
            "UPDATE datasets SET membership_hash=upper(membership_hash)",
            "UPDATE datasets SET unique_samples=3", "UPDATE datasets SET unique_graphs=0",
            "UPDATE datasets SET sample_count=0", "UPDATE datasets SET selection_version=0",
            "UPDATE dataset_publication_plans SET specification_json='[]'",
            "UPDATE dataset_publication_plans SET statistics_json='{'",
            "UPDATE dataset_publication_plans SET sample_ids=zeroblob(15)",
            "UPDATE dataset_publication_plans SET sample_hashes=zeroblob(65)",
            "UPDATE dataset_publication_plans SET plan_version=0",
            "UPDATE dataset_publication_plans SET plan_hash='wrong'",
        ]:
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(sql)
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
