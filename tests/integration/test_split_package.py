"""SPL v1 on real disposable v7 and v8 registries."""

from dataclasses import replace
import shutil
import sqlite3

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("networkx")

from test_dataset_publication import create
from test_dataset_batches import recipe
from test_dataset_access import tree
from transport_equilibrium import Project
from transport_equilibrium.core.identifiers import ObjectId, ObjectType as T
from transport_equilibrium.datasets import DatasetSpec
from transport_equilibrium.registry import migrations
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import MigrationError, RegistryCompatibilityError
from transport_equilibrium.registry.repositories.publications import Operation, PublicationRequest
from transport_equilibrium.splitting import SplitSpec
from transport_equilibrium.splitting.files import read_package, write_package
from transport_equilibrium.splitting.plan import encode_plan, decode_plan
from transport_equilibrium.splitting.snapshot import HANDLER, make_snapshot
from transport_equilibrium.storage import CorruptPackage
from transport_equilibrium.storage.manifest import NAME, parse


def build(root):
    p = create(root)
    rid = p.generation.start(recipe(3, 3), request_key="generate").run_id
    ids = p.generation.resume(rid).sample_ids
    assert len(ids) == 12
    ds = p.datasets.preview(DatasetSpec("samples", sample_ids=ids))
    p.datasets.publish(ds, request_key="ds")
    return p


def spec(seed=2**64-1):
    return SplitSpec("test", "DS-0001", "random_problem", seed, counts=dict(train=6,val=3,test=3),
                     stratify_by=("family",))


@pytest.fixture(scope="module")
def prepared_split(tmp_path_factory):
    root = tmp_path_factory.mktemp("source")
    p = build(root)
    v = p.splits.preview(spec())
    a = p.splits.audit(v)
    assert a.can_publish
    return root, v, a


@pytest.fixture
def case(prepared_split, tmp_path):
    root, v, a = prepared_split
    return Project.open(shutil.copytree(root, tmp_path/"copy")), v, a


def test_upgrade_v7(tmp_path, monkeypatch):
    scripts = migrations.load_scripts()
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "load_scripts", lambda: scripts[:7])
        p = build(tmp_path)
        ds = p.datasets.load("DS-0001")
    before = tree(p)
    assert p.registry.migrations.plan().current_version == 7
    assert p.datasets.load("DS-0001").publication_hash == ds.publication_hash
    v = p.splits.preview(spec())
    assert p.splits.audit(v).can_publish
    with pytest.raises(RegistryCompatibilityError):
        p.registry.ids.reserve(T.SPLIT, request_key="premature")
    assert before == tree(p)
    broken = replace(scripts[7], sql=scripts[7].sql+"INSERT INTO absent VALUES(1);\n")
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "load_scripts", lambda: (*scripts[:7], broken))
        with pytest.raises(MigrationError):
            p.registry.migrations.apply()
    with connection(p.registry.path, mode="ro") as db:
        assert db.execute("SELECT max(version) FROM schema_migrations").fetchone() == (7,)
        assert not db.execute("SELECT name FROM sqlite_schema WHERE name LIKE 'split%'").fetchall()
    assert p.registry.migrations.apply().current_version == 14
    assert p.splits.preview(spec()) == v and p.splits.audit(v).can_publish
    with connection(p.registry.path, mode="ro") as db:
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_plan_and_package(case):
    p, v, a = case
    snap = make_snapshot(v, a.to_dict())
    req = PublicationRequest(v.project_id, "split", T.SPLIT, snap.publication_hash)
    op = Operation(req, ObjectId(T.SPLIT,1), 123, "Writing", HANDLER, "2026-12-23T00:00:00Z",
                   None, None, None, None)
    with connection(p.registry.path, mode="ro") as db:
        row = encode_plan(snap, op, 1, db)
        assert decode_plan(row, op, 1, db) == snap
        for i, bad in ((0,2),(1,True),(2,True),(3,"{}"),(4,"{}"),(5,b"bad"),(6,"0"*64)):
            with pytest.raises(CorruptPackage):
                decode_plan(row[:i]+(bad,)+row[i+1:], op, 1, db)
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1000)
        with pytest.raises(CorruptPackage):
            encode_plan(snap, op, 1, db)
    stage = replace(p.storage.prepare("data","splits/SPL-0001",op.object_id),project_id=str(v.project_id))
    prepared = stage.build_manifest(write_package(stage,snap,op))
    manifest = parse(stage.file(NAME).read_bytes(),prepared.sha256)
    op = replace(op,prepared=prepared,manifest=manifest)
    assert read_package(stage,manifest,op) == snap
    for part,name in zip(("train","val","test"),("train.npy","validation.npy","test.npy")):
        arr = np.load(stage.file(name),allow_pickle=False)
        assert arr.dtype.str == "<i8" and arr.tolist() == [i.number for i in v.partitions[part]]
    target = stage.file("train.npy")
    target.write_bytes(target.read_bytes()[:20])
    with pytest.raises(CorruptPackage):
        read_package(stage,manifest,op)
