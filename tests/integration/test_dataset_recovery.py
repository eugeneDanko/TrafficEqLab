"""Only copies of a disposable registry. No parent database open before restart."""

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("networkx")

from transport_equilibrium import Project
from transport_equilibrium.core.hashing import file_sha256
from transport_equilibrium.core.identifiers import ObjectType
from transport_equilibrium.datasets import DatasetSpec, publication
from transport_equilibrium.datasets.snapshot import make_snapshot
from transport_equilibrium.generation import GraphSpec, BprSpec
from transport_equilibrium.generation.demand import DemandSpec
from transport_equilibrium.generation.series import GraphGroup, DemandGroup, GenerationRecipe
from transport_equilibrium.publication_service import PublicationHandler
from transport_equilibrium.registry import migrations
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import (
    ObjectNotFoundError, ObjectUnavailableError, RegistryCompatibilityError, RegistryIntegrityError,
    ReservationArgumentError,
)
from transport_equilibrium.registry.repositories import datasets as sql
from transport_equilibrium.storage import CorruptPackage, PublicationConflict, Storage

WORKER = Path(__file__).with_name("dataset_recovery_worker.py").resolve()
KEY = "trial"
DS = "DS-0001"
# A Windows venv launcher spawns a second process. Wait on the actual SQLite owner.
DIRECT = os.name == "nt" and sys.prefix != sys.base_prefix
CMD = [sys._base_executable if DIRECT else sys.executable, "-I", "-B", str(WORKER)]
ENV = dict(os.environ, __PYVENV_LAUNCHER__=sys.executable) if DIRECT else None


def create(root):
    cfg = root / "configs/project/default.json"
    cfg.parent.mkdir(parents=True)
    names = ("data", "artifacts", "registry", "logs", "cache")
    cfg.write_text(json.dumps(dict(schema_version=1, paths={k:k for k in names})), encoding="utf-8")
    project = Project.open(root)
    project.registry.initialize(project_name="recovery")
    return project


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    path = tmp_path_factory.mktemp("recovery")
    project = create(path)
    api = project.generation
    recipe = GenerationRecipe(
        (GraphGroup(GraphSpec("grid", rows=2, cols=3)),), (BprSpec(),),
        tuple(DemandGroup(DemandSpec("uniform", q, active_pairs=2), evening_q=q*2) for q in (200,300)),
        seed=42, block_size=2,
    )
    rid = api.start(recipe, request_key="first").run_id
    assert api.resume(rid, max_jobs=2).published == 2
    return path


@pytest.fixture
def root(template, tmp_path):
    return shutil.copytree(template, tmp_path / "copy")


def original(p, key=KEY):
    return p.datasets.preview(DatasetSpec(
        "original", description="z"*(4*1024**2) if key == "large" else "",
        run_ids=["RUN-000001"]*2, selection="stratified", stratify_by="family",
        quotas={"grid":2}, seed=2**64-1))


def fresh(root, key=KEY, publish=False, *, expected=None):
    cmd = [*CMD, key] + (["publish"] if publish else [])
    result = subprocess.run(cmd, cwd=root, env=ENV, capture_output=True, text=True, timeout=100)
    assert result.returncode == 0, result.stderr
    if expected is not None:
        observations = [json.loads(line[6:]) for line in result.stderr.splitlines() if line.startswith("STATE ")]
        assert observations and observations[0] == expected
    return json.loads(result.stdout)


@contextmanager
def paused(root, point, mode="publish", key=KEY):
    with ThreadPoolExecutor(1) as pool, subprocess.Popen(
        [*CMD,key,mode,point], cwd=root, env=ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True,
    ) as proc:
        try:
            signal = pool.submit(proc.stdout.readline).result(timeout=100)
            if not signal:
                pytest.fail(proc.communicate(timeout=10)[1])
            data = json.loads(signal)
            assert data["point"] == point and data["worker_pid"] == proc.pid and proc.poll() is None
            yield proc, data
        finally:
            if proc.poll() is None:
                proc.kill()
                assert proc.wait(timeout=15) != 0


def interrupt(root, point, mode="publish", key=KEY):
    with paused(root, point, mode, key) as (_, signal):
        return signal


def tree(folder):
    return {f.name:(file_sha256(f),f.stat().st_mtime_ns) for f in folder.iterdir() if f.is_file()}


def assert_done(root, key, initial, snapshot, result):
    project = Project.open(root)
    op = project.publications.status(key)
    assert op.phase == "Registered" and op.status == "available"
    assert result["dataset_id"] == initial["ds"] == str(op.object_id) == DS
    assert result["project_id"] == initial["uid"] == str(project.project_id)
    assert result["created_at"] == initial["created_at"] == op.created_at
    assert result["publication_hash"] == initial["digest"] == op.request.content_hash
    for name in ("specification_hash", "membership_hash", "dataset_hash", "publication_hash"):
        assert result[name] == getattr(snapshot, name)
    assert result["sample_count"] == 2
    assert op.request.request_key == key and op.reservation_id == initial["rid"]
    assert op.prepared.sha256 == result["manifest_sha256"] == initial.get("manifest", op.prepared.sha256)
    folder = root/"data"/"datasets"/DS
    assert set(tree(folder)) == {"specification.json","statistics.json","sample_ids.npy",
                                 "sample_hashes.npy","files.manifest.json"}
    assert publication._final(project,op) == snapshot
    with connection(project.registry.path,mode="ro") as db:
        pid, pk = sql.identity(db,op)
        assert pid == initial["pid"] and pid != initial["rid"]
        assert db.execute("SELECT status FROM id_reservations WHERE object_type='DS'").fetchall()==[("committed",)]
        assert db.execute("SELECT phase FROM publications WHERE object_type='DS'").fetchall()==[("Registered",)]
        assert db.execute("SELECT status FROM objects WHERE object_type='DS'").fetchall()==[("available",)]
        assert db.execute("SELECT object_pk FROM datasets").fetchall()==[(pk,)]
        assert db.execute("SELECT count(*) FROM files WHERE publication_id=?", (pid,)).fetchone()==(4,)
        assert not db.execute("SELECT * FROM dataset_publication_plans").fetchall()
        assert db.execute("SELECT sample_number FROM dataset_members ORDER BY sample_number").fetchall()==[
            (oid.number,) for oid in snapshot.preview.sample_ids]
        assert db.execute("PRAGMA integrity_check").fetchall()==[("ok",)]
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    before = tree(folder)
    assert fresh(root,key) == dict(result,reused=True)
    assert tree(folder)==before


@pytest.mark.parametrize("point", [
    "reserve","reserved","partial","unsealed","prepared","moved","published","batch","deleted","registered",
    "during_recover","hot",
])
def test_interrupt(root,point):
    key = "large" if point=="hot" else KEY
    project = Project.open(root)
    snapshot = make_snapshot(original(project,key),project_id=project.project_id)
    signal = interrupt(root, {"hot":"deleted","during_recover":"reserved"}.get(point,point), key=key)
    if point=="during_recover":
        signal.update(interrupt(root,"published","recover"))
    base = root/"data"/"datasets"
    staged = list(base.glob(".prepare-*"))
    before = {d:tree(d) for d in staged}
    final = tree(base/DS) if (base/DS).exists() else None
    if point=="hot":
        journal = Path(str(project.registry.path)+"-journal")
        with journal.open("rb") as stream:
            assert stream.read(8)==bytes.fromhex("d9d505f920a163d7")
        print("hot journal",journal.stat().st_size)
    # No diagnostic connection between termination and this new interpreter.
    expected = None
    if point not in ("reserve", "registered"):
        phase = {"reserved":"Reserved", "partial":"Writing", "unsealed":"Writing",
                 "prepared":"Prepared", "moved":"Prepared"}.get(point,"Published")
        expected = [phase, signal["plan_hash"]]
    result = fresh(root,key,expected=expected)
    if point=="reserve":
        assert result == {"error":"ObjectNotFoundError"}
        with connection(project.registry.path,mode="ro") as db:
            for name in ("publications","id_reservations","objects"):
                assert not db.execute(f"SELECT 1 FROM {name} WHERE object_type='DS'").fetchall()
            assert not db.execute("SELECT * FROM dataset_publication_plans").fetchall()
            assert db.execute("SELECT last_number FROM id_counters WHERE object_type='DS'").fetchone()==(0,)
        return
    assert result["reused"] is (point=="registered")
    if point in ("partial","unsealed"):
        assert len(staged)==1 and tree(staged[0])==before[staged[0]]
    if point=="prepared":
        assert len(staged)==1 and not staged[0].exists() and tree(base/DS)==before[staged[0]]
    if final is not None:
        assert tree(base/DS)==final
    print(point,result["dataset_id"],result["sample_count"],result["dataset_hash"],result["reused"])
    assert_done(root,key,signal,snapshot,result)


def change(project, statement, *params):
    with connection(project.registry.path,mode="rw") as db:
        assert db.execute(statement,params).rowcount > 0


def unchanged(project,phase,has_plan=True):
    with connection(project.registry.path,mode="ro") as db:
        assert db.execute("SELECT phase FROM publications WHERE object_type='DS'").fetchall()==[(phase,)]
        assert db.execute("SELECT last_number FROM id_counters WHERE object_type='DS'").fetchone()==(1,)
        assert db.execute("SELECT count(*) FROM datasets").fetchone()==(int(phase=="Registered"),)
        assert db.execute("SELECT count(*) FROM dataset_publication_plans").fetchone()==(int(has_plan),)
        assert db.execute("SELECT count(*) FROM dataset_members").fetchone()==(2 if phase=="Registered" else 0,)


def test_keys(root):
    p = Project.open(root)
    p.registry.ids.reserve(ObjectType.GRAPH,request_key="standalone")
    with connection(p.registry.path,mode="ro") as db:
        graph_key = db.execute("SELECT request_key FROM publications WHERE object_type='G'").fetchone()[0]
    before = file_sha256(p.registry.path)
    for k in ("",None,True," x "):
        with pytest.raises(ReservationArgumentError):
            p.datasets.recover(request_key=k)
    with pytest.raises(ObjectNotFoundError):
        p.datasets.recover(request_key="missing")
    for k in ("standalone",graph_key):
        with pytest.raises(PublicationConflict):
            p.datasets.recover(request_key=k)
    assert file_sha256(p.registry.path)==before


def test_v6(tmp_path,monkeypatch):
    scripts = migrations.load_scripts()
    with monkeypatch.context() as patch:
        patch.setattr(migrations,"load_scripts",lambda:scripts[:6])
        p = create(tmp_path)
    before = file_sha256(p.registry.path)
    with pytest.raises(RegistryCompatibilityError):
        p.datasets.recover(request_key=KEY)
    assert file_sha256(p.registry.path)==before


@pytest.mark.parametrize("damage", ["handler","version","missing","json","hashes","digest","key"])
def test_broken_plan(root,damage):
    p = Project.open(root)
    signal = interrupt(root,"reserved")
    assert signal["pid"]!=signal["rid"]
    if damage=="handler":
        change(p,"UPDATE publications SET handler='foreign' WHERE object_type='DS'")
    elif damage=="version":
        change(p,"UPDATE publications SET content_version=2 WHERE object_type='DS'")
    elif damage=="key":
        change(p,"UPDATE publications SET created_at='2001-01-01T00:00:00Z' WHERE object_type='DS'")
    elif damage=="missing":
        change(p,"DELETE FROM dataset_publication_plans")
    else:
        invalid = dict(json="statistics_json='{}'",hashes="sample_hashes=zeroblob(64)",
                       digest="plan_hash=lower(hex(zeroblob(32)))")
        change(p,"UPDATE dataset_publication_plans SET "+invalid[damage])
    with pytest.raises((ValueError,CorruptPackage,PublicationConflict,RegistryIntegrityError)):
        p.datasets.recover(request_key=KEY)
    assert not (root/"data"/"datasets"/DS).exists()
    unchanged(p,"Reserved",damage!="missing")


@pytest.mark.parametrize("damage", ["absent","staged","manifest","empty","occupied","extra","publish"])
def test_prepared_refusal(root,monkeypatch,damage):
    p = Project.open(root)
    interrupt(root,"prepared")
    op = p.publications.status(KEY)
    stage = p.storage.resolve("data",op.prepared.staging)
    target = stage.parent/DS
    if damage=="absent":
        stage.rename(stage.with_name("detached"))
    elif damage in ("staged","publish"):
        (stage/"statistics.json").write_bytes(b"{}")
    elif damage=="manifest":
        (stage/"files.manifest.json").write_bytes(b"{}")
    elif damage=="extra":
        (stage/"extra").write_bytes(b"foreign")
    else:
        target.mkdir()
        if damage=="occupied":
            (target/"foreign").write_bytes(b"untouched")
    before = {d:tree(d) for d in stage.parent.iterdir()}
    monkeypatch.setattr(Storage,"publish",lambda *a,**k:pytest.fail("unexpected move"))
    with pytest.raises((PublicationConflict,CorruptPackage,ValueError,FileNotFoundError)):
        if damage=="publish":
            p.datasets.publish(original(p),request_key=KEY)
        else:
            p.datasets.recover(request_key=KEY)
    assert {d:tree(d) for d in stage.parent.iterdir()}==before
    unchanged(p,"Prepared")


def test_target_wins(root):
    p = Project.open(root)
    interrupt(root,"moved")
    stage = p.storage.resolve("data",p.publications.status(KEY).prepared.staging)
    stage.mkdir()
    (stage/"foreign").write_text("leave intact")
    before = tree(stage)
    assert not fresh(root)["reused"]
    assert tree(stage)==before
    unchanged(p,"Registered",False)


@pytest.mark.parametrize("damage",["absent","file","block","network","sample"])
def test_published(root,damage):
    p = Project.open(root)
    interrupt(root,"published")
    folder = root/"data"/"datasets"/DS
    r = next(iter(p.generation.iter_samples(run_ids=["RUN-000001"])))
    if damage=="absent":
        folder.rename(folder.with_name("detached"))
    elif damage=="file":
        (folder/"statistics.json").write_bytes(b"{}")
    elif damage=="network":
        change(p,"UPDATE objects SET status='missing',status_reason='test' WHERE object_type='NET'")
    elif damage=="sample":
        change(p,"UPDATE samples SET row_hash=lower(hex(zeroblob(32))) WHERE sample_number=1")
    else:
        op = p.publications._lookup(oid=r.block_id)
        block = p.storage.resolve("data",op.manifest.address).parent/op.manifest.files[0].path
        block.rename(block.with_suffix(".missing"))
    with pytest.raises((FileNotFoundError,CorruptPackage,ValueError)):
        p.datasets.recover(request_key=KEY)
    unchanged(p,"Published")
    if damage=="network":
        change(p,"UPDATE objects SET status='available',status_reason=NULL WHERE object_type='NET'")
        assert not fresh(root)["reused"]


@pytest.mark.parametrize("damage",["member","file","plan","unavailable","handler"])
def test_registered(root,damage):
    p = Project.open(root)
    interrupt(root,"published")
    with connection(p.registry.path,mode="ro") as db:
        saved = db.execute("SELECT * FROM dataset_publication_plans").fetchone()
    p.datasets.recover(request_key=KEY)
    if damage=="member":
        p.generation.resume("RUN-000001")
        change(p,"UPDATE dataset_members SET sample_number=3 WHERE sample_number=1")
    elif damage=="file":
        (root/"data"/"datasets"/DS/"sample_ids.npy").write_bytes(b"x")
    elif damage=="plan":
        change(p,"INSERT INTO dataset_publication_plans VALUES (?,?,?,?,?,?,?,?)",*saved)
    elif damage=="handler":
        change(p,"UPDATE publications SET handler='other' WHERE object_type='DS'")
    else:
        change(p,"UPDATE objects SET status='missing',status_reason='test' WHERE object_type='DS'")
    with pytest.raises((PublicationConflict,CorruptPackage,ObjectUnavailableError)):
        p.datasets.recover(request_key=KEY)
    unchanged(p,"Registered",damage=="plan")


def test_append(root):
    p = Project.open(root)
    snapshot = make_snapshot(original(p),project_id=p.project_id)
    initial = interrupt(root,"reserved")
    assert p.generation.resume("RUN-000001").published==4
    assert original(p).source_count==4 and snapshot.preview.source_count==2
    assert_done(root,KEY,initial,snapshot,fresh(root,KEY))
    change(p,"UPDATE objects SET status='missing',status_reason='test' WHERE object_type='BLK'")
    assert fresh(root)["reused"]


@pytest.mark.parametrize("publish",[False,True])
def test_owner(root,publish):
    p = Project.open(root)
    initial = interrupt(root,"reserved")
    with paused(root,"published","recover") as (proc,_):
        assert fresh(root,publish=publish)=={"error":"PublicationBusy"}
        assert proc.poll() is None
        out,err = proc.communicate("continue\n",timeout=60)
        assert proc.returncode==0,err
        result = json.loads(out)
    assert not result["reused"]
    assert_done(root,KEY,initial,make_snapshot(original(p),project_id=p.project_id),result)


def test_phase_changed(root):
    interrupt(root,"reserved")
    with paused(root,"before_lock","recover") as (proc,_):
        result = fresh(root)
        assert not result["reused"]
        out,err = proc.communicate("continue\n",timeout=60)
        assert proc.returncode==0,err
        assert json.loads(out)==dict(result,reused=True)
    unchanged(Project.open(root),"Registered",False)


def test_callback_identity():
    def hook(*args):
        pass
    old = PublicationHandler("dataset-v1",hook,hook,hook,hook)
    assert old.identity == PublicationHandler("dataset-v1",hook,hook,hook,hook,hook).identity
    assert old.identity == "register:dataset-v1:reserve:check"
    with pytest.raises(TypeError):
        _ = PublicationHandler("test",hook,before_publish=1).identity
