"""Dataset publication acceptance matrix. All project data is disposable."""

import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import PurePosixPath
from threading import Barrier
from uuid import uuid4

import pytest

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("networkx")

from transport_equilibrium import Project
from transport_equilibrium.core.hashing import file_sha256
from transport_equilibrium.core.identifiers import ObjectType as T
from transport_equilibrium.datasets import DatasetPublicationResult, DatasetSpec, SampleFilter
from transport_equilibrium.datasets import plan, publication
from transport_equilibrium.generation import BprSpec, GraphSpec
from transport_equilibrium.generation.demand import DemandSpec
from transport_equilibrium.generation.notebook import build_recipe
from transport_equilibrium.generation.series import DemandGroup, GenerationRecipe, GraphGroup, blocks
from transport_equilibrium.publication_service import PublicationBusy, PublicationService
from transport_equilibrium.registry import migrations
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import RegistryCompatibilityError
from transport_equilibrium.registry.repositories import datasets as sql
from transport_equilibrium.storage import CorruptPackage, PublicationConflict, Storage
from transport_equilibrium.storage.manifest import NAME


def create(root):
    cfg = root / "configs/project/default.json"
    cfg.parent.mkdir(parents=True)
    names = ("data", "artifacts", "registry", "logs", "cache")
    cfg.write_text(json.dumps(dict(schema_version=1, paths={k:k for k in names})), encoding="utf-8")
    project = Project.open(root)
    project.registry.initialize(project_name="dataset")
    return project


def generate(project, key):
    recipe = GenerationRecipe(
        (GraphGroup(GraphSpec("grid", rows=2, cols=3)),), (BprSpec(),),
        (DemandGroup(DemandSpec("uniform", 200, active_pairs=2), evening_q=400),),
        seed=42, block_size=2,
    )
    api = project.generation
    rid = api.start(recipe, request_key=key).run_id
    return rid, api.resume(rid).sample_ids


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    root = tmp_path_factory.mktemp("template")
    project = create(root)
    generate(project, "a")
    generate(project, "b")
    return root


@pytest.fixture
def project(template, tmp_path):
    return Project.open(shutil.copytree(template, tmp_path / "copy"))


def preview(project, **kwargs):
    return project.datasets.preview(DatasetSpec("set", run_ids=["RUN-000001"], **kwargs))


def read(project, query, *params):
    with connection(project.registry.path, mode="ro") as db:
        return db.execute(query, params).fetchall()


def change(project, query, *params):
    with connection(project.registry.path, mode="rw") as db:
        assert db.execute(query, params).rowcount > 0


def state(project, phase=None, count=0):
    with connection(project.registry.path, mode="ro") as db:
        n = int(phase is not None)
        done = int(phase == "Registered")
        for table, expected, condition in (
            ("datasets",done,""), ("dataset_members",count,""),
            ("dataset_publication_plans",n-done,""),
            ("objects",done," WHERE object_type='DS'"),
            ("publications",n," WHERE object_type='DS'"),
            ("id_reservations",n," WHERE object_type='DS'"),
            ("files",4*done," WHERE publication_id IN (SELECT publication_id FROM publications WHERE object_type='DS')"),
        ):
            assert db.execute("SELECT count(*) FROM "+table+condition).fetchone() == (expected,), table
        assert db.execute("SELECT last_number FROM id_counters WHERE object_type='DS'").fetchone() == (n,)
        if phase:
            assert db.execute("SELECT phase FROM publications WHERE object_type='DS'").fetchone() == (phase,)
            status = "committed" if done else "reserved"
            assert db.execute("SELECT status FROM id_reservations WHERE object_type='DS'").fetchone() == (status,)
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    target = project.storage.resolve("data", "datasets/DS-0001")
    if phase in ("Published", "Registered", "Prepared"):
        assert {f.name for f in target.iterdir()} == {NAME, "statistics.json", "specification.json",
                                                      "sample_ids.npy", "sample_hashes.npy"}
    else:
        assert not target.exists()


def test_control24(tmp_path, monkeypatch):
    project = create(tmp_path)
    api, ds = project.generation, project.datasets
    rid = api.start(build_recipe("control24", seed=42, block_size=3), request_key="ref").run_id
    assert api.resume(rid).published == 23
    all_spec = DatasetSpec("all", run_ids=[rid])
    quota = DatasetSpec("quota", run_ids=[rid], selection="stratified", stratify_by="family",
                        quotas=dict(grid=8, radial=8, clustered=8), seed=42)
    old = ds.preview(all_spec)
    partial = ds.preview(quota)
    for p in (partial, replace(partial, can_publish=True, reasons=())):
        with pytest.raises(ValueError):
            ds.publish(p, request_key="no")
        state(project)
    api.retry_failed(rid, max_iterations=3000)
    assert api.resume(rid).published == 24
    full = ds.preview(all_spec)
    seen = Counter()
    verify, check = PublicationService._verify, blocks.checked_sample

    def counted(self, op, mode):
        if mode == "full":
            seen[op.object_id.object_type.prefix] += 1
        return verify(self, op, mode)

    def counted_row(*args):
        seen["SMP"] += 1
        return check(*args)

    with monkeypatch.context() as patch:
        patch.setattr(PublicationService, "_verify", counted)
        patch.setattr(blocks, "checked_sample", counted_row)
        result = ds.publish(full, request_key="all")
    rows = list(api.iter_samples(run_ids=[rid]))
    expected = dict(G=3, NET=6, BLK=len({r.block_id for r in rows}), SMP=24)
    assert all(seen[key] == 2*value for key,value in expected.items())
    print("per pass", expected, result.to_dict())
    assert result.sample_count == 24 and not result.reused
    state(project, "Registered", 24)
    assert read(project, "SELECT sample_number FROM dataset_members ORDER BY sample_number") == [
        (oid.number,) for oid in full.sample_ids]
    assert read(project, "SELECT name,dataset_hash FROM datasets") == [("all",result.dataset_hash)]
    assert ds.publish(ds.preview(quota), request_key="quota").sample_count == 24
    earlier = ds.publish(old, request_key="earlier")
    assert earlier.sample_count == 23
    folder = project.storage.resolve("data", f"datasets/{earlier.dataset_id}")
    assert json.loads((folder/"statistics.json").read_bytes())["report"]["source_count"] == 23
    assert np.load(folder/"sample_ids.npy",allow_pickle=False).tolist() == [i.number for i in old.sample_ids]


def test_requests(project):
    ds = project.datasets
    p = preview(project)
    result = ds.publish(p, request_key="one")
    assert isinstance(result, DatasetPublicationResult)
    obj = result.to_dict()
    json.dumps(obj, allow_nan=False)
    obj.clear()
    assert result.to_dict()["dataset_id"] == "DS-0001"
    folder = project.storage.resolve("data", "datasets/DS-0001")
    def files():
        return {file.name:(file_sha256(file),file.stat().st_mtime_ns) for file in folder.iterdir()}
    before = files()
    again = Project.open(project.context.paths.project_root).datasets.publish(p, request_key="one")
    assert again == replace(result, reused=True)
    for other in (replace(p, spec=replace(p.spec,name="new")),
                  ds.preview(DatasetSpec("set",run_ids=["RUN-000001"]*2)), preview(project,filters=SampleFilter(side=1))):
        with pytest.raises(PublicationConflict):
            ds.publish(other, request_key="one")
    assert files() == before
    state(project, "Registered", 2)
    second = ds.publish(p, request_key="two")
    assert second.dataset_id != result.dataset_id and second.publication_hash == result.publication_hash
    both = ds.preview(DatasetSpec("both",run_ids=["RUN-000001","RUN-000002"],deduplication="sample_id"))
    assert ds.publish(both, request_key="both").sample_count == 4
    explicit = ds.preview(DatasetSpec("random",sample_ids=both.sample_ids*2,selection="random",seed=2**64-1,
                                      size=3,deduplication="sample_id"))
    random = ds.publish(explicit,request_key="random")
    directory = folder.parent / str(random.dataset_id)
    assert json.loads((directory/"statistics.json").read_bytes())["report"]["repeated_input_count"] == 4
    assert np.load(directory/"sample_ids.npy",allow_pickle=False).tolist() == [x.number for x in explicit.sample_ids]
    assert [r.tobytes().hex() for r in np.load(directory/"sample_hashes.npy",allow_pickle=False)] == list(explicit.sample_hashes)
    assert read(project,"SELECT count(*) FROM dataset_members WHERE sample_number=1")[0][0] >= 3


def test_bad_previews(project):
    p = preview(project)
    other = project.datasets.preview(DatasetSpec("both", run_ids=["RUN-000001","RUN-000002"],
                                                deduplication="sample_id"))
    for bad in (preview(project,filters=SampleFilter(nodes_min=500)),
                replace(p,project_id=uuid4()), replace(p,spec=replace(p.spec,run_ids=["RUN-000002"])),
                replace(p,sample_hashes=p.sample_hashes[::-1]),
                replace(p,statistics=replace(p.statistics,q_range=(199.,401.))),
                replace(p,spec=replace(p.spec,filters=SampleFilter(graph_ids=["G-9999"]))),
                replace(other,spec=replace(other.spec,deduplication="problem_hash"))):
        with pytest.raises((ValueError,CorruptPackage)):
            project.datasets.publish(bad,request_key="bad")
        state(project)


def test_wrong_quota_and_occupied_key(project):
    p = preview(project,selection="stratified",stratify_by="family",quotas={"grid":2},seed=42)
    forged = replace(p, spec=replace(p.spec, quotas={"radial":2}),
                     statistics=replace(p.statistics, families={"radial":2}),
                     quotas={"radial":p.quotas["grid"]})
    with pytest.raises(CorruptPackage,match="statistics"):
        project.datasets.publish(forged,request_key="bad")
    project.registry.ids.reserve(T.GRAPH,request_key="occupied")
    with pytest.raises(PublicationConflict):
        project.datasets.publish(p,request_key="occupied")
    state(project)


def test_late_row_index(project,monkeypatch):
    p = preview(project)
    original = publication._Publisher.before_register

    def swap(self,op):
        original(self,op)
        # Simulate external damage on this disposable registry after the physical pass.
        with connection(project.registry.path,mode="rw") as db:
            db.execute("PRAGMA foreign_keys=OFF")
            db.execute("UPDATE samples SET row_index=99 WHERE sample_number=1")
            db.execute("UPDATE samples SET row_index=0 WHERE sample_number=2")
            db.execute("UPDATE samples SET row_index=1 WHERE sample_number=1")

    with monkeypatch.context() as patch:
        patch.setattr(publication._Publisher,"before_register",swap)
        with pytest.raises(CorruptPackage):
            project.datasets.publish(p,request_key="late")
    with connection(project.registry.path,mode="rw") as db:
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute("UPDATE samples SET row_index=99 WHERE sample_number=1")
        db.execute("UPDATE samples SET row_index=1 WHERE sample_number=2")
        db.execute("UPDATE samples SET row_index=0 WHERE sample_number=1")
    state(project,"Published")
    assert project.datasets.publish(p,request_key="late").dataset_id.number==1


def test_old_schema(tmp_path,monkeypatch):
    scripts = migrations.load_scripts()
    with monkeypatch.context() as patch:
        patch.setattr(migrations,"load_scripts",lambda:scripts[:6])
        project = create(tmp_path)
        generate(project,"a")
    before = file_sha256(project.registry.path)
    p = preview(project)
    with pytest.raises(RegistryCompatibilityError):
        project.datasets.publish(p,request_key="old")
    assert before == file_sha256(project.registry.path)


@pytest.mark.parametrize("kind", ["G","NET","BLK","checksum","row"])
def test_damage(project,kind):
    p = preview(project)
    r = next(iter(project.generation.iter_samples(run_ids=p.spec.run_ids)))
    oid = {"G":r.graph_id,"NET":r.network_id}.get(kind,r.block_id)
    op = project.publications._lookup(oid=oid)
    entry = op.manifest.files[0]
    path = project.storage.resolve("data",str(PurePosixPath(op.manifest.address).parent / entry.path))
    if kind == "BLK":
        path.unlink()
    elif kind in ("row","checksum"):
        with h5py.File(path,"r+") as block:
            block["equilibrium_flow"][0,0] += 0.125
        if kind == "row":
            item = replace(entry,sha256=file_sha256(path),size=path.stat().st_size)
            manifest = replace(op.manifest,files=(item,))
            raw = manifest.bytes()
            path.with_name(PurePosixPath(manifest.address).name).write_bytes(raw)
            change(project,"UPDATE publications SET manifest_sha256=?,manifest_json=? WHERE request_key=?",
                   sha256(raw).hexdigest(),raw.decode(),op.request.request_key)
            change(project,"UPDATE files SET sha256=?,size=? WHERE publication_id=(SELECT publication_id "
                   "FROM publications WHERE request_key=?)",item.sha256,item.size,op.request.request_key)
    else:
        path.write_bytes(b"damaged")
    with pytest.raises(CorruptPackage, match=str(oid)) as err:
        project.datasets.publish(p, request_key="damaged")
    if kind == "row":
        assert "row hash" in str(err.value)
    if kind == "checksum":
        assert "SHA-256" in str(err.value)
    state(project)


def fail(*args, **kwargs):
    raise RuntimeError("injected")


@pytest.mark.parametrize("point,phase", [
    ("limit",None), ("plan",None), ("write","Writing"), ("validate","Writing"),
    ("move","Prepared"), ("batch","Published"), ("delete","Published"),
    ("missing","Published"), ("late","Published"), ("row","Published"),
])
def test_failure_resume(project,monkeypatch,point,phase):
    p = preview(project)
    with monkeypatch.context() as patch:
        if point == "limit":
            patch.setattr(plan,"MAX_BYTES",1)
        elif point == "plan":
            patch.setattr(sql,"save_plan",fail)
        elif point == "write":
            patch.setattr(publication,"write_package",fail)
        elif point == "validate":
            patch.setattr(publication,"read_package",fail)
        elif point == "move":
            publish = Storage.publish
            def moved(*args,**kwargs):
                publish(*args,**kwargs)
                fail()
            patch.setattr(Storage,"publish",moved)
        elif point == "batch":
            patch.setattr(sql,"BATCH",1)
            insert = sql.insert_batch
            def injected(db,batch):
                if db.execute("SELECT count(*) FROM dataset_members").fetchone()[0]:
                    fail()
                insert(db,batch)
            patch.setattr(sql,"insert_batch",injected)
        elif point == "delete":
            delete = sql.delete_plan
            def deleted(*args):
                delete(*args)
                fail()
            patch.setattr(sql,"delete_plan",deleted)
        else:
            before = publication._Publisher.before_register
            def altered(self,op):
                if point != "missing":
                    before(self,op)
                if point == "row":
                    change(project,"UPDATE samples SET row_hash=? WHERE sample_number=1","f"*64)
                else:
                    change(project,"UPDATE objects SET status='missing',status_reason='test' WHERE object_type='NET'")
                if point == "missing":
                    before(self,op)
            patch.setattr(publication._Publisher,"before_register",altered)
        old = read(project,"SELECT row_hash FROM samples WHERE sample_number=1")[0][0]
        with pytest.raises((ValueError,RuntimeError,CorruptPackage)):
            project.datasets.publish(p,request_key="retry")
    state(project,phase)
    if point in ("late","missing"):
        change(project,"UPDATE objects SET status='available',status_reason=NULL WHERE object_type='NET'")
    if point == "row":
        change(project,"UPDATE samples SET row_hash=? WHERE sample_number=1",old)
    if phase:
        op = project.publications.status("retry")
        assert op.error and op.object_id.number == 1
        assert read(project,"SELECT publication_id=reservation_id FROM publications WHERE request_key='retry'")==[(0,)]
    reopened = Project.open(project.context.paths.project_root)
    result = reopened.datasets.publish(p,request_key="retry")
    assert result.dataset_id.number == 1 and not result.reused
    if phase:
        assert op.created_at == result.created_at
    state(project,"Registered",2)


@pytest.mark.parametrize("point",["write","delete"])
def test_corrupt_plan(project,monkeypatch,point):
    p = preview(project)
    with monkeypatch.context() as patch:
        if point == "write":
            patch.setattr(publication,"write_package",fail)
        else:
            patch.setattr(sql,"delete_plan",fail)
        with pytest.raises(RuntimeError):
            project.datasets.publish(p,request_key="corrupt")
    change(project,"UPDATE dataset_publication_plans SET plan_hash=?", "a"*64)
    with pytest.raises(ValueError,match="plan_hash"):
        project.datasets.publish(p,request_key="corrupt")
    state(project,"Writing" if point=="write" else "Published")


@pytest.mark.parametrize("point",["member","file"])
def test_bad_repeat(project,point):
    p = preview(project)
    project.datasets.publish(p,request_key="repeat")
    if point == "member":
        change(project,"UPDATE dataset_members SET sample_number=3 WHERE sample_number=1")
        assert read(project,"SELECT count(*) FROM dataset_members")==[(2,)]
    else:
        project.storage.resolve("data","datasets/DS-0001/statistics.json").write_bytes(b"{}")
    with pytest.raises(CorruptPackage):
        Project.open(project.context.paths.project_root).datasets.publish(p,request_key="repeat")
    state(project,"Registered",2)


def test_no_plan(project,monkeypatch):
    p = preview(project)
    with monkeypatch.context() as patch:
        patch.setattr(sql,"delete_plan",fail)
        with pytest.raises(RuntimeError):
            project.datasets.publish(p,request_key="lost")
    change(project,"DELETE FROM dataset_publication_plans")
    with pytest.raises(CorruptPackage,match="Missing dataset plan"):
        project.datasets.publish(p,request_key="lost")
    assert project.publications.status("lost").phase == "Published"
    assert read(project, "SELECT count(*) FROM datasets")==[(0,)]
    assert read(project, "SELECT last_number FROM id_counters WHERE object_type='DS'")==[(1,)]


def test_same_key(project,monkeypatch):
    p = preview(project)
    gate = Barrier(2,timeout=30)
    original = PublicationService.publish
    def together(*args,**kwargs):
        gate.wait()
        return original(*args,**kwargs)
    def submit(i):
        try:
            return project.datasets.publish(p,request_key="race")
        except PublicationBusy:
            return None
    with monkeypatch.context() as patch:
        patch.setattr(PublicationService,"publish",together)
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(submit,range(2)))
    assert sum(o is not None and not o.reused for o in outcomes)==1
    assert project.datasets.publish(p,request_key="race").reused
    state(project,"Registered",2)


def test_prepared_race(project,monkeypatch):
    p = preview(project)
    with monkeypatch.context() as patch:
        patch.setattr(Storage,"publish",fail)
        with pytest.raises(RuntimeError):
            project.datasets.publish(p,request_key="resuming")
    assert project.publications.status("resuming").phase == "Prepared"
    original = PublicationService.publish
    def already_finished(service,*args,**kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(PublicationService,"publish",original)
            assert not project.datasets.publish(p,request_key="resuming").reused
        return original(service,*args,**kwargs)
    monkeypatch.setattr(PublicationService,"publish",already_finished)
    assert project.datasets.publish(p,request_key="resuming").reused
    state(project,"Registered",2)
