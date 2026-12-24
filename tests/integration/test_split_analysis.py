"""End-to-end precheck with a disposable v7 project and repeated problems."""

from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import sqlite3
import stat
import subprocess
import sys

import pytest

pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("networkx")

from test_dataset_publication import change, create
from test_dataset_access import tree
from test_dataset_batches import recipe
import transport_equilibrium as te
from transport_equilibrium import Project
from transport_equilibrium.datasets import Dataset, DatasetSpec, files
from transport_equilibrium.datasets.service import DatasetService
from transport_equilibrium.registry.repositories import datasets as sql
from transport_equilibrium.registry.exceptions import ObjectNotFoundError
from transport_equilibrium.splitting import SplitSpec, SplitAnalysis, service
from transport_equilibrium.storage import CorruptPackage, Storage


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    root = tmp_path_factory.mktemp("splits")
    p = create(root)
    api = p.generation
    ids = []
    for key in ("first","second"):
        rid = api.start(recipe(4,4),request_key=key).run_id
        ids.extend(api.resume(rid).sample_ids)
    assert len(ids)==32
    spec = DatasetSpec("all",sample_ids=ids,deduplication="sample_id")
    p.datasets.publish(p.datasets.preview(spec),request_key="both")
    return root


@pytest.fixture
def p(template,tmp_path):
    return Project.open(shutil.copytree(template,tmp_path/"copy"))


def spec(strategy="random_problem",seed=42,**kw):
    return SplitSpec("test","DS-0001",strategy,seed,counts=dict(train=24,val=4,test=4),**kw)


def test_analysis(p):
    ds = p.datasets.load("DS-0001")
    before = tree(p)
    a = p.splits.analyze(spec(stratify_by=["regime"]))
    assert isinstance(a,SplitAnalysis) and a.status=="precheck_passed" and a.reason_code is None
    assert a.dataset_id==ds.dataset_id and a.project_id==ds.project_id and a.issues==()
    assert a.dataset_hash==ds.dataset_hash and a.publication_hash==ds.publication_hash
    assert a.membership_hash==ds.membership_hash and a.sample_count==32
    assert a.group_count==16 and a.largest_group==2 and len(repr(a))<160
    assert [g.min_sample_id for g in a.groups]==list(ds.sample_ids[:16])
    assert a.statistics["distinct"]["problem_hash"]==16
    assert a.statistics["ranges"]["nodes"]==(12,20)
    assert a.statistics["shares"]["regime"]=={"medium":1.0}
    assert a.statistics["singletons"]==32
    assert not hasattr(a,"can_publish") and not hasattr(a,"assignments")
    obj = a.to_dict()
    assert json.loads(json.dumps(obj,allow_nan=False))==obj
    obj["groups"][0]["sample_ids"].clear()
    assert a.to_dict()["groups"][0]["sample_ids"]
    with pytest.raises(TypeError):
        a.bounds["train"]["lower"]=0
    with pytest.raises(TypeError):
        a.groups[0].category_counts["regime"]["medium"]=10
    with pytest.raises(AttributeError):
        a.groups[0].size=9
    assert p.splits.analyze(spec("unseen_demand")).group_count==8
    b = p.splits.analyze(spec("unseen_topology",fixed_factors=["nodes"],varying_factors=["family"]))
    assert b.status=="infeasible" and b.reason_code=="INFEASIBLE_CONSTRAINTS"
    assert [i.code for i in b.issues]==["FIXED_FACTOR_MISMATCH","NO_FACTOR_VARIATION","INSUFFICIENT_GROUPS"]
    assert b.issues[-1].expected["minimum"]==3 and b.issues[-1].actual==2
    assert b.group_count==2 and b.sample_count==32
    assert before==tree(p)


def test_process_and_batch(p,monkeypatch,tmp_path):
    reference = p.splits.analyze(spec())
    for batch in (1,7,2**31-1):
        monkeypatch.setattr(service,"_BATCH_SIZE",batch)
        a = p.splits.analyze(spec(seed=2**64-1))
        assert a.groups==reference.groups and a.spec.seed==2**64-1
    code = """
import json,sys
sys.path.insert(0,sys.argv[1])
from transport_equilibrium import Project
from transport_equilibrium.splitting import SplitSpec
s=SplitSpec('test','DS-0001','random_problem',42,counts=dict(train=24,val=4,test=4))
print(json.dumps(Project.open(sys.argv[2]).splits.analyze(s).to_dict(),allow_nan=False))
"""
    raw = subprocess.check_output([sys.executable,"-I","-B","-c",code,str(Path(te.__file__).resolve().parents[1]),
                                   str(p.context.paths.project_root)],cwd=tmp_path)
    assert json.loads(raw)==reference.to_dict()


def test_input(p,monkeypatch):
    with pytest.raises(ObjectNotFoundError):
        p.splits.analyze(SplitSpec("unknown","DS-9999","random_problem",0))
    monkeypatch.setattr(DatasetService,"load",lambda *a,**kw:pytest.fail("early I/O"))
    with pytest.raises(TypeError):
        p.splits.analyze({})
    with pytest.raises(ValueError):
        p.splits.analyze(spec(seed=-1))


def test_readonly(p,monkeypatch,tmp_path):
    root = p.context.paths.project_root
    for folder in (root/"data").iterdir():
        if folder.name!="datasets":
            folder.rename(tmp_path/folder.name)
    files_ro = [path for path in root.rglob("*") if path.is_file()]
    calls = Counter()
    seen = []
    original = Storage.resolve
    load = DatasetService.load
    metadata = Dataset.iter_metadata
    session = sql.session

    def guarded(self,root,address):
        assert root=="data" and str(address).startswith("datasets/")
        return original(self,root,address)

    def opened(self,oid,**kw):
        assert kw=={"verify":"standard"}
        calls["load"]+=1
        return load(self,oid,**kw)

    def stream(self,**kw):
        calls["stream"]+=1
        for row in metadata(self,**kw):
            calls["rows"]+=1
            yield row

    @contextmanager
    def track(*args):
        with session(*args) as entry:
            seen.append(entry[0])
            yield entry

    def forbidden(*args,**kw):
        pytest.fail("unexpected physical access or publication")

    monkeypatch.setattr(Storage,"resolve",guarded)
    monkeypatch.setattr(DatasetService,"load",opened)
    monkeypatch.setattr(Dataset,"iter_metadata",stream)
    monkeypatch.setattr(sql,"session",track)
    monkeypatch.setattr(h5py.h5f,"open",forbidden)
    for name in ("iter_samples","iter_batches","load_sample"):
        monkeypatch.setattr(Dataset,name,forbidden)
    for name in ("preview","publish","audit"):
        monkeypatch.setattr(DatasetService,name,forbidden)
    try:
        for path in files_ro:
            path.chmod(stat.S_IREAD)
        before = tree(p)
        assert p.splits.analyze(spec()).status=="precheck_passed"
        assert before==tree(p)
    finally:
        for path in files_ro:
            path.chmod(stat.S_IREAD | stat.S_IWRITE)
    assert calls==dict(load=1,stream=1,rows=32)
    assert len(seen)==5
    for db in seen:
        with pytest.raises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")


@pytest.mark.parametrize("kind",["order","hash","extra","short","missing","binding","index","source","stop"])
def test_corrupt(p,kind,monkeypatch):
    original = Dataset.iter_metadata
    closed = []
    def stream(ds,**kw):
        try:
            rows = list(original(ds,**kw))
            if kind=="order":
                rows.reverse()
            elif kind=="hash":
                from dataclasses import replace
                rows[0]=replace(rows[0],record=replace(rows[0].record,sample_hash="0"*64))
            elif kind=="short":
                rows.pop()
            elif kind=="extra":
                rows.append(rows[0])
            yield from rows
            if kind=="missing":
                change(p,"DELETE FROM dataset_members WHERE sample_number=1")
            elif kind=="binding":
                change(p,"UPDATE objects SET status='missing',status_reason='test' WHERE object_type='DS'")
            elif kind=="source":
                change(p,"UPDATE samples SET sample_hash=printf('%064d',0) WHERE sample_number=1")
            elif kind=="index":
                path = p.storage.resolve("data","datasets/DS-0001/"+files.IDS)
                path.write_bytes(path.read_bytes()[:-1]+b"x")
            elif kind=="stop":
                raise KeyboardInterrupt
        finally:
            closed.append(True)
    monkeypatch.setattr(Dataset,"iter_metadata",stream)
    from transport_equilibrium.registry.exceptions import ObjectUnavailableError
    with pytest.raises(KeyboardInterrupt if kind=="stop" else (CorruptPackage,ObjectUnavailableError)):
        p.splits.analyze(spec())
    assert closed==[True]
