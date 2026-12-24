"""Physical audit on isolated copies, including locally corrupted containers."""

from collections import Counter
from contextlib import contextmanager
import gc
import json
import os
import shutil
import sqlite3
import stat
import weakref

import pytest

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("networkx")

from test_dataset_access import tree, reseal
from test_dataset_batches import recipe
from test_dataset_publication import change, create, generate
from test_dataset_samples import path_for
from transport_equilibrium import Project
from transport_equilibrium.datasets import DatasetSpec, audit_physical as phys, files
from transport_equilibrium.generation import BprSpec, GraphSpec
from transport_equilibrium.generation.series import blocks, verification
from transport_equilibrium.generation.series.recipe import GenerationRecipe, GraphGroup, DemandGroup
from transport_equilibrium.generation.demand import DemandSpec
from transport_equilibrium.registry.repositories import datasets as sql
from transport_equilibrium.storage import formats

DS = "DS-0001"
SPARSE = "DS-0002"


def publish(p, key, ids):
    spec = DatasetSpec(key, sample_ids=ids, deduplication="sample_id")
    return p.datasets.publish(p.datasets.preview(spec), request_key=key).dataset_id


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    root = tmp_path_factory.mktemp("physical")
    p = create(root)
    api = p.generation
    rid = api.start(recipe(4,4), request_key="first").run_id
    ids = sorted(api.resume(rid).sample_ids, key=lambda x: x.number)
    _, last = generate(p,"second")
    assert len(ids) == 16
    publish(p,"ten",ids[:6]+ids[8:10]+list(last))
    publish(p,"sparse",[ids[0], ids[2]])
    return root


@pytest.fixture
def p(template, tmp_path):
    return Project.open(shutil.copytree(template, tmp_path/"copy"))


@pytest.fixture
def rows(p):
    return list(p.datasets.load(DS).iter_metadata())


def audit(p, oid=DS, limit=1000):
    before = tree(p)
    a = p.datasets.audit(oid, level="full", max_issues=limit)
    assert before == tree(p)
    assert json.loads(json.dumps(a.to_dict(),allow_nan=False)) == a.to_dict()
    c = a.counts
    if c.expected_samples is not None:
        assert c.expected_samples == c.checked_samples + c.blocked_samples
    assert c.passed_samples + c.failed_samples == c.checked_samples
    assert c.error_count == len(a.errors)+a.omitted_issues
    return a


def codes(a):
    assert not a.ok
    return [i.code for i in a.errors]


def alter(path, name="demand", index=3):
    with h5py.File(path, "r+") as h:
        ds = h[name]
        key = (index,) + (0,)*(ds.ndim-1)
        ds[key] = ds[key]+1


def test_ok(p, rows, monkeypatch):
    ds = p.datasets.load(DS, verify="full")
    assert len({r.run_id for r in rows}) == 2 and len({r.nodes for r in rows}) > 1
    calls = Counter()
    active = []
    orig = sql.session

    @contextmanager
    def track(*args):
        with orig(*args) as entry:
            active.append(entry[0])
            yield entry
        calls["closed"] += 1
        with pytest.raises(sqlite3.ProgrammingError):
            active.pop().execute("SELECT 1")

    def instrument(owner, name):
        fn = getattr(owner, name)
        def counted(*args, **kw):
            assert not active
            calls[name] += 1
            return fn(*args, **kw)
        monkeypatch.setattr(owner,name,counted)

    monkeypatch.setattr(sql,"session",track)
    for owner,name in ((verification,"read_graph"),(verification,"read_network"),(phys,"file_sha256"),
                       (h5py.h5f,"open"),(blocks,"checked_sample"),(h5py.Dataset,"__getitem__")):
        instrument(owner,name)
    monkeypatch.setattr(formats,"check_hdf5",lambda *a, **k: pytest.fail("whole block"))
    a = audit(p,ds.dataset_id)
    assert a.ok and a.dataset_hash == ds.dataset_hash and a.publication_hash == ds.publication_hash
    assert set(a.checks.to_dict().values()) == {"passed"}
    assert a.counts.checked_samples == a.counts.passed_samples == len(ds) == 10
    assert (a.counts.checked_graphs,a.counts.checked_networks,a.counts.checked_blocks)==(3,4,4)
    assert calls == dict(read_graph=3, read_network=4, file_sha256=4, open=4,
                         checked_sample=10, __getitem__=360, closed=3)
    assert "100.00%" in a.summary() and a.summary().startswith("DS-0001   FULL   PASSED")


def test_unknown(p):
    a = audit(p,"DS-0999")
    assert codes(a) == ["DATASET_NOT_FOUND"] and "%" not in a.summary()
    assert a.checks.graphs == a.checks.samples == "blocked"


def test_sparse(p, rows, monkeypatch):
    alter(path_for(p, rows[0].block_id), index=1)
    calls = Counter()
    original = h5py.Dataset.__getitem__

    def get(ds, key):
        assert type(key) is int and key in (0,2)
        calls[ds.name,key] += 1
        return original(ds,key)

    monkeypatch.setattr(h5py.Dataset,"__getitem__",get)
    a = audit(p,SPARSE)
    assert codes(a) == ["BLOCK_HASH_MISMATCH"] and a.counts.passed_samples == 2
    assert a.checks.blocks == "failed" and a.checks.samples == "passed"
    assert len(calls) == 72 and set(calls.values()) == {1}
    assert "100.00%" in a.summary()


def test_mixed(p, rows):
    alter(path_for(p,rows[0].block_id))
    path_for(p,rows[4].network_id,"bpr.npz").unlink()
    path_for(p,rows[6].graph_id,"topology.npz").unlink()
    a = audit(p)
    assert codes(a) == ["GRAPH_FILE_MISSING","NETWORK_FILE_MISSING","BLOCK_HASH_MISMATCH","ROW_HASH_MISMATCH"]
    c = a.counts
    assert (c.checked_samples,c.passed_samples,c.failed_samples,c.blocked_samples)==(6,5,1,4)
    assert (c.checked_graphs,c.checked_networks,c.checked_blocks)==(3,3,2)
    assert [i.affected_count for i in a.errors] == [2,2,4,None]
    assert a.errors[-1].object_id == rows[3].sample_id and a.errors[-1].row_index == 3
    assert "60.00%" in a.summary() and "50.00%" in a.summary()
    b = audit(p, limit=1)
    assert b.counts == c and b.checks == a.checks and b.errors == a.errors[:1] and b.omitted_issues == 3


@pytest.mark.parametrize("key",["demand","equilibrium_flow","solver/solver_iterations","metadata/job_id"])
def test_local(p, rows, key):
    alter(path_for(p,rows[0].block_id),key,1)
    a = audit(p)
    assert codes(a) == ["BLOCK_HASH_MISMATCH","ROW_HASH_MISMATCH"]
    assert a.errors[1].object_id == rows[1].sample_id and a.counts.passed_samples == 9
    assert a.counts.failed_samples == 1


@pytest.mark.parametrize("key",["absent","size","denied"])
def test_block(p, rows, key, monkeypatch):
    path = path_for(p,rows[0].block_id)
    if key == "absent":
        path.unlink()
        code = "BLOCK_FILE_MISSING"
    elif key == "size":
        path.write_bytes(b"bad")
        code = "BLOCK_SIZE_MISMATCH"
    else:
        original = phys.file_sha256
        def denied(f):
            if f == path:
                raise PermissionError
            return original(f)
        monkeypatch.setattr(phys,"file_sha256",denied)
        code = "BLOCK_FILE_UNAVAILABLE"
    a = audit(p)
    assert codes(a) == [code] and a.counts.blocked_samples == 4 and a.counts.passed_samples == 6
    assert a.checks.samples == "blocked"


@pytest.mark.parametrize("kind", ["attrs","shape","dtype","soft","external","alias","virtual","storage"])
def test_schema(p, rows, kind, monkeypatch):
    bid = rows[0].block_id
    path = path_for(p,bid)
    op = p.publications._lookup(oid=bid)
    with h5py.File(path,"r+") as h:
        if kind == "attrs":
            h.attrs.modify("graph_id","G-9999")
        else:
            del h["demand"]
            if kind == "soft":
                h["demand"] = h5py.SoftLink("/equilibrium_flow")
            elif kind == "external":
                h["demand"] = h5py.ExternalLink("missing.h5","/array")
            elif kind == "alias":
                h["demand"] = h["equilibrium_flow"]
            elif kind == "virtual":
                layout = h5py.VirtualLayout(shape=(4,12,12),dtype="<f8")
                layout[:] = h5py.VirtualSource("missing.h5","array", shape=(4,12,12))
                h.create_virtual_dataset("demand",layout)
            elif kind == "storage":
                h.create_dataset("demand",shape=(4,12,12),dtype="<f8",external=[("missing",0,4608)])
            else:
                h.create_dataset("demand",shape=(4,12,13 if kind=="shape" else 12),dtype="<f4" if kind=="dtype" else "<f8")
    reseal(p,op,path)
    monkeypatch.setattr(h5py.Dataset,"__getitem__",lambda *args: pytest.fail("untrusted row"))
    a = audit(p,SPARSE)
    assert codes(a) == ["BLOCK_ATTRIBUTES_INVALID" if kind=="attrs" else "BLOCK_SCHEMA_INVALID"]
    assert a.counts.blocked_samples == 2



@pytest.mark.parametrize("kind", ["topology","geometry","bpr","order"])
def test_sources(p, rows, kind):
    gid, nid = rows[0].graph_id, rows[0].network_id
    if kind == "geometry":
        path = path_for(p, gid, "nodes.csv")
        data = bytearray(path.read_bytes())
        i = data.index(b",", data.index(b"\n")) + 1
        data[i] = ord("7")
        path.write_bytes(data)
        code = "GRAPH_HASH_MISMATCH"
    else:
        oid = gid if kind=="topology" else nid
        op = p.publications._lookup(oid=oid)
        path = path_for(p,oid,"topology.npz" if kind=="topology" else "bpr.npz")
        with np.load(path,allow_pickle=False) as archive:
            arrays = dict(archive)
        if kind == "topology":
            arrays["head"][0] = arrays["tail"][0]
            code = "GRAPH_INVALID"
        elif kind == "order":
            arrays["edge_id"] = arrays["edge_id"][::-1]
            code = "EDGE_ORDER_MISMATCH"
        else:
            arrays["capacity"][0] = -1
            code = "BPR_MISMATCH"
        np.savez(path,**arrays)
        reseal(p,op,path)
    a = audit(p)
    assert codes(a) == [code]
    assert a.counts.blocked_samples == (6 if kind in ("topology","geometry") else 4)
    assert a.checks.blocks == "blocked"


@pytest.mark.parametrize("also_hash",[False,True])
def test_missing_member(p, rows, also_hash):
    change(p, "DELETE FROM dataset_members WHERE dataset_pk=(SELECT min(dataset_pk) FROM dataset_members) AND sample_number=2")
    if also_hash:
        change(p,"UPDATE samples SET sample_hash=printf('%064d',0) WHERE sample_number=2")
    a = audit(p)
    assert codes(a) == ["MISSING_MEMBER"] + ["SAMPLE_HASH_MISMATCH"]*also_hash
    assert a.counts.blocked_samples == 1 and a.counts.passed_samples == 9
    assert a.counts.checked_blocks == 4 and a.checks.samples == "blocked"


def test_bad_index(p, monkeypatch):
    path = p.storage.resolve("data",f"datasets/{DS}/{files.IDS}")
    path.unlink()
    monkeypatch.setattr(verification,"read_graph",lambda *a: pytest.fail("untrusted"))
    a = audit(p)
    assert codes(a) == ["FILE_MISSING"]
    assert a.counts.blocked_samples == 10 and a.counts.checked_graphs == 0


@pytest.mark.parametrize("lost", [False,True])
def test_read_failure(p,monkeypatch,lost):
    get = h5py.Dataset.__getitem__
    def fail(ds,key):
        if key == 1:
            if lost:
                ds.file.close()
            raise OSError("read")
        return get(ds,key)
    monkeypatch.setattr(h5py.Dataset,"__getitem__",fail)
    a = audit(p,DS)
    assert set(codes(a)) == {"ROW_READ_FAILED"}
    assert a.counts.failed_samples == 0 and a.checks.samples == "blocked"
    assert a.counts.blocked_samples == (6 if lost else 4)


@pytest.mark.parametrize("which", ["independent","links","file"])
def test_final_snapshot(p, rows, monkeypatch, which):
    original = phys.physical
    path = path_for(p,rows[0].block_id)
    def switched(*args):
        original(*args)
        if which=="independent":
            generate(p, "other")
        elif which=="links":
            change(p,"UPDATE samples SET sample_hash=printf('%064d',0) WHERE sample_number=4")
        else:
            now = path.stat().st_mtime_ns
            os.utime(path,ns=(now,now+2_000_000_000))
    monkeypatch.setattr(phys,"physical",switched)
    a = p.datasets.audit(DS,level="full")
    assert a.counts.passed_samples == 10
    if which=="independent":
        assert a.ok
    else:
        assert codes(a) == ["SOURCE_CHANGED_DURING_AUDIT"]


def test_interrupt(p,monkeypatch):
    orig = blocks.checked_sample
    samples = []
    gc.collect()
    baseline = h5py.h5f.get_obj_count()
    def probe(*args):
        sample = orig(*args)
        samples.extend((weakref.ref(sample.demand), weakref.ref(sample.equilibrium_flow)))
        return sample

    for problem in (KeyboardInterrupt,RuntimeError):
        def stop(*args):
            raise problem
        with monkeypatch.context() as patch:
            patch.setattr(blocks,"checked_sample",stop)
            with pytest.raises(problem):
                p.datasets.audit(DS,level="full")
        gc.collect()
        assert h5py.h5f.get_obj_count() == baseline
    monkeypatch.setattr(blocks,"checked_sample",probe)
    for _ in range(2):
        assert audit(p).ok
        gc.collect()
        assert all(obj() is None for obj in samples)
        assert h5py.h5f.get_obj_count() == baseline


@pytest.mark.parametrize("bad",[False,True])
def test_read_only(p,rows,monkeypatch,bad):
    if bad:
        alter(path_for(p,rows[0].block_id))
    paths = [f for f in p.context.paths.project_root.rglob("*") if f.is_file()]
    from transport_equilibrium.generation.series import work
    monkeypatch.setattr(work,"solve",lambda *a,**kw:pytest.fail("solver"))
    try:
        for path in paths:
            path.chmod(stat.S_IREAD)
        assert audit(p).ok != bad
    finally:
        for path in paths:
            path.chmod(stat.S_IREAD | stat.S_IWRITE)


def test_overload_and_shared_graph(tmp_path):
    p = create(tmp_path)
    api = p.generation
    spec = GenerationRecipe((GraphGroup(GraphSpec("grid",rows=1,cols=2)),),
                            (BprSpec(capacity=1.),),
                            tuple(DemandGroup(DemandSpec("uniform",10+i,active_pairs=1)) for i in range(24)),
                            seed=8,block_size=24)
    rid = api.start(spec,request_key="overload").run_id
    ids = api.resume(rid).sample_ids
    assert len(ids)==24
    publish(p,"selected",ids[:22])
    ds = p.datasets.load(DS,verify="full")
    row = next(ds.iter_metadata())
    assert row.max_load > 1 and audit(p).ok
    path_for(p,row.graph_id,"nodes.csv").unlink()
    a = audit(p)
    assert codes(a)==["GRAPH_FILE_MISSING"] and a.counts.blocked_samples==22
    assert a.errors[0].sample_examples==tuple(ds.sample_ids[:20]) and a.errors[0].affected_count==22
    assert (a.counts.checked_graphs,a.counts.checked_networks,a.counts.checked_blocks)==(1,0,0)



def test_repeated_hash(p,rows):
    _, ids = generate(p, "third")
    oid = publish(p,"twin",[rows[-1].sample_id,ids[-1]])
    ds = p.datasets.load(oid,verify="full")
    assert ds.sample_hashes[0] == ds.sample_hashes[1]
    a = audit(p, oid)
    assert a.ok and a.counts.checked_blocks == 2 and a.counts.passed_samples == 2



@pytest.mark.parametrize("name,code", [
    ("demand", "DEMAND_INVALID"),
    ("equilibrium_flow", "FLOW_INVALID"),
    ("solver/solver_iterations", "SOLVER_METADATA_INVALID"),
])
def test_inner_checks(p,rows,name,code):
    # Match the external row digest to exercise the subsequent content checks.
    path = path_for(p,rows[0].block_id)
    with h5py.File(path, "r+") as h:
        ds = h[name]
        ds[(0,)*ds.ndim] = -1
        data = {}
        def take(key,obj):
            if isinstance(obj, h5py.Dataset):
                data[key] = obj[0]
        h.visititems(take)
    change(p, "UPDATE samples SET row_hash=? WHERE sample_number=1",blocks._row_hash(data))
    a = audit(p,SPARSE)
    assert codes(a)==["BLOCK_HASH_MISMATCH",code]
    assert a.counts.failed_samples == a.counts.passed_samples == 1
