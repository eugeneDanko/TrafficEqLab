"""Public access to a sparse DS in a disposable copy. No working registry."""

from collections import Counter
from collections.abc import Mapping
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import PurePosixPath
import gc
import shutil
import sqlite3
import stat
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("networkx")

from test_dataset_publication import create, change
from test_dataset_access import tree
from transport_equilibrium import Project
from transport_equilibrium.datasets import DatasetSample, DatasetSpec
from transport_equilibrium.generation import GraphSpec, BprSpec
from transport_equilibrium.generation.demand import DemandSpec
from transport_equilibrium.generation.series import GraphGroup, DemandGroup, GenerationRecipe
from transport_equilibrium.generation.service import GenerationService
from transport_equilibrium.publication_service import PublicationService
from transport_equilibrium.registry.exceptions import RegistryError
from transport_equilibrium.registry.repositories import datasets as sql
from transport_equilibrium.storage import CorruptPackage, formats, integrity

DS = "DS-0001"
RUNS = ["RUN-000001", "RUN-000002"]


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    root = tmp_path_factory.mktemp("samples")
    p = create(root)
    api = p.generation
    ids = []
    for cols in (3, 4):
        recipe = GenerationRecipe(
            (GraphGroup(GraphSpec("grid", rows=2, cols=cols)),), (BprSpec(),),
            tuple(DemandGroup(DemandSpec("uniform", q, active_pairs=2), evening_q=q*2)
                  for q in (100, 200)), seed=42, block_size=4)
        rid = api.start(recipe, request_key=f"run{cols}").run_id
        audit = api.resume(rid)
        assert audit.published == 4
        ids.extend(audit.sample_ids)
    for key, chosen in (("chosen", [ids[i] for i in (7, 5, 2, 1)]), ("other", [ids[3]])):
        preview = p.datasets.preview(DatasetSpec(key, sample_ids=chosen, deduplication="sample_id"))
        p.datasets.publish(preview, request_key=key)
    return root


@pytest.fixture
def p(template, tmp_path):
    return Project.open(shutil.copytree(template, tmp_path / "copy"))


def path_for(p, oid, name=None):
    op = p.publications._lookup(oid=oid)
    path = PurePosixPath(op.manifest.address).parent / (name or op.manifest.files[0].path)
    return p.storage.resolve("data", str(path))


def test_restart(p):
    script = """
import sys
from transport_equilibrium import Project
from transport_equilibrium.datasets import DatasetSample
ds = Project.open(sys.argv[1]).datasets.load("DS-0001")
for i in (0, len(ds)-1, -1, -len(ds)):
    s = ds[i]
    assert isinstance(s, DatasetSample) and s.dataset_id == ds.dataset_id
    assert s.sample_id == ds.sample_ids[i] and s.sample_hash == ds.sample_hashes[i]
    assert s.demand.shape == (len(s.network.graph.node_id),)*2
    assert s.equilibrium_flow.shape == (len(s.network.graph.edge_id),)
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", script, str(p.context.paths.project_root)], check=True)


def plain(value):
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return list(map(plain, value))
    return value


def test_equivalence(p):
    api = p.generation
    ds = p.datasets.load(DS)
    records = {r.sample_id:r for r in api.iter_samples(run_ids=RUNS)}
    assert [sid.number for sid in ds.sample_ids] == [2, 3, 6, 8]
    for i, current in enumerate(ds.iter_samples()):
        sid = ds.sample_ids[i]
        r = records[sid]
        expected = api.load_sample(sid)
        net = api.load_network(r.network_id)
        for s in (current, ds[i], ds.load_sample(sid), ds.load_sample(str(sid))):
            assert s.dataset_id == ds.dataset_id and s.sample_hash == ds.sample_hashes[i]
            for name in ("sample_id", "run_id", "network_id", "graph_id", "demand_id",
                         "bpr_id", "block_id", "row_index", "sample_hash"):
                assert getattr(s, name) == getattr(r, name)
            assert plain(s.metadata) == expected.metadata and plain(s.diagnostics) == expected.diagnostics
            assert s.demand.dtype == s.equilibrium_flow.dtype == np.dtype("<f8")
            np.testing.assert_array_equal(s.demand, expected.demand)
            np.testing.assert_array_equal(s.equilibrium_flow, expected.equilibrium_flow)
            np.testing.assert_array_equal(s.network.graph.edge_id, s.network.profile.edge_id)
            for attr, keys in (("graph", "node_id edge_id tail head x y"),
                               ("profile", "edge_id free_time capacity alpha beta")):
                for key in keys.split():
                    np.testing.assert_array_equal(getattr(getattr(s.network, attr), key),
                                                  getattr(getattr(net, attr), key))
    assert i == 3


def test_immutable(p):
    ds = p.datasets.load(DS)
    s = ds[0]
    g, b = s.network.graph, s.network.profile
    assert not hasattr(s, "sample")
    for a in (s.demand, s.equilibrium_flow, g.node_id, g.edge_id, g.tail, g.head, g.x, g.y,
              b.edge_id, b.free_time, b.capacity, b.alpha, b.beta):
        with pytest.raises(ValueError):
            a.flat[0] = 0
        with pytest.raises(ValueError):
            a.setflags(write=True)
        copy = a.copy()
        copy.flat[0] += 1
        assert copy.flat[0] != a.flat[0]
    for data in (s.diagnostics, s.metadata):
        with pytest.raises(TypeError):
            data["test"] = 1
    for obj, key in ((s, "sample_id"), (s.network, "graph"), (g, "tail"), (b, "alpha"),
                     (g.spec, "rows"), (g.metrics, "degrees")):
        with pytest.raises(AttributeError):
            setattr(obj, key, None)
    np.testing.assert_array_equal(s.demand, ds[0].demand)
    np.testing.assert_array_equal(g.tail, ds[1].network.graph.tail)


def test_wrong_edges(p, monkeypatch):
    ds = p.datasets.load(DS)
    load = GenerationService._read_network

    def wrong(*args):
        net = load(*args)
        return replace(net, profile=replace(net.profile, edge_id=net.profile.edge_id[::-1]))

    monkeypatch.setattr(GenerationService, "_read_network", wrong)
    with pytest.raises(CorruptPackage, match="edge order"):
        ds[0]

def test_one_row(p, monkeypatch):
    ds = p.datasets.load(DS, verify="full")
    foreign = p.datasets.load("DS-0002").sample_ids[0]
    seen = Counter()
    opened = []
    original = sql.session
    active = []

    @contextmanager
    def session(project):
        seen["sessions"] += 1
        with original(project) as state:
            active.append(1)
            try:
                yield state
            finally:
                active.pop()

    monkeypatch.setattr(sql, "session", session)
    monkeypatch.setattr(sql, "block_members", lambda *_: pytest.fail("read sibling metadata"))
    monkeypatch.setattr(sql, "verify_index", lambda *_: pytest.fail("full DS scan"))
    monkeypatch.setattr(formats, "read_hdf5", lambda *_a, **_kw: pytest.fail("full HDF5"))
    monkeypatch.setattr(formats, "check_hdf5", lambda *_a, **_kw: pytest.fail("full HDF5 check"))
    verify = PublicationService._verify
    hash_file = integrity.file_sha256
    file_open = h5py.h5f.open
    getitem = h5py.Dataset.__getitem__

    def checked(self, op, mode):
        assert not active
        kind = op.object_id.object_type.prefix
        assert mode == ("quick" if kind == "BLK" else "full")
        seen[kind] += 1
        return verify(self, op, mode)

    def opened_file(*args, **kwargs):
        assert not active
        handle = file_open(*args, **kwargs)
        opened.append(handle)
        return handle

    def digest(path, *args, **kwargs):
        assert not str(path).endswith(".h5")
        return hash_file(path, *args, **kwargs)

    from transport_equilibrium.generation.series import blocks
    original_check = blocks.check_attributes

    def check(actual, expected):
        assert len(opened) == 1 and opened[0].valid
        seen["attrs"] += 1
        return original_check(actual, expected)

    monkeypatch.setattr(blocks, "check_attributes", check)

    def selected(self, key, *args, **kwargs):
        assert seen["attrs"] == 1 and len(opened) == 1 and opened[0].valid
        assert key == 1
        seen[self.name] += 1
        return getitem(self, key, *args, **kwargs)

    def count(name):
        load = getattr(GenerationService, name)

        def wrapped(*args):
            seen[name] += 1
            return load(*args)

        monkeypatch.setattr(GenerationService, name, wrapped)

    count("_read_graph")
    count("_read_network")
    monkeypatch.setattr(PublicationService, "_verify", checked)
    monkeypatch.setattr(integrity, "file_sha256", digest)
    monkeypatch.setattr(h5py.h5f, "open", opened_file)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", selected)
    it = ds.iter_samples()
    for arg in (True, 1., "0", -5, 4, slice(None)):
        with pytest.raises((TypeError, IndexError)):
            ds[arg]
    with pytest.raises(LookupError):
        ds.load_sample(foreign)
    assert not seen and not opened
    sample = next(it)
    assert not active and len(opened) == 1 and not any(f.valid for f in opened)
    assert all(seen[k] == 1 for k in ("G", "NET", "BLK", "sessions", "_read_graph", "_read_network",
                                       "/demand", "/equilibrium_flow", "/metadata/sample_id", "/solver/solver_name"))
    assert set(seen.values()) == {1}
    assert sum(key.startswith("/") for key in seen) == 36
    before = seen.copy()
    assert len(repr(sample)) < 180 and DS in repr(sample) and str(sample.sample_id) in repr(sample)
    assert sample.network.graph.metrics and sample.demand.shape == (6, 6)
    assert sample.diagnostics and sample.metadata and seen == before
    block = path_for(p, sample.block_id)
    other = block.with_suffix(".paused")
    block.rename(other)
    other.rename(block)
    it.close()
    assert not active and len(opened) == 1


@pytest.mark.parametrize("kind", ["DS", "G", "NET", "BLK", "member", "hash", "job", "network", "block", "row"])
def test_registry_changed(p, kind):
    ds = p.datasets.load(DS)
    if kind in ("DS", "G", "NET", "BLK"):
        change(p, "UPDATE objects SET status='missing',status_reason='test' WHERE object_type=?", kind)
    elif kind == "member":
        change(p, "DELETE FROM dataset_members WHERE sample_number=2")
    elif kind == "hash":
        change(p, "UPDATE samples SET sample_hash=printf('%064d',0) WHERE sample_number=2")
    else:
        # Simulate externally damaged links on the test copy.
        column, table, condition, value = {
            "job": ("job_number", "samples", "sample_number=2", "999"),
            "network": ("net_pk", "solver_jobs", "job_number=2", "(SELECT net_pk FROM solver_jobs WHERE job_number=6)"),
            "block": ("block_pk", "samples", "sample_number=2", "999"),
            "row": ("row_index", "samples", "sample_number=2", "99"),
        }[kind]
        with closing(sqlite3.connect(p.registry.path)) as db:
            db.execute("PRAGMA foreign_keys=OFF")
            assert db.execute(f"UPDATE {table} SET {column}={value} WHERE {condition}").rowcount == 1
            db.commit()
    before = tree(p)
    with pytest.raises((RegistryError, LookupError, CorruptPackage)) as exc:
        ds[0]
    assert any(DS in note and str(ds.sample_ids[0]) in note for note in exc.value.__notes__)
    with pytest.raises((RegistryError, LookupError, CorruptPackage)):
        next(ds.iter_batches())
    assert tree(p) == before


@pytest.mark.parametrize("kind", ["graph", "bpr", "manifest", "absent", "attrs", "schema",
                                  "demand", "equilibrium_flow", "metadata/job_id", "solver/solver_name"])
def test_physical_changed(p, kind):
    ds = p.datasets.load(DS)
    r = next(ds.iter_metadata())
    path = path_for(p, r.block_id)
    size = path.stat().st_size
    if kind == "graph":
        path_for(p, r.graph_id, "topology.npz").write_bytes(b"damage")
    elif kind == "bpr":
        path_for(p, r.network_id, "bpr.npz").write_bytes(b"damage")
    elif kind == "manifest":
        op = p.publications._lookup(oid=r.block_id)
        p.storage.resolve("data", op.manifest.address).write_bytes(b"{}")
    elif kind == "absent":
        path.unlink()
    else:
        with h5py.File(path, "r+") as block:
            if kind == "attrs":
                block.attrs.modify("size", 99)
            elif kind == "schema":
                block.move("metadata/side", "metadata/fake")
            else:
                key = (r.row_index,) + (0,)*(block[kind].ndim - 1)
                block[kind][key] += 1
        if kind != "schema":
            assert path.stat().st_size == size
    before = tree(p)
    with pytest.raises((OSError, CorruptPackage, ValueError)) as exc:
        ds[0]
    if kind in ("demand", "equilibrium_flow", "metadata/job_id", "solver/solver_name"):
        assert "row hash" in str(exc.value)
    context = " ".join(exc.value.__notes__)
    handles = h5py.h5f.get_obj_count()
    with pytest.raises((OSError, CorruptPackage, ValueError)):
        next(ds.iter_batches())
    assert h5py.h5f.get_obj_count() <= handles
    for key in (ds.dataset_id, r.sample_id, r.graph_id, r.network_id, r.block_id, f"row_index={r.row_index}"):
        assert str(key) in context
    assert tree(p) == before



@pytest.mark.parametrize("kind", ["extra", "group", "soft", "external", "alias", "dtype", "shape"])
def test_strict_layout(p, kind, monkeypatch):
    from test_dataset_access import reseal

    ds = p.datasets.load(DS)
    r = next(ds.iter_metadata())
    op = p.publications._lookup(oid=r.block_id)
    path = path_for(p, r.block_id)
    with h5py.File(path, "r+") as block:
        if kind == "extra":
            block.create_dataset("extra", data=np.zeros(4))
        elif kind == "group":
            block.create_group("unrelated")
        elif kind == "soft":
            block["ref"] = h5py.SoftLink("/demand")
        elif kind == "external":
            block["ref"] = h5py.ExternalLink("absent.h5", "/demand")
        elif kind == "alias":
            block["ref"] = block["demand"]
        else:
            del block["demand"]
            block.create_dataset("demand", shape=(4, 6, 6 if kind == "dtype" else 7),
                                 dtype="i8" if kind == "dtype" else "f8")
    reseal(p, op, path)
    before = tree(p)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", lambda *_: pytest.fail("read before layout validation"))
    with pytest.raises(ValueError):
        ds[0]
    with pytest.raises(ValueError):
        next(ds.iter_batches())
    assert tree(p) == before


def test_sibling(p):
    ds = p.datasets.load(DS, verify="full")
    a, b = tuple(ds.iter_metadata())[:2]
    assert a.block_id == b.block_id
    path = path_for(p, a.block_id)
    size = path.stat().st_size
    with h5py.File(path, "r+") as f:
        f["equilibrium_flow"][b.row_index, 0] += 0.125
    assert path.stat().st_size == size
    before = tree(p)
    it = ds.iter_samples()
    good = next(it)
    with pytest.raises(CorruptPackage, match="row hash"):
        next(it)
    with pytest.raises(StopIteration):
        next(it)
    with pytest.raises(CorruptPackage, match="SHA-256"):
        p.datasets.load(DS, verify="full")
    assert good.sample_id == a.sample_id and good.network.graph and good.demand.shape == (6, 6)
    assert ds[0].sample_hash == good.sample_hash
    assert tree(p) == before
    with h5py.File(path, "r+"):
        pass


def test_repeated_readonly(p):
    ds = p.datasets.load(DS)
    paths = [path for path in p.context.paths.project_root.rglob("*") if path.is_file()]
    before = tree(p)
    gc.collect()
    def count():
        return sum(type(x) is DatasetSample for x in gc.get_objects())
    baseline = count()
    opened = h5py.h5f.get_obj_count()
    try:
        for path in paths:
            path.chmod(stat.S_IREAD)
        for _ in range(5):
            n = 0
            for sample in ds.iter_samples():
                assert (sample.sample_id, sample.sample_hash) == (ds.sample_ids[n], ds.sample_hashes[n])
                n += 1
                del sample
            assert n == len(ds)
            gc.collect()
            assert count() <= baseline and h5py.h5f.get_obj_count() <= opened
        with pytest.raises(LookupError):
            ds.load_sample("SMP-00000001")
        assert tree(p) == before
    finally:
        for path in paths:
            path.chmod(stat.S_IREAD | stat.S_IWRITE)
