"""Batch access to disposable archives only."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import gc
import shutil
import stat

import pytest

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("networkx")

from test_dataset_publication import change, create
from test_dataset_access import tree
from test_dataset_samples import path_for, plain
from transport_equilibrium import Project
from transport_equilibrium.datasets import DatasetSample, DatasetSpec, reader
from transport_equilibrium.generation import BprSpec, GraphSpec, generate_graph
from transport_equilibrium.generation.demand import DemandSpec
from transport_equilibrium.generation.series import GenerationRecipe, GraphGroup, DemandGroup, blocks
from transport_equilibrium.generation.service import GenerationService
from transport_equilibrium.generation.topology import make_graph
from transport_equilibrium.registry.repositories import datasets as sql
from transport_equilibrium.storage import CorruptPackage, formats, integrity


def recipe(count, size):
    return GenerationRecipe(
        (GraphGroup(GraphSpec("grid", rows=3, cols=4)), GraphGroup(GraphSpec("grid", rows=4, cols=5))),
        (BprSpec(), BprSpec(t0=4.0)),
        tuple(DemandGroup(DemandSpec("uniform", 10+i, active_pairs=1)) for i in range(count)),
        seed=42, block_size=size)


def select_eight(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r.network_id, {}).setdefault(r.block_id, []).append(r.sample_id)
    first, second = list(groups.values())[:2]
    a, b = list(first.values())[:2]
    c = next(iter(second.values()))
    return a[:3] + b[:2] + c[:3]


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    root = tmp_path_factory.mktemp("batches")
    project = create(root)
    api = project.generation
    run = api.start(recipe(5, 3), request_key="first").run_id
    assert api.resume(run).published == 20
    rows = sorted(api.iter_samples(run_ids=[run]), key=lambda r:r.sample_id.number)
    ids = select_eight(rows)
    again = api.start(recipe(5, 3), request_key="second").run_id
    more = api.resume(again).sample_ids
    for name, members in (("eight", ids), ("mixed", [ids[0], ids[2], ids[-1], more[-2], more[-1]])):
        preview = project.datasets.preview(DatasetSpec(name, sample_ids=members, deduplication="sample_id"))
        project.datasets.publish(preview, request_key=name)
    return root


@pytest.fixture
def p(template, tmp_path):
    return Project.open(shutil.copytree(template, tmp_path / "copy"))


def test_eight(p, monkeypatch):
    ds = p.datasets.load("DS-0001")
    rows = tuple(ds.iter_metadata())
    assert sorted(Counter(r.block_id for r in rows).values()) == [2, 3, 3]
    counts = Counter()
    opened = []
    active = []
    session = sql.session
    file_open = h5py.h5f.open
    hash_file = integrity.file_sha256

    @contextmanager
    def track(project):
        counts["ro"] += 1
        with session(project) as state:
            active.append(1)
            try:
                yield state
            finally:
                active.pop()

    def opened_file(*args, **kwargs):
        assert not active and not any(f.valid for f in opened)
        handle = file_open(*args, **kwargs)
        opened.append(handle)
        return handle

    def digest(path, *args, **kwargs):
        assert not str(path).endswith(".h5")
        return hash_file(path, *args, **kwargs)

    def wrap(owner, key):
        original = getattr(owner, key)

        def counted(*args, **kwargs):
            assert not active
            counts[key] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, key, counted)

    monkeypatch.setattr(sql, "session", track)
    monkeypatch.setattr(h5py.h5f, "open", opened_file)
    monkeypatch.setattr(integrity, "file_sha256", digest)
    for name in ("_read_graph", "_read_network"):
        wrap(GenerationService, name)
    for name in ("checked_sample", "check_attributes"):
        wrap(blocks, name)
    for owner, name in ((formats, "check_hdf5"), (formats, "read_hdf5"),
                        (sql, "verify_index"), (sql, "block_members")):
        monkeypatch.setattr(owner, name, lambda *_a, **_kw: pytest.fail("unbounded access"))
    it = ds.iter_batches(batch_size=10**100)
    assert not counts and not opened
    batch = next(it)
    assert type(batch) is tuple and len(batch) == 8
    assert not active and len(opened) == 3 and not any(f.valid for f in opened)
    assert counts == Counter(ro=1, _read_graph=1, _read_network=2, checked_sample=8, check_attributes=3)
    for a in batch:
        for b in batch:
            assert a.network.graph is b.network.graph
            assert (a.network is b.network) == (a.network_id == b.network_id)
            assert (a.network.profile is b.network.profile) == (a.bpr_id == b.bpr_id)
        assert a.demand.shape == (12, 12) and a.equilibrium_flow.shape == (34,)
        assert not a.network.profile.capacity.flags.writeable
    with pytest.raises(ValueError):
        batch[0].network.graph.x.setflags(write=True)
    with pytest.raises(TypeError):
        batch[0].metadata["q"] = -1
    x = batch[0].network.graph.x.copy()
    x[0] += 1
    assert batch[1].network.graph.x[0] != x[0]
    assert [s.sample_id for s in batch] == [r.sample_id for r in rows]
    assert len(repr(batch[0])) < 180 and counts["ro"] == 1
    with pytest.raises(StopIteration):
        next(it)


def test_order(p):
    ds = p.datasets.load("DS-0002")
    batches = tuple(ds.iter_batches(batch_size=4))
    assert [len(b) for b in batches] == [4, 1]
    samples = sum(batches, ())
    assert len({s.run_id for s in samples}) == len({s.demand.shape for s in samples}) == 2
    for i, s in enumerate(samples):
        assert s.sample_id == ds.sample_ids[i] and s.sample_hash == ds.sample_hashes[i]
        single = ds[i]
        raw = p.generation.load_sample(s.sample_id)
        net = p.generation.load_network(s.network_id)
        for obj in (single, raw):
            for name in ("sample_id", "network_id", "run_id", "demand_id", "row_index", "block_id", "sample_hash"):
                assert getattr(obj, name) == getattr(s, name)
            assert plain(obj.diagnostics) == plain(s.diagnostics) and plain(obj.metadata) == plain(s.metadata)
            for name in ("demand", "equilibrium_flow"):
                np.testing.assert_array_equal(getattr(obj, name), getattr(s, name), strict=True)
        assert net.graph.graph_hash == s.network.graph.graph_hash and net.bpr_id == s.bpr_id
        for key in ("free_time", "capacity", "alpha", "beta", "edge_id"):
            np.testing.assert_array_equal(getattr(s.network.profile, key), getattr(net.profile, key))
    order = [4, 1, 3, 0, 2]
    assert [s.sample_id for s in reader.read_positions(ds, order)] == [ds.sample_ids[i] for i in order]


def test_distinct_geometry(tmp_path):
    p = create(tmp_path)
    api = p.generation
    g = generate_graph(GraphSpec("grid", rows=2, cols=3), seed=42)
    other = make_graph(g.spec, g.seed, g.candidate, g.attempt, g.node_id, g.edge_id, g.tail, g.head, g.x*2, g.y)
    groups = tuple(GraphGroup(str(api.publish_graph(obj, request_key=f"g{i}").object_id))
                   for i, obj in enumerate((g, other)))
    run = api.start(GenerationRecipe(groups, (BprSpec(),), (DemandGroup(DemandSpec(
        "uniform", 20, active_pairs=1)),), seed=42), request_key="run").run_id
    assert api.resume(run).published == 2
    preview = p.datasets.preview(DatasetSpec("both", run_ids=[run], deduplication="sample_id"))
    oid = p.datasets.publish(preview, request_key="ds").dataset_id
    a, b = next(p.datasets.load(oid).iter_batches())
    assert a.network.network_hash == b.network.network_hash
    assert a.network_id != b.network_id and a.network is not b.network
    assert a.network.graph is not b.network.graph and a.graph_id != b.graph_id
    assert a.network.graph.geometry_hash != b.network.graph.geometry_hash

@pytest.mark.parametrize("kind", ["binding", "duplicate", "missing"])
def test_late_member(p, monkeypatch, kind):
    ds = p.datasets.load("DS-0001")
    original = reader.selected

    def inconsistent(dataset, expected):
        records, evidence = original(dataset, expected)
        first, _, last = ds.sample_ids[:3]
        if kind == "missing":
            del records[last]
        elif kind == "duplicate":
            r = replace(records[last].record, row_index=records[first].row_index)
            records[last] = replace(records[last], record=r)
            evidence.records[last] = r
            evidence.jobs[last.number]["row_index"] = r.row_index
        else:
            evidence.jobs[last.number]["local_number"] += 1
        return records, evidence

    monkeypatch.setattr(reader, "selected", inconsistent)
    with pytest.raises(CorruptPackage) as exc:
        next(ds.iter_batches())
    assert str(ds.sample_ids[2]) in " ".join(exc.value.__notes__)


def test_later_job(p, monkeypatch):
    ds = p.datasets.load("DS-0001")
    last = ds.sample_ids[2]
    selected = sql.selected_jobs

    def altered(db, records):
        jobs = selected(db, records)
        jobs[last.number]["local_number"] += 1
        return jobs

    monkeypatch.setattr(sql, "selected_jobs", altered)
    with pytest.raises(CorruptPackage, match=str(last)):
        next(ds.iter_batches())


def test_unselected(p, monkeypatch):
    ds = p.datasets.load("DS-0002")
    records = tuple(ds.iter_metadata())
    assert records[0].block_id == records[1].block_id
    assert (records[0].row_index, records[1].row_index) == (0, 2)
    path = path_for(p, records[0].block_id)
    size = path.stat().st_size
    with h5py.File(path, "r+") as block:
        block["demand"][1, 0, 0] += 1
    assert path.stat().st_size == size
    selected = Counter()
    original = h5py.Dataset.__getitem__

    def row(dataset, key, *args, **kwargs):
        assert type(key) is int and key in (0, 2)
        selected[dataset.name, key] += 1
        return original(dataset, key, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(h5py.Dataset, "__getitem__", row)
        batch = next(ds.iter_batches(batch_size=2))
    assert tuple(s.sample_id for s in batch) == ds.sample_ids[:2]
    assert len(selected) == 72 and set(selected.values()) == {1}
    assert {name for name, i in selected if i == 0} == {name for name, i in selected if i == 2}
    with pytest.raises(CorruptPackage, match="SHA-256"):
        p.datasets.load("DS-0002", verify="full")


@pytest.mark.parametrize("change_kind", ["none", "member", "status", "hash"])
def test_boundary(p, monkeypatch, change_kind):
    ds = p.datasets.load("DS-0001")
    rows = tuple(ds.iter_metadata())
    assert rows[0].block_id == rows[1].block_id
    paths = []
    original = h5py.h5f.open

    def track(name, *args, **kwargs):
        paths.append(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(h5py.h5f, "open", track)
    it = ds.iter_batches(batch_size=1)
    first, = next(it)
    assert len(paths) == 1
    if change_kind == "none":
        second, = next(it)
        assert len(paths) == 2 and paths[0] == paths[1]
        assert first.network is not second.network
        return
    if change_kind == "member":
        change(p, "DELETE FROM dataset_members WHERE sample_number=?", rows[1].sample_id.number)
    elif change_kind == "status":
        change(p, "UPDATE objects SET status='missing',status_reason='test' WHERE object_type='BLK'")
    else:
        change(p, "UPDATE samples SET sample_hash=printf('%064d',0) WHERE sample_number=?", rows[1].sample_id.number)
    before = tree(p)
    with pytest.raises(CorruptPackage):
        next(it)
    assert len(paths) == 1 and tree(p) == before
    assert first.sample_hash == ds.sample_hashes[0]


@pytest.mark.parametrize("field", ["demand", "equilibrium_flow"])
def test_atomic_error(p, field):
    ds = p.datasets.load("DS-0001")
    it = ds.iter_batches(batch_size=3)
    first = next(it)
    r = tuple(ds.iter_metadata())[4]
    path = path_for(p, r.block_id)
    with h5py.File(path, "r+") as block:
        key = (r.row_index,) + (0,)*(block[field].ndim - 1)
        block[field][key] += 1
    before = tree(p)
    with pytest.raises(CorruptPackage, match="row hash") as exc:
        next(it)
    for key in (ds.dataset_id, r.sample_id, r.graph_id, r.network_id, r.block_id, "position 4", "row_index=1"):
        assert str(key) in " ".join(exc.value.__notes__)
    with pytest.raises(StopIteration):
        next(it)
    assert first[0].network and first[-1].sample_hash == ds.sample_hashes[2]
    assert tree(p) == before
    with h5py.File(path, "r+"):
        pass


def test_release(p):
    ds = p.datasets.load("DS-0001")

    def live():
        gc.collect()
        return sum(type(x) is DatasetSample for x in gc.get_objects())

    baseline = live()
    handles = h5py.h5f.get_obj_count()
    it = ds.iter_batches(batch_size=3)
    packet = next(it)
    assert live() == baseline + 3
    del packet
    assert live() == baseline
    for packet in it:
        break
    del packet
    assert live() == baseline
    it.close()
    paths = [f for f in p.context.paths.project_root.rglob("*") if f.is_file()]
    before = tree(p)
    try:
        for path in paths:
            path.chmod(stat.S_IREAD)
        for _ in range(5):
            n = 0
            for batch in ds.iter_batches(batch_size=3):
                assert tuple(s.sample_hash for s in batch) == ds.sample_hashes[n:n+len(batch)]
                n += len(batch)
                del batch
            assert n == len(ds) and live() == baseline
            assert h5py.h5f.get_obj_count() <= handles
        assert tree(p) == before
    finally:
        for path in paths:
            path.chmod(stat.S_IREAD | stat.S_IWRITE)
