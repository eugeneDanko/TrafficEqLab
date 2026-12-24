"""Sparse partitions use only requested DS positions and existing block readers."""

from dataclasses import replace
from collections import Counter
import shutil

import pytest

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("networkx")

from test_split_package import prepared_split, case, tree
from test_dataset_publication import change
from transport_equilibrium import Project
from transport_equilibrium.datasets import reader
from transport_equilibrium.registry.exceptions import ObjectNotFoundError, ObjectUnavailableError
from transport_equilibrium.splitting import DatasetView, Split
from transport_equilibrium.storage import CorruptPackage


def publish(case):
    p,v,a = case
    return p.splits.publish(v,audit=a,request_key="view")


def test_sparse_metadata_and_transfer(case, tmp_path, monkeypatch):
    p,v,a = case
    r = publish(case)
    with pytest.raises(ObjectNotFoundError):
        p.splits.load("SPL-0099")
    new = Project.open(shutil.copytree(p.context.paths.project_root,tmp_path/"moved"))
    for folder in (new.context.paths.project_root/"data").iterdir():
        if folder.name not in ("splits","datasets"):
            folder.rename(tmp_path/folder.name)
    before = tree(new)
    monkeypatch.setattr(h5py.h5f,"open",lambda *a,**kw:pytest.fail("physical access"))
    s = new.splits.load(r.split_id)
    assert isinstance(s,Split) and s.audit == a and s.preview == v
    assert s.registration == replace(r,reused=True)
    ids = new.datasets.load(v.dataset_id).sample_ids
    assert len(s) == 12 and len(s.train) == 6 and len(s.val) == len(s.test) == 3
    for view in (s.train,s.val,s.test):
        assert isinstance(view,DatasetView)
        assert tuple(ids[i] for i in view.positions) == view.sample_ids
        assert tuple(m.sample_id for m in view.iter_metadata(batch_size=2)) == view.sample_ids
        with pytest.raises(AttributeError):
            view.partition = "test"
    assert any(b-a>1 for a,b in zip(s.train.positions,s.train.positions[1:]))
    with pytest.raises(LookupError):
        s.train.load_sample(s.val.sample_ids[0])
    with pytest.raises(TypeError):
        s.train[True]
    with pytest.raises(IndexError):
        s.val[3]
    for f in (s.val.iter_metadata,s.val.iter_batches):
        with pytest.raises(ValueError):
            f(batch_size=0)
        with pytest.raises(TypeError):
            f(batch_size=True)
    assert tree(new) == before


def test_lazy_batches(case, monkeypatch):
    p,v,a = case
    s = p.splits.load(publish(case).split_id)
    before = tree(p)
    called, blocks = [], Counter()
    read, block = reader.read_positions, reader._read_block

    def track(ds, positions):
        called.append(tuple(positions))
        return read(ds,positions)

    def visit(ds, api, net, members, *args):
        blocks[members[0].metadata.block_id] += 1
        return block(ds, api, net, members,*args)

    monkeypatch.setattr(reader,"read_positions",track)
    monkeypatch.setattr(reader,"_read_block",visit)
    it = s.train.iter_batches(batch_size=4)
    assert not called
    batch = next(it)
    assert len(batch) == 4 and called == [s.train.positions[:4]]
    assert max(blocks.values()) == 1
    assert len(next(it)) == 2
    it.close()
    blocks.clear()
    rows, = s.train.iter_batches(batch_size=2**31-1)
    assert len(blocks) < len(rows) and max(blocks.values()) == 1
    for x in rows:
        for y in rows:
            if x.graph_id == y.graph_id:
                assert x.network.graph is y.network.graph
            if x.network_id == y.network_id:
                assert x.network is y.network
    direct = p.datasets.load(v.dataset_id)[s.train.positions[-1]]
    last = s.train[-1]
    assert np.array_equal(last.network.graph.edge_id,direct.network.graph.edge_id)
    assert np.array_equal(last.equilibrium_flow,direct.equilibrium_flow)
    assert s.train.load_sample(str(last.sample_id)).sample_id == last.sample_id
    it = s.test.iter_samples()
    assert next(it).sample_id == s.test.sample_ids[0]
    it.close()
    assert tree(p) == before


def test_change_during_read(case):
    p,v,a = case
    s = p.splits.load(publish(case).split_id)
    it = s.val.iter_metadata(batch_size=1)
    next(it)
    change(p, "UPDATE split_members SET position=100 WHERE partition='val' AND position=1")
    with pytest.raises(CorruptPackage):
        next(it)
    with pytest.raises(CorruptPackage):
        p.splits.load(s.split_id)
    with pytest.raises(CorruptPackage):
        s.val[1]
    change(p,"UPDATE objects SET status='missing',status_reason='test' WHERE object_type='SPL'")
    with pytest.raises(ObjectUnavailableError):
        s.test[0]


def test_reject_extra(case):
    p,_,_ = case
    r = publish(case)
    extra = p.storage.resolve("data","splits/SPL-0001/audit.png")
    extra.write_bytes(b"foreign")
    before = tree(p)
    with pytest.raises(CorruptPackage):
        p.splits.load(r.split_id)
    assert tree(p) == before
