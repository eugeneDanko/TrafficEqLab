"""Streaming catalog checks use fresh, disposable registries only."""

import shutil
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium import Project
from transport_equilibrium.core.exceptions import IdentifierError
from transport_equilibrium.registry.repositories import runs
from transport_equilibrium.storage import CorruptPackage

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("networkx")
from transport_equilibrium.generation import GraphSpec, BprSpec
from transport_equilibrium.generation.demand import DemandSpec
from transport_equilibrium.generation.series import GraphGroup, DemandGroup, GenerationRecipe, SampleRecord


@pytest.fixture
def api():
    with TemporaryDirectory() as temp:
        path = Path(temp).resolve()
        cfg = Path("configs/project/default.json")
        (path / cfg).parent.mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[2] / cfg, path / cfg)
        project = Project.open(path)
        project.registry.initialize(project_name="catalog")
        yield project.generation


def start(api, key):
    recipe = GenerationRecipe(
        (GraphGroup(GraphSpec("grid", rows=2, cols=3)),), (BprSpec(),),
        (DemandGroup(DemandSpec("uniform", 200, active_pairs=2), evening_q=400),),
        seed=42, block_size=3,
    )
    return api.start(recipe, request_key=key).run_id


def test_catalog(api):
    first, second = start(api, "first"), start(api, "second")
    assert not list(api.iter_samples(run_ids=[first, second]))
    assert api.resume(first, max_jobs=1).statuses == {"validated": 1, "pending": 1}
    assert not list(api.iter_samples(run_ids=[first]))
    b, a = api.resume(second), api.resume(first)
    records = list(api.iter_samples(run_ids=[first, second]))
    for size in (1, 2, 100):
        assert records == list(api.iter_samples(run_ids=[second, str(first), first], batch_size=size))
    assert tuple(r.sample_id for r in records) == a.sample_ids + b.sample_ids
    assert len({r.problem_hash for r in records}) == 2 and len(records) == 4
    for r, job in zip(records, a.jobs + b.jobs, strict=True):
        assert isinstance(r, SampleRecord)
        sample = api.load_sample(r.sample_id)
        net = api.load_network(r.network_id)
        assert r.run_id == sample.run_id and r.network_id == sample.network_id
        assert r.row_index == sample.row_index and r.block_id == sample.block_id
        assert r.demand_id == sample.demand_id and r.sample_hash == sample.sample_hash
        assert r.topology_hash == net.graph.topology_hash and r.network_hash == net.network_hash
        for field in fields(r):
            if field.name in job:
                value = getattr(r, field.name)
                assert (str(value) if field.name.endswith("_id") else value) == job[field.name]
    assert records[0].pair_id == records[1].pair_id and records[0].pair_id is not None
    am, pm = map(api.load_sample, a.sample_ids)
    assert am.demand.shape == pm.demand.shape == (6, 6)
    assert am.equilibrium_flow.shape == pm.equilibrium_flow.shape == (14,)
    np.testing.assert_allclose(am.demand.T * 2, pm.demand)
    for s, q in ((am, 200), (pm, 400)):
        assert s.demand.sum() == pytest.approx(q)
        g = api.load_network(s.network_id).graph
        x = s.equilibrium_flow
        np.testing.assert_allclose(np.bincount(g.tail, x) - np.bincount(g.head, x),
                                   s.demand.sum(1) - s.demand.sum(0), atol=1e-9)
    assert not list(api.iter_samples(run_ids=[]))
    with pytest.raises(LookupError):
        next(api.iter_samples(run_ids=[first, "RUN-999999"]))
    for invalid in ("G-0001", True):
        with pytest.raises(IdentifierError):
            list(api.iter_samples(run_ids=[invalid]))
    for size in (True, 0, -1, 1.5):
        with pytest.raises((ValueError, TypeError)):
            list(api.iter_samples(run_ids=[first], batch_size=size))


def test_batches_and_cleanup(api, monkeypatch):
    rid = start(api, "test")
    api.resume(rid)
    calls, batches, handles = [], [], []
    original = runs.catalog_session

    class Cursor:
        def __init__(self, cur):
            self.cur = cur

        def execute(self, query, params):
            self.cur.row_factory = self.row_factory
            return self.cur.execute(query, params)

        def fetchmany(self, size):
            batch = self.cur.fetchmany(size)
            batches.append((size, len(batch)))
            return batch

        def close(self):
            self.cur.close()

    class Database:
        def __init__(self, db):
            self.db = db

        def cursor(self):
            return Cursor(self.db.cursor())

        def execute(self, *args):
            return self.db.execute(*args)

    @contextmanager
    def track(project, write=False):
        assert not write
        with original(project) as (db, uid):
            assert db.in_transaction and db.mode == "ro"
            db.set_trace_callback(calls.append)
            handles.append(db)
            yield Database(db), uid

    def unused(*args, **kwargs):
        pytest.fail("Unexpected data read")

    monkeypatch.setattr(runs, "catalog_session", track)
    for name in ("load_sample", "load_network", "audit", "load_graph"):
        monkeypatch.setattr(type(api), name, unused)
    monkeypatch.setattr(np, "load", unused)
    monkeypatch.setattr(h5py, "File", unused)
    with closing(api.iter_samples(run_ids=[rid], batch_size=1)) as it:
        next(it)
        assert batches == [(1, 1)]
    with pytest.raises(sqlite3.ProgrammingError):
        handles[-1].execute("SELECT 1")
    batches.clear()
    calls.clear()
    assert len(list(api.iter_samples(run_ids=[rid], batch_size=1))) == 2
    assert batches == [(1, 1), (1, 1), (1, 0)]
    assert len([q for q in calls if "FROM solver_jobs" in q]) == 1
    assert len([q for q in calls if "SELECT * FROM generation_runs" in q]) == 1
    with pytest.raises(LookupError):
        list(api.iter_samples(run_ids=["RUN-999999"]))
    for db in handles:
        with pytest.raises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")


@pytest.mark.parametrize("damage", [
    "UPDATE solver_jobs SET dem_number=3 WHERE job_number=1",
    "UPDATE samples SET block_pk=(SELECT max(block_pk) FROM samples) WHERE sample_number=1",
    "UPDATE block_plans SET net_pk=999 WHERE plan_id=1",
    "UPDATE objects SET status='missing',status_reason='test' WHERE object_type='NET'",
    "DELETE FROM samples WHERE sample_number=1",
    "UPDATE demands SET pair_number=2 WHERE dem_number=1",
    "UPDATE solver_jobs SET plan_id=2 WHERE job_number=1",
])
def test_bad_links(api, damage):
    first = start(api, "one")
    api.resume(first)
    api.resume(start(api, "two"))
    with closing(sqlite3.connect(api.project.registry.path)) as db:
        db.execute("PRAGMA foreign_keys=OFF")
        # Free the foreign unique slot before injecting the cross-RUN reference.
        if "SET dem_number" in damage:
            db.execute("UPDATE solver_jobs SET dem_number=999 WHERE job_number=3")
        if "SET block_pk" in damage:
            db.execute("UPDATE samples SET row_index=999 WHERE sample_number=3")
        if "SET pair_number" in damage:
            db.execute("UPDATE demands SET pair_number=NULL WHERE dem_number=3")
        if "SET plan_id" in damage:
            db.execute("UPDATE solver_jobs SET row_index=999 WHERE job_number=3")
        assert db.execute(damage).rowcount
        db.commit()
    with pytest.raises(CorruptPackage):
        list(api.iter_samples(run_ids=[first]))
    with closing(sqlite3.connect(api.project.registry.path, timeout=0)) as db:
        db.execute("BEGIN EXCLUSIVE")
