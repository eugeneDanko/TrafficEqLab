"""Only disposable registries and generation outputs."""

import json
import shutil
import sqlite3
import subprocess
import sys
import tracemalloc
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium import Project
from transport_equilibrium.datasets import DatasetSpec, SampleFilter
from transport_equilibrium.registry.repositories import runs
from transport_equilibrium.storage import CorruptPackage

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("networkx")
from transport_equilibrium.generation import GraphSpec, BprSpec
from transport_equilibrium.generation.demand import DemandSpec
from transport_equilibrium.generation.notebook import build_recipe
from transport_equilibrium.generation.series import GraphGroup, DemandGroup, GenerationRecipe


@pytest.fixture
def project():
    with TemporaryDirectory() as temp:
        path = Path(temp).resolve()
        cfg = Path("configs/project/default.json")
        (path / cfg).parent.mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[2] / cfg, path / cfg)
        project = Project.open(path)
        project.registry.initialize(project_name="preview")
        yield project


def series(api, name):
    recipe = GenerationRecipe(
        (GraphGroup(GraphSpec("grid", rows=2, cols=3)),), (BprSpec(),),
        (DemandGroup(DemandSpec("uniform", 200, active_pairs=2), evening_q=400),),
        seed=42, block_size=3,
    )
    return api.start(recipe, request_key=name).run_id


def snapshot(project):
    with closing(sqlite3.connect(project.registry.path)) as db:
        tables = tuple(db.iterdump())
    root = project.registry.path.parents[1]
    return tables, {p: sha256(p.read_bytes()).digest() if p.is_file() else None for p in root.rglob("*")}


def test_control(project, monkeypatch):
    api = project.generation
    preview = project.datasets.preview
    rid = api.start(build_recipe("control24", seed=42, block_size=3), request_key="control").run_id
    spec = DatasetSpec("balanced", run_ids=[rid], selection="stratified", stratify_by="family",
                       quotas=dict(grid=8, radial=8, clustered=8), seed=42)
    assert api.resume(rid).published == 23
    before = preview(spec)
    assert before.quotas["radial"].available == 7 and before.quotas["radial"].deficit == 1
    assert before.selected_count == 23 and before.deficit == 1 and not before.can_publish
    api.retry_failed(rid, max_iterations=3000)
    assert api.resume(rid).published == 24
    after = preview(spec)
    stats = after.statistics
    assert after.can_publish and after.selected_count == stats.sample_count == 24
    assert before.selected_count == 23 and len(before.sample_ids) == 23
    assert (stats.unique_topologies, stats.unique_networks, stats.unique_demands,
            stats.unique_problems, stats.overloaded_count, stats.singletons) == (3, 6, 12, 24, 8, 24)
    assert after.project_id == project.project_id
    for filters, expected in [
        ({}, [8,8,8]), (dict(families=["grid"]), [8,0,0]), (dict(scenarios=["bottleneck"]), [4,4,4]),
        (dict(max_load_min=1, max_load_min_inclusive=False), [2,2,4]),
        (dict(scenarios=["bottleneck"], q_min=8000, q_max=8000), [2,2,2]),
        (dict(q_min=8000, q_max=8000), [4,4,4]), (dict(nodes_min=12, nodes_max=12), [8,0,0]),
        (dict(side=0), [0,0,0]),
    ]:
        out = preview(DatasetSpec("check", run_ids=[rid], filters=SampleFilter(**filters)))
        assert [out.statistics.families.get(k, 0) for k in ("grid", "radial", "clustered")] == expected
        assert out.selected_count == sum(expected)
    records = list(api.iter_samples(run_ids=[rid]))
    edges = {nid: len(api.load_network(nid).graph.edge_id) for nid in {r.network_id for r in records}}
    e = min(edges.values())
    subset = preview(DatasetSpec("E", run_ids=[rid], filters=SampleFilter(edges_min=e, edges_max=e)))
    assert set(subset.sample_ids) == {r.sample_id for r in records if edges[r.network_id] == e}
    explicit = DatasetSpec("explicit", sample_ids=list(reversed(after.sample_ids)), selection="random",
                           size=12, seed=42)
    root = project.registry.path.parents[1]
    result = preview(explicit)
    fresh = Project.open(root)
    assert fresh.datasets.preview(explicit, batch_size=2) == result
    assert fresh.datasets.preview(spec, batch_size=1) == after
    code = """
import json, sys
from transport_equilibrium import Project
from transport_equilibrium.datasets import DatasetSpec
spec = DatasetSpec("explicit", sample_ids=sys.argv[2:], selection="random", size=12, seed=42)
print(json.dumps(Project.open(sys.argv[1]).datasets.preview(spec, batch_size=1).to_dict(), allow_nan=False))
"""
    assert json.loads(subprocess.check_output(
        [sys.executable, "-I", "-B", "-c", code, str(root), *map(str, after.sample_ids)], cwd=root,
    )) == result.to_dict()

    baseline = snapshot(project)
    queries, handles, plans = [], [], []
    original = runs.catalog_session

    @contextmanager
    def track(project, write=False):
        assert not write
        with original(project) as (db, uid):
            assert db.mode == "ro" and db.in_transaction
            handles.append(db)
            db.set_trace_callback(queries.append)
            yield db, uid
            db.set_trace_callback(None)
            for q in queries:
                if "FROM solver_jobs j" in q or "FROM samples s" in q:
                    plans.extend(r[3] for r in db.execute("EXPLAIN QUERY PLAN " + q))

    def fail(*args, **kwargs):
        pytest.fail("Unexpected data access")

    monkeypatch.setattr(runs, "catalog_session", track)
    for name in ("load_network", "load_graph", "load_sample", "audit"):
        monkeypatch.setattr(type(api), name, fail)
    monkeypatch.setattr(np, "load", fail)
    monkeypatch.setattr(h5py, "File", fail)
    for source, expected in ((spec, after), (explicit, result)):
        queries.clear()
        plans.clear()
        handles.clear()
        tracemalloc.start()
        try:
            assert preview(source, batch_size=1) == expected
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        print(source.name, len(queries), peak, plans[:3])
        assert len(handles) == 1
        assert sum("FROM solver_jobs j" in q for q in queries) == 1
        assert sum("FROM samples s" in q for q in queries) == int(source is explicit)
        assert sum("SELECT * FROM generation_runs" in q for q in queries) == 1
        assert not any(p.startswith(("SCAN j ", "SCAN s ")) for p in plans)
        with pytest.raises(sqlite3.ProgrammingError):
            handles[0].execute("SELECT 1")
    assert snapshot(project) == baseline


def test_runs(project, monkeypatch):
    api = project.generation
    preview = project.datasets.preview
    a, b = series(api, "a"), series(api, "b")
    assert not preview(DatasetSpec("empty", run_ids=[a])).can_publish
    ids = api.resume(a).sample_ids + api.resume(b).sample_ids
    out = preview(DatasetSpec("both", run_ids=[b, a, str(a)]))
    assert out.repeated_input_count == 1 and out.source_count == 4 and out.unique_count == 2
    assert out.statistics.complete_pairs == 1 and out.statistics.singletons == 0
    assert out.sample_ids == tuple(sorted(ids[:2], key=lambda oid: oid.number))
    for size in (1, 2, 1000):
        assert preview(DatasetSpec("both", run_ids=[a, a, b]), batch_size=size) == out
    explicit = DatasetSpec("both", sample_ids=[*ids, str(ids[0])], deduplication="sample_id")
    all_four = preview(explicit)
    assert all_four.statistics.complete_pairs == 2 and all_four.selected_count == 4
    for side in (0, 1):
        half = preview(DatasetSpec("pair", sample_ids=ids, filters=SampleFilter(side=side)))
        assert half.statistics.incomplete_pairs == 1 and half.statistics.singletons == 0
    for size in (True, 0, 2**31, 0.5):
        with pytest.raises((TypeError, ValueError)):
            preview(explicit, batch_size=size)
    unknown = SampleFilter(nodes_min=1000)
    for kwargs in (dict(sample_ids=[*ids, "SMP-99999999"]), dict(run_ids=[a, "RUN-999999"])):
        with pytest.raises(LookupError):
            preview(DatasetSpec("missing", filters=unknown, **kwargs))
    handles = []
    original = runs.catalog_session

    @contextmanager
    def small_limit(project):
        with original(project) as (db, uid):
            db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 2)
            handles.append(db)
            yield db, uid

    monkeypatch.setattr(runs, "catalog_session", small_limit)
    assert preview(explicit) == all_four
    with closing(sqlite3.connect(project.registry.path)) as db:
        db.execute("UPDATE objects SET status='missing',status_reason='test' WHERE object_type='NET'")
        db.commit()
    with pytest.raises(CorruptPackage):
        preview(DatasetSpec("damaged", sample_ids=ids, filters=unknown))
    for db in handles:
        with pytest.raises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")


def test_dimensions(project):
    api = project.generation
    rid = series(api, "dimensions")
    ids = api.resume(rid).sample_ids
    with closing(sqlite3.connect(project.registry.path)) as db:
        for update in ("num_nodes=5", "num_edges=16",
                       "num_edges=32, metrics_json=json_set(metrics_json, '$.num_directed_edges',32,"
                       "'$.num_undirected_pairs',16)"):
            db.execute("UPDATE graphs SET " + update)
            db.commit()
            with pytest.raises(CorruptPackage, match="dimensions"):
                project.datasets.preview(DatasetSpec("bad", sample_ids=ids))
            db.execute("UPDATE graphs SET num_nodes=6, num_edges=14")
            db.commit()
