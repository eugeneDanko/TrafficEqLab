"""Temporary projects only. No assumptions about the working registry."""

import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium import Project
from transport_equilibrium.core.hashing import file_sha256
from transport_equilibrium.publication_service import PublicationBusy
from transport_equilibrium.registry import migrations
from transport_equilibrium.registry.database import connection
from transport_equilibrium.storage import CorruptPackage, PublicationConflict, Storage, Stage, formats

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("networkx")
from transport_equilibrium.generation import GraphSpec, BprSpec, generate_graph, generate_bpr
from transport_equilibrium.generation.demand import DemandSpec, generate_demand
from transport_equilibrium.generation.series import GraphGroup, DemandGroup, GenerationRecipe, blocks
from transport_equilibrium.equilibrium import solve


@pytest.fixture
def root():
    with TemporaryDirectory() as temp:
        path = Path(temp).resolve() / "Серия"
        cfg = Path("configs/project/default.json")
        (path / cfg).parent.mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[2] / cfg, path / cfg)
        yield path


@pytest.fixture
def project(root):
    p = Project.open(root)
    p.registry.initialize(project_name="series")
    return p


@pytest.fixture
def recipe():
    return GenerationRecipe(
        (GraphGroup(GraphSpec("grid", rows=2, cols=3)),),
        (BprSpec(),),
        (DemandGroup(DemandSpec("uniform", 200, active_pairs=2), evening_q=400),),
        seed=2**64 - 1,
        block_size=3,
    )


def query(p, sql):
    with connection(p.registry.path, mode="ro") as db:
        return db.execute(sql).fetchall()


def test_preview(root, recipe):
    api = Project.open(root).generation
    before = list(root.rglob("*"))
    group = replace(recipe.graphs[0], count=2)
    result = api.preview(
        replace(recipe, graphs=(group,), profiles=recipe.profiles * 2, demands=recipe.demands * 2)
    )
    assert result.requested == 16 and result.jobs == 2 and result.deficit == 14 and result.duplicates > 0
    assert result.estimated_bytes > 0
    for changes in (
        dict(seed=True),
        dict(block_size=0),
        dict(max_attempts=0),
        dict(max_jobs=1),
        dict(profiles=()),
        dict(profiles=(BprSpec("bottleneck", bottleneck_edges=(200,)),)),
        dict(demands=(DemandGroup(DemandSpec("uniform", 123, active_pairs=40)),)),
    ):
        with pytest.raises(ValueError):
            api.preview(replace(recipe, **changes))
    assert list(root.rglob("*")) == before


def test_upgrade_preview_reuse(root, recipe, monkeypatch):
    p = Project.open(root)
    scripts = migrations.load_scripts()
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "load_scripts", lambda: scripts[:5])
        uid = p.registry.initialize(project_name="v5").project_id
        g = generate_graph(recipe.graphs[0].spec, seed=recipe.seed)
        gid = p.generation.publish_graph(g, request_key="g").object_id
        nid = p.generation.publish_network(
            gid, generate_bpr(g, BprSpec(), seed=recipe.seed), request_key="n"
        ).object_id
    assert p.registry.migrations.apply().current_version == 14 and p.project_id == uid
    api = p.generation
    existing = replace(recipe, graphs=(GraphGroup(str(gid), networks=(str(nid),)),), profiles=())
    direct = replace(existing, graphs=(GraphGroup(str(nid)),))
    before = file_sha256(p.registry.path)
    assert api.preview(existing).jobs == api.preview(direct).jobs == 2
    with pytest.raises(ValueError):
        api.preview(
            replace(existing, graphs=(GraphGroup(GraphSpec("grid", rows=2, cols=2), networks=(str(nid),)),))
        )
    assert file_sha256(p.registry.path) == before
    run = api.start(existing, request_key="v5")
    assert run == api.start(existing, request_key="v5")
    with pytest.raises(PublicationConflict):
        api.start(direct, request_key="v5")
    assert api.resume(run.run_id).published == 2
    assert api.resume(api.start(recipe, request_key="new").run_id).published == 2
    assert query(p, "SELECT count(*) FROM bpr_profiles") == [(1,)]
    assert query(p, "SELECT local_number FROM block_plans ORDER BY local_number") == [(1,), (2,)]
    assert p.registry.check().ok
    path = next(root.rglob("bpr.npz"))
    path.write_bytes(b"broken")
    before = file_sha256(p.registry.path)
    with pytest.raises(CorruptPackage):
        api.preview(direct)
    assert file_sha256(p.registry.path) == before
    assert query(p, "SELECT DISTINCT status FROM objects") == [("available",)]


def test_control_series(project):
    api = project.generation
    recipe = GenerationRecipe(
        tuple(
            GraphGroup(s)
            for s in (
                GraphSpec("grid", rows=3, cols=4),
                GraphSpec("radial", rings=2, spokes=5),
                GraphSpec("clustered", cluster_sizes=(4, 5, 4)),
            )
        ),
        (BprSpec(), BprSpec("bottleneck", bottleneck_edges=(0,))),
        tuple(
            DemandGroup(DemandSpec(pattern, q, active_fraction=0.25))
            for pattern in ("uniform", "to_center")
            for q in (2000, 8000)
        ),
        seed=42,
        block_size=3,
    )
    run = api.start(recipe, request_key="control")
    first = api.resume(run.run_id)
    print(first.statuses, first.failures, len(first.attempts))
    assert first.published == 23 and first.failures == {"iteration_limit": 1}
    (bad,) = [j for j in first.jobs if j["status"] == "failed"]
    print(bad)
    assert api.resume(run.run_id) == first
    with pytest.raises(ValueError):
        api.retry_failed(run.run_id, max_iterations=1000)
    api.retry_failed(run.run_id, max_iterations=3000)
    last = api.resume(run.run_id)
    print(last.statuses, len(last.attempts), last.unique_hashes)
    assert last.published == last.unique_hashes == 24 and len(last.attempts) == 25 and last.retries == 1
    assert set(first.sample_ids) < set(last.sample_ids)
    assert api.resume(run.run_id) == last
    for field in ("relative_gap", "iterations", "max_load"):
        print(field, min(j[field] for j in last.jobs), max(j[field] for j in last.jobs))
    assert project.registry.check().ok
    assert len({j["demand_id"] for j in last.jobs}) == 12
    i = 0
    for group in recipe.graphs:
        graph = generate_graph(group.spec, seed=42)
        for scenario in recipe.demands:
            demand = generate_demand(graph, scenario.spec, seed=42)
            for spec in recipe.profiles:
                j = last.jobs[i]
                settings = (
                    replace(recipe.settings, max_iterations=3000) if j["attempt"] == 2 else recipe.settings
                )
                r = solve(graph, generate_bpr(graph, spec, seed=42), demand, settings=settings)
                assert r.accepted
                for field in ("problem_hash", "solution_hash", "sample_hash", "computation_key"):
                    assert j[field] == getattr(r, field)
                if j["attempt"] == 2:
                    assert j["iterations"] == 1192 and j["problem_hash"] == bad["problem_hash"]
                    assert bad["iterations"] == 1000 and j["demand_id"] == bad["demand_id"]
                i += 1


def test_pair_and_addressed_read(project, recipe, monkeypatch):
    api = project.generation
    recipe = replace(recipe, profiles=(BprSpec(), BprSpec(capacity=1600)))
    rid = api.start(recipe, request_key="pair").run_id
    a = api.resume(rid, max_jobs=2)
    assert a.statuses == {"validated": 2, "pending": 2}
    assert not query(project, "SELECT 1 FROM id_reservations WHERE object_type='SMP'")
    a = api.resume(rid)
    assert len({j["pair_id"] for j in a.jobs}) == 1 and a.jobs[0]["pair_id"]
    assert a.published == a.unique_hashes == 4
    monkeypatch.setattr(formats, "read_hdf5", lambda *a, **kw: pytest.fail("whole block"))
    x, y, z, t = map(api.load_sample, a.sample_ids)
    assert x.demand_id == y.demand_id and z.demand_id == t.demand_id
    assert x.network_id == z.network_id != y.network_id
    np.testing.assert_allclose(x.demand.T * 2, z.demand)
    assert np.array_equal(x.demand, y.demand)
    assert x.sample_hash == a.jobs[0]["sample_hash"]


@pytest.mark.parametrize("where", ["writer", "placed", "register"])
def test_crash_block(project, recipe, monkeypatch, where):
    api = project.generation
    rid = api.start(recipe, request_key="run").run_id
    api.resume(rid, max_jobs=1)

    def crash(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("interruption")

    target, name = {
        "writer": (Stage, "write"),
        "placed": (Storage, "publish"),
        "register": (blocks, "_register"),
    }[where]
    original = getattr(target, name)
    with monkeypatch.context() as patch:
        patch.setattr(target, name, crash)
        with pytest.raises(RuntimeError, match="interruption"):
            api.resume(rid)
    assert query(project, "SELECT phase FROM publications WHERE object_type='BLK'") == [
        (dict(writer="Writing", placed="Prepared", register="Published")[where],)
    ]
    assert query(project, "SELECT status FROM id_reservations WHERE object_type='SMP'") == [("reserved",)]
    for table in ("sample_blocks", "samples"):
        assert not query(project, "SELECT * FROM " + table)
    assert not query(project, "SELECT 1 FROM objects WHERE object_type='BLK'")
    assert not query(
        project, "SELECT 1 FROM files JOIN publications USING(publication_id) WHERE object_type='BLK'"
    )
    assert project.registry.check().ok
    assert api.resume(rid).published == 2
    assert api.resume(rid).published == 2 and project.registry.check().ok
    assert query(project, "SELECT status FROM id_reservations WHERE object_type='SMP'") == [("committed",)]
    assert query(project, "SELECT count(*) FROM solver_attempts") == [(2,)]


@pytest.mark.parametrize("target", ["plan.json", "*.npy", "*.npz", "*.h5", "block*.manifest.json"])
def test_corrupt(root, project, recipe, target):
    api = project.generation
    rid = api.start(recipe, request_key="bad").run_id
    a = api.resume(rid, max_jobs=1)
    workdir = project.storage.workspace("generation", str(rid)).path
    if target in ("*.h5", "block*.manifest.json"):
        a = api.resume(rid)
        path = next(root.rglob(target))
        if target == "*.h5":
            with h5py.File(path, "r+") as h:
                h["equilibrium_flow"][0, 0] += 1
            assert api.load_sample(a.sample_ids[1]).row_index == 1
        else:
            path.write_bytes(b"{}")
        with pytest.raises(CorruptPackage):
            api.load_sample(a.sample_ids[0])
        if target == "*.h5":
            # Registry metadata is still readable until full verification.
            records = list(api.iter_samples(run_ids=[rid]))
            assert len(records) == 2
            with pytest.raises(CorruptPackage):
                project.publications.get(records[1].block_id, verify="full")
    else:
        path = next(workdir.rglob(target))
        if target == "*.npy":
            np.save(path, np.zeros((6, 6)))
        elif target == "*.npz":
            path.write_bytes(b"bad")
        else:
            path.write_bytes(b"{}")
    from transport_equilibrium.registry.exceptions import ObjectUnavailableError

    with pytest.raises((CorruptPackage, ObjectUnavailableError)):
        api.resume(rid)
    assert api.audit(rid) == a


def test_concurrent_runs(project, recipe):
    api = project.generation
    ids = [api.start(recipe, request_key=str(i)).run_id for i in range(2)]
    for rid in ids:
        api.resume(rid, max_jobs=1)
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(api.resume, ids)
    assert a.published == b.published == 2 and set(a.sample_ids).isdisjoint(b.sample_ids)
    assert query(project, "SELECT local_number FROM block_plans ORDER BY local_number") == [(1,), (2,)]
    assert project.registry.check().ok


def test_process_death_and_move(project, root, recipe):
    api = project.generation
    rid = api.start(recipe, request_key="kill").run_id
    base = f"""
from transport_equilibrium import Project
from transport_equilibrium.generation.series import work
from pathlib import Path
api=Project.open(Path.cwd()).generation
rid='{rid}'
"""
    code = (
        base
        + """
def freeze(*args,**kwargs):
    print("solving",flush=True)
    input()
work.solve=freeze
api.resume(rid)
"""
    )
    with subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", code],
        cwd=root,
        text=True,
        stdout=subprocess.PIPE,
        stdin=subprocess.PIPE,
    ) as child:
        try:
            assert child.stdout.readline().strip() == "solving"
            with pytest.raises(PublicationBusy):
                api.resume(rid)
            assert api.audit(rid).statuses["running"] == 1
        finally:
            child.kill()
            child.wait(timeout=20)
    moved = shutil.copytree(root, root.with_name("Moved"))
    code = (
        base
        + """
a=api.resume(rid)
assert a.published==2 and len(a.attempts)==2
assert api.load_sample(a.sample_ids[0]).sample_hash==a.jobs[0]["sample_hash"]
"""
    )
    subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=moved, check=True, timeout=60)
    assert Project.open(moved).registry.check().ok
    assert api.audit(rid).statuses["running"] == 1


def test_separate_groups_share_demand(project, recipe):
    api = project.generation
    g = recipe.graphs[0]
    recipe = replace(recipe, graphs=(g, replace(g, profiles=(BprSpec(capacity=800),))))
    rid = api.start(recipe, request_key="groups").run_id
    audit = api.resume(rid)
    assert audit.published == 4 and len({j["demand_id"] for j in audit.jobs}) == 2
    assert len({j["pair_id"] for j in audit.jobs}) == 1
    assert project.registry.check().ok


def test_solved_checkpoint(project, recipe, monkeypatch):
    from transport_equilibrium.generation.series import work

    api = project.generation
    rid = api.start(recipe, request_key="stop").run_id

    def crash(*args, **kw):
        raise RuntimeError("before validation")

    with monkeypatch.context() as patch:
        patch.setattr(work, "validate_solution", crash)
        with pytest.raises(RuntimeError, match="before validation"):
            api.resume(rid)
    assert api.audit(rid).statuses == {"solved": 1, "pending": 1}
    monkeypatch.setattr(work, "solve", lambda *a, **kw: pytest.fail("double calculation"))
    progress = api.resume(rid, max_jobs=1)
    assert progress.statuses == {"validated": 1, "pending": 1} and len(progress.attempts) == 1


def test_attempt_limit_and_zero(project, recipe):
    api = project.generation
    recipe = replace(
        recipe,
        graphs=(GraphGroup(GraphSpec("grid", rows=3, cols=4)),),
        seed=42,
        demands=(
            DemandGroup(DemandSpec("uniform", 8000, active_fraction=0.25)),
            DemandGroup(DemandSpec("uniform", 0, active_pairs=0)),
        ),
        settings=replace(recipe.settings, max_iterations=0),
        max_attempts=1,
    )
    rid = api.start(recipe, request_key="zero").run_id
    a = api.resume(rid)
    assert a.failures == {"iteration_limit": 1} and a.published == 1
    assert api.retry_failed(rid, max_iterations=500) == a
    (row,) = api.iter_samples(run_ids=[rid])
    assert row.q == 0 and row.relative_gap == 0 and row.max_load == 0
    sample = api.load_sample(row.sample_id)
    assert sample.diagnostics["reason"] == "zero_demand"
    assert not sample.demand.any() and not sample.equilibrium_flow.any()
    assert project.registry.check().ok
