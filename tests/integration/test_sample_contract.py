"""Reopen the control series in an isolated interpreter and check published labels."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("networkx")
from transport_equilibrium import Project
from transport_equilibrium.core.hashing import file_sha256
from transport_equilibrium.equilibrium import SolverSettings, solve, validate_solution
from transport_equilibrium.equilibrium.model import check_inputs, hashes
from transport_equilibrium.equilibrium.validation import _costs
from transport_equilibrium.generation import GraphSpec, BprSpec, generate_graph, generate_bpr
from transport_equilibrium.generation.demand import demand_from_matrix
from transport_equilibrium.generation.notebook import build_recipe


def _verify(api, row, job, attempt):
    s = api.load_sample(row.sample_id)
    net = api.load_network(row.network_id)
    g, b = net.graph, net.profile
    assert (s.sample_id, s.network_id, s.run_id, s.block_id, s.row_index, s.demand_id) == (
        row.sample_id, row.network_id, row.run_id, row.block_id, row.row_index, row.demand_id)
    assert (net.graph_id, net.bpr_id, net.network_hash) == (row.graph_id, row.bpr_id, row.network_hash)
    assert (g.graph_hash, g.topology_hash) == (row.graph_hash, row.topology_hash)
    assert s.sample_hash == row.sample_hash == job["sample_hash"]
    assert s.metadata["demand_hash"] == row.demand_hash and s.metadata["graph_hash"] == g.graph_hash
    assert str(row.job_id) == attempt["job_id"] == job["job_id"]
    assert attempt["state"] == "validated" and job["status"] == "published"
    assert s.diagnostics == attempt["diagnostics"]["result"]
    validation = attempt["diagnostics"]["validation"]
    assert not validation["issues"]
    assert validation["source_residual"] == pytest.approx(job["source_residual"], abs=1e-9)
    cfg = SolverSettings(**attempt["settings"])
    d, x = s.demand, s.equilibrium_flow
    n, e = len(g.node_id), len(g.edge_id)
    for arr, size in ((g.node_id, n), (g.edge_id, e), (g.tail, e), (g.head, e), (b.edge_id, e)):
        assert arr.dtype == np.dtype("<i8") and arr.shape == (size,)
    assert np.array_equal(g.node_id, np.arange(n)) and np.array_equal(g.edge_id, np.arange(e))
    assert np.array_equal(g.edge_id, b.edge_id)
    assert np.array_equal(g.tail[::2], g.head[1::2]) and np.array_equal(g.head[::2], g.tail[1::2])
    for arr, shape in ((g.x, (n,)), (g.y, (n,)), (d, (n, n)), (x, (e,)),
                       *((v, (e,)) for v in (b.capacity, b.free_time, b.alpha, b.beta))):
        assert arr.shape == shape and arr.dtype == np.dtype("<f8") and np.isfinite(arr).all()
    assert (d >= 0).all() and (x >= 0).all() and (b.capacity > 0).all()
    assert d.sum() == pytest.approx(row.q)
    demand = demand_from_matrix(g, d)
    check_inputs(g, b, demand)
    assert demand.demand_hash == row.demand_hash
    assert hashes(b, demand, x, cfg) == (row.problem_hash, row.solution_hash, row.sample_hash,
                                         job["computation_key"])
    # One hour: outgoing minus incoming vehicles against the directed OD totals.
    residual = np.bincount(g.tail, x) - np.bincount(g.head, x) - (d.sum(1) - d.sum(0))
    assert max(abs(residual)) <= cfg.balance_atol + cfg.balance_rtol * d.sum()
    assert max(abs(residual)) == pytest.approx(job["balance_residual"], abs=1e-8)
    costs = _costs(g, b, demand, x)
    for name, value in costs.items():
        assert value == pytest.approx(job[name], rel=1e-12, abs=1e-12)
    assert row.relative_gap == job["relative_gap"] and row.max_load == job["max_load"]
    eps = 64 * np.finfo(float).eps * n
    assert -eps <= costs["relative_gap"] <= cfg.relative_gap + eps
    assert job["iterations"] <= cfg.max_iterations
    assert job["reason"] == ("converged" if row.q else "zero_demand")
    if not row.q:
        assert not x.any() and costs["relative_gap"] == 0
    return d.tolist(), x.tolist()


def _read(root, rid):
    project = Project.open(root)
    api = project.generation
    before = {p: file_sha256(p) for p in (root / "data").rglob("*") if p.is_file()}
    assert project.registry.check().ok
    a = api.audit(rid)
    rows = list(api.iter_samples(run_ids=[rid], batch_size=2))
    assert tuple(r.sample_id for r in rows) == a.sample_ids
    for block in {r.block_id for r in rows}:
        project.publications.get(block, verify="full")
    attempts = {(v["job_id"], v["attempt"]): v for v in a.attempts}
    results = []
    for row, job in zip(rows, a.jobs, strict=True):
        arrays = _verify(api, row, job, attempts[job["job_id"], job["attempt"]])
        identity = [job[k] for k in ("family", "candidate", "group", "scenario", "pattern", "q",
                                     "regime", "side", "graph_hash", "demand_hash", "problem_hash",
                                     "solution_hash", "sample_hash", "status", "attempt", "iterations")]
        results.append((identity, arrays))
    assert before == {p: file_sha256(p) for p in (root / "data").rglob("*") if p.is_file()}
    return sorted(results)


def _child(root, rid, operation):
    out = subprocess.check_output(
        [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(root), str(rid), operation],
        cwd=root, text=True,
    )
    return json.loads(out)


def _trial(root, paused):
    cfg = Path("configs/project/default.json")
    (root / cfg).parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[2] / cfg, root / cfg)
    project = Project.open(root)
    api = project.generation
    recipe = build_recipe("control24", seed=42, block_size=3)
    files = set(root.rglob("*"))
    assert api.preview(recipe).jobs == 24 and set(root.rglob("*")) == files
    project.registry.initialize(project_name="contract")
    rid = api.start(recipe, request_key="control").run_id
    if paused:
        partial = api.resume(rid, max_jobs=7)
        assert len(partial.attempts) == 7
        assert _child(root, rid, "resume") == 23
        first = api.audit(rid)
    else:
        first = api.resume(rid)
    assert first.published == 23 and len(first.attempts) == 24
    assert first.failures == {"iteration_limit": 1}
    assert [r.sample_id for r in api.iter_samples(run_ids=[rid])] == list(first.sample_ids)
    api.retry_failed(rid, max_iterations=3000)
    final = api.resume(rid)
    assert final.unique_hashes == final.published == 24 and len(final.attempts) == 25
    assert all(a["settings"]["max_iterations"] == (3000 if a["attempt"] == 2 else 1000)
               for a in final.attempts)
    assert final.retries == 1 and set(first.sample_ids) < set(final.sample_ids)
    assert api.resume(rid) == final
    assert [len({j[k] for j in final.jobs}) for k in ("graph_id", "network_id", "demand_id")] == [3, 6, 12]
    assert len({a["settings"]["relative_gap"] for a in final.attempts}) == 1
    return _child(root, rid, "read")


def test_continuous_vs_reopened():
    with TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        direct = _trial(root / "direct", False)
        resumed = _trial(root / "resumed", True)
        assert len(direct) == len(resumed) == 24 and direct == resumed


def test_order_and_witness():
    g = generate_graph(GraphSpec("grid", rows=2, cols=2), seed=42)
    b = generate_bpr(g, BprSpec(), seed=42)
    assert g.tail.tolist() == [0, 1, 0, 2, 1, 3, 2, 3]
    assert g.head.tolist() == [1, 0, 2, 0, 3, 1, 3, 2]
    for q in (0, 2400, 4800):
        matrix = np.zeros((4, 4))
        matrix[0, 3] = q
        d = demand_from_matrix(g, matrix)
        result = solve(g, b, d)
        assert result.accepted and validate_solution(g, b, d, result).ok
        assert result.by_source.shape == (4, 8)
        np.testing.assert_allclose(result.flow, [q / 2, 0] * 4)
        if q == 4800:
            assert result.max_load > 1


if __name__ == "__main__":
    path, run, action = sys.argv[1:]
    if action == "resume":
        print(json.dumps(Project.open(Path(path)).generation.resume(run).published))
    else:
        print(json.dumps(_read(Path(path), run), allow_nan=False))
