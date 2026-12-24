"""Run directly with the project's notebook kernel. All writes below are temporary."""

import os
import json
import re
import shutil
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient

from transport_equilibrium import Project
from transport_equilibrium.registry.database import connection

ROOT = Path(__file__).resolve().parents[2]


def records(path):
    project = Project.open(path)
    assert project.registry.check().ok
    with connection(project.registry.path, mode="ro") as db:
        return {
            name: db.execute(f"SELECT * FROM {name} ORDER BY 1,2").fetchall()
            for name in (
                "id_counters",
                "id_reservations",
                "generation_runs",
                "objects",
                "publications",
                "files",
                "demands",
                "demand_pairs",
                "solver_jobs",
                "solver_attempts",
                "block_plans",
                "sample_blocks",
                "samples",
            )
        }


def execute(folder, index, dest, *, until=None, mode="demo", **overrides):
    path = next(folder.glob(f"{index:02d}_*.ipynb"))
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    config = next(c for c in nb.cells if "settings" in c.metadata.get("tags", []))
    for k, value in dict(MODE=mode, **overrides).items():
        config.source, n = re.subn(rf"^{k} = .*", lambda _: f"{k} = {value!r}", config.source, flags=re.M)
        assert n == 1, k
    if until:
        pos = next(i for i, c in enumerate(nb.cells) if until in c.metadata.get("tags", []))
        nb.cells = nb.cells[: pos + 1]
    # Abort in the kernel before any notebook code if the override is not inherited.
    nb.cells.insert(
        0,
        nbformat.v4.new_code_cell(
            f"import os,sys\nfrom pathlib import Path\nassert Path.cwd()==Path({str(folder)!r})\n"
            f"assert os.environ['TRANSPORT_EQ_DEMO_ROOT']=={str(dest)!r}\n"
            f"assert Path(sys.prefix)==Path({sys.prefix!r})"
        ),
    )
    env = dict(os.environ, TRANSPORT_EQ_DEMO_ROOT=str(dest), PYTHONDONTWRITEBYTECODE="1")
    start = time.perf_counter()
    NotebookClient(
        nb, timeout=180, kernel_name="transport-equilibrium", resources={"metadata": {"path": str(folder)}}
    ).execute(env=env)
    outputs = [o for c in nb.cells for o in c.get("outputs", ())]
    logs = "".join(o.get("text", "") for o in outputs)
    html = "".join(o.get("data", {}).get("text/html", "") for o in outputs)
    assert str(dest if mode == "demo" else folder.parents[1]) in logs
    print(
        path.stem,
        mode,
        until or "all",
        overrides,
        round(time.perf_counter() - start, 2),
        "s",
        len(html),
        "html",
        flush=True,
    )
    return logs, html


def signature(a):
    return [
        (
            j["family"],
            j["candidate"],
            j["scenario"],
            j["pattern"],
            j["q"],
            j["demand_hash"],
            j["problem_hash"],
            j["solution_hash"],
            j["sample_hash"],
            j["computation_key"],
        )
        for j in a.jobs
    ]


def check(temp):
    main = temp / "main"
    folder = main / "notebooks/01_generation"
    shutil.copytree(ROOT / "notebooks/01_generation", folder)
    template = ROOT / "tests/fixtures/generation/00_quickstart.ipynb"
    shutil.copyfile(template, folder / template.name)
    shutil.copyfile(ROOT / "pyproject.toml", main / "pyproject.toml")
    config = main / "configs/project/default.json"
    config.parent.mkdir(parents=True)
    config.write_text(
        json.dumps(
            {"schema_version": 1, "paths": {k: k for k in ("data", "artifacts", "logs", "cache", "registry")}}
        )
    )
    for index in range(6):
        dest = temp / f"demo{index}"
        if index == 0:
            execute(folder, 0, dest, until="example")
            assert not dest.exists()
        logs, html = execute(folder, index, dest)
        assert "<svg" in html
        before = records(dest)
        logs, html = execute(folder, index, dest)
        assert records(dest) == before
        if index in (0, 4, 5):
            assert len(before["samples"]) == 4 and "SMP-" in html
        if index == 3:
            assert len(before["demand_pairs"]) == 2 and len(before["samples"]) == 4

    shared = temp / "demo0"
    original = records(shared)
    for index in range(1, 6):
        logs, _ = execute(folder, index, shared)
    assert len(records(shared)["generation_runs"]) == len(original["generation_runs"]) + 1
    assert not (main / "cache").exists() and not (main / "registry").exists()
    a = Project.open(shared).generation
    rid = re.search(r"RUN: (RUN-\d+)", logs)[1]
    reference = a.audit(rid)
    row = reference.jobs[0]
    before = records(shared)
    _, html = execute(folder, 1, shared, GRAPH_ID=row["graph_id"], DISTANCES=True,
                      CENTRALITY=True, CLUSTERING=True, COMMUNITIES=True)
    assert "Сводка графа" in html and ("Межрайонные" in html or "Разбиение не задано" in html)
    execute(folder, 2, shared, NETWORK_ID=row["network_id"])
    assert records(shared) == before
    diverse = temp / "diverse"
    execute(folder, 0, diverse, PROFILE="diverse", MAX_JOBS=1)
    assert len(records(diverse)["solver_jobs"]) == 27
    dest = temp / "paused"
    logs, html = execute(folder, 0, dest, MAX_JOBS=1)
    assert "нет опубликованных" in html
    rid = re.search(r"RUN: (RUN-\d+)", logs)[1]
    api = Project.open(dest).generation
    assert len(api.audit(rid).attempts) == 1
    execute(folder, 4, dest, RUN_ID=rid, PROFILE="unused", SEED=-1)
    a = api.audit(rid)
    assert a.published == 4 and len(a.attempts) == 4
    assert signature(a) == signature(reference)
    sid = str(a.sample_ids[-1])
    before = records(dest)
    _, html = execute(folder, 5, dest, SAMPLE_ID=sid)
    assert a.jobs[-1]["sample_hash"] in html and records(dest) == before
    execute(folder, 0, dest, mode="main")
    assert records(dest) == before and len(records(main)["samples"]) == 4
    dest = temp / "control"
    logs, _ = execute(folder, 0, dest, PROFILE="control24")
    rid = re.search(r"RUN: (RUN-\d+)", logs)[1]
    api = Project.open(dest).generation
    assert api.audit(rid).published == 23
    execute(folder, 4, dest, RUN_ID=rid, RETRY_ITERATIONS=3000)
    a = api.audit(rid)
    assert a.unique_hashes == a.published == 24 and len(a.attempts) == 25
    assert Project.open(dest).registry.check().ok
    print("control", a.published, len(a.attempts), "verified")


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        path = Path(temp).resolve()
        os.environ.update(
            IPYTHONDIR=str(path / "ipython"),
            JUPYTER_RUNTIME_DIR=str(path / "runtime"),
            JUPYTER_CONFIG_DIR=str(path / "jupyter"),
            JUPYTER_PLATFORM_DIRS="1",
        )
        check(path)
    print("All checks passed, temporary projects removed:", not path.exists())
