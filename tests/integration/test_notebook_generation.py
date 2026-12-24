"""Notebook entry points work without a running Jupyter server."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import pytest

from transport_equilibrium.core.hashing import file_sha256
from transport_equilibrium.registry import migrations
from transport_equilibrium.storage import PublicationConflict

pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("networkx")
from transport_equilibrium.generation.notebook import open_session, build_recipe, example, request_key, views
from transport_equilibrium.generation.notebook.profiles import demand_examples
from transport_equilibrium.generation.notebook.session import DEFAULT, CONFIG, MARK


@pytest.fixture
def dest(monkeypatch):
    with TemporaryDirectory() as t:
        path = Path(t).resolve() / "Демо"
        monkeypatch.setenv("TRANSPORT_EQ_DEMO_ROOT", str(path))
        yield path


@pytest.mark.parametrize("name,n", [("quick", 4), ("control24", 24), ("diverse", 27)])
def test_profiles(dest, name, n):
    session = open_session()
    recipe = build_recipe(name)
    p = session.preview(recipe)
    assert p.jobs == p.requested == n and p.deficit == 0
    assert session.free_bytes > 0
    assert not dest.exists()
    graph, bpr, demand = example(session, recipe, p.plan)
    for markup in (views.graph_view(graph), views.graph_view(graph, bpr), views.od_view(demand)):
        svg = re.search(r"<svg.*?</svg>", markup, re.S)[0]
        ElementTree.fromstring(svg)
    assert list(demand_examples(session, recipe, p.plan))[0][1].demand_hash == demand.demand_hash
    assert not dest.exists()


def test_parameters(dest):
    session = open_session()
    recipe = build_recipe("diverse", graph_count=2, demand_count=2, q_values=(1000, 2000))
    p = session.preview(recipe)
    assert p.jobs == 144
    assert request_key("quick", 1) == "notebook/quick/001"
    for kw in (
        dict(profile="oops"),
        dict(graph_id="G-0001", network_id="NET-0001"),
        dict(active_fraction=1.1),
        dict(graph_count=3),
        dict(max_attempts=False),
    ):
        with pytest.raises(ValueError):
            build_recipe(**kw)
    with pytest.raises(ValueError):
        request_key("quick", True)
    with pytest.raises(ValueError):
        open_session(mode="typo")
    assert not dest.exists()


def test_no_implicit_creation(dest):
    s = open_session()
    for operation in (s.saved, s.resume, s.audit):
        with pytest.raises(ValueError):
            operation("RUN-000001")
    with pytest.raises(ValueError):
        s.load_sample("SMP-00000001")
    assert not dest.exists()


def test_foreign(dest):
    s = open_session()
    dest.mkdir()
    original = dest / "notes.txt"
    original.write_bytes(b"keep")
    for action in (open_session, s.initialize):
        with pytest.raises(ValueError):
            action()
    assert list(dest.iterdir()) == [original] and original.read_bytes() == b"keep"


@pytest.mark.parametrize("case", ["local", "marker", "config"])
def test_changed_demo(dest, case):
    s = open_session()
    s.initialize()
    old = file_sha256(s.project.registry.path)
    target = dest / {"local": CONFIG.with_name("local.json"), "config": CONFIG, "marker": MARK}[case]
    target.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        open_session()
    with pytest.raises(ValueError):
        s.start(build_recipe(), request_key="changed")
    assert file_sha256(s.project.registry.path) == old


def test_main_no_migration(dest, monkeypatch):
    root = dest.parent / "main"
    (root / CONFIG).parent.mkdir(parents=True)
    (root / CONFIG).write_text(json.dumps(DEFAULT), encoding="utf-8")
    scripts = migrations.load_scripts()
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "load_scripts", lambda: scripts[:5])
        s = open_session(mode="main", main_root=root)
        assert s.initialize().schema_version == 5
    main = open_session(mode="main", main_root=root)
    before = file_sha256(main.project.registry.path)
    with pytest.raises(ValueError):
        main.initialize()
    assert file_sha256(main.project.registry.path) == before and not dest.exists()


def test_default_location_and_explicit_override(dest, monkeypatch):
    root = dest.parent / "source"
    nb = root / "notebooks/01_generation"
    nb.mkdir(parents=True)
    (root / CONFIG).parent.mkdir(parents=True)
    (root / CONFIG).write_text(json.dumps(DEFAULT), encoding="utf-8")
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.chdir(nb)
        patch.delenv("TRANSPORT_EQ_DEMO_ROOT")
        s = open_session()
        assert s.root == root / "cache/generation_demo"
        s.preview(build_recipe())
        assert not (root / "cache").exists()
        s.initialize()
        assert open_session().initialize() == s.project.registry.info()
        assert not (root / "registry").exists()
    monkeypatch.setenv("TRANSPORT_EQ_DEMO_ROOT", "relative")
    with pytest.raises(ValueError):
        open_session()


def test_repeat_resume_and_reuse(dest):
    s = open_session()
    recipe = build_recipe()
    s.initialize()
    key = request_key("quick", 1)
    run = s.start(recipe, request_key=key)
    assert run == s.start(recipe, request_key=key)
    with pytest.raises(PublicationConflict):
        s.start(build_recipe(seed=43), request_key=key)
    a = s.resume(run.run_id, max_jobs=1)
    assert "нет опубликованных" in views.sample_view(s, a)
    s = open_session()
    cfg, plan = s.saved(run.run_id)
    assert cfg == recipe
    a = s.resume(run.run_id)
    assert a.published == 4 and a == s.resume(run.run_id)
    sid = a.sample_ids[0]
    sample = s.load_sample(sid)
    assert sample.sample_hash in views.sample_view(s, a, str(sid))
    assert "Покрытие" in views.audit_view(a, cfg, plan)
    with pytest.raises(ValueError):
        views.sample_view(s, a, "SMP-99999999")
    gid, nid = a.jobs[0]["graph_id"], a.jobs[0]["network_id"]
    assert s.preview(build_recipe(graph_id=gid)).jobs == 4
    assert s.preview(build_recipe(network_id=nid)).jobs == 2
    for kw in (dict(network_id=gid), dict(graph_id=nid)):
        with pytest.raises(ValueError):
            build_recipe(**kw)
    assert s.publish_graph(s.graph(gid)) == s.network(nid).graph_id
    assert str(s.publish_network(gid, s.network(nid).profile)) == nid
    assert s.project.registry.check().ok


def test_escaped_bounded_output():
    rendered = views.table(["<script>"], [["<&>"]] * 50)
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered
    assert rendered.count("&lt;&amp;&gt;") == 16


FOLDER = Path(__file__).resolve().parents[2] / "notebooks/01_generation"
TEMPLATE = Path(__file__).resolve().parents[1] / "fixtures/generation/00_quickstart.ipynb"
FULL = "settings destination preview example initialize start resume retry audit sample"
EXPECTED = (
    FULL, "settings destination preview publish", "settings destination preview publish",
    "settings destination preview start resume", FULL, "settings destination preview start resume audit sample",
)


def _check_notebook(doc, index, *, clean):
    targets, tags = set(), []
    for c in doc["cells"]:
        code = "".join(c["source"])
        assert not re.search(r"\b[A-Za-z]:[\\/]|/(Users|home)/", code)
        if c["cell_type"] == "code":
            if clean:
                assert c["outputs"] == [] and c["execution_count"] is None
            compile(code, f"notebook-{index}", "exec")
            if not clean and not code.strip() and not c["metadata"].get("tags"):
                continue
            assert code.strip() and c["metadata"].get("tags")
            tags.extend(c["metadata"]["tags"])
        else:
            targets.update(re.findall(r"\]\(([^)]+\.ipynb)\)", code))
    assert len(targets) == 5 and all((FOLDER / t).is_file() for t in targets)
    assert tags == EXPECTED[index].split()


@pytest.mark.parametrize("index", range(6))
def test_notebook_source(index):
    (path,) = FOLDER.glob(f"{index:02d}_*.ipynb")
    _check_notebook(json.loads(path.read_text(encoding="utf-8")), index, clean=index != 0)
    if index == 0:
        _check_notebook(json.loads(TEMPLATE.read_text(encoding="utf-8")), index, clean=True)


@pytest.mark.parametrize("fault", ["tag", "link", "output", "count", "order", "code", "path"])
def test_quickstart_rejects(fault):
    doc = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    cells = doc["cells"]
    code = next(c for c in cells if c["cell_type"] == "code")
    if fault == "tag":
        code["metadata"].pop("tags")
    elif fault == "link":
        for cell in cells:
            if cell["cell_type"] == "markdown":
                cell["source"] = [s.replace(".ipynb)", "_missing.ipynb)") for s in cell["source"]]
    elif fault == "output":
        code["outputs"] = [{"output_type": "stream", "name": "stdout", "text": ["old"]}]
    elif fault == "count":
        code["execution_count"] = 1
    elif fault == "order":
        cells[1], cells[2] = cells[2], cells[1]
    elif fault == "code":
        code["source"] = ["if"]
    else:
        code["source"] = ["# /Users/example"]
    clean = fault in ("count", "output")
    if not clean:
        cells.append(dict(cell_type="code", metadata={}, source=[]))
    with pytest.raises((AssertionError, SyntaxError)):
        _check_notebook(doc, 0, clean=clean)
