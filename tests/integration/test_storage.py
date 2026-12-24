"""Temporary projects only. No optional numerical dependencies."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium import Project
from transport_equilibrium.core.exceptions import ProjectPathError
from transport_equilibrium.storage import CorruptPackage, FileSpec, PublicationConflict, formats
from transport_equilibrium.storage import filesystem, publication


@pytest.fixture
def store():
    with TemporaryDirectory() as temp:
        root = Path(temp).resolve() / "Проект №1"
        cfg = Path("configs/project/default.json")
        (root / cfg).parent.mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[2] / cfg, root / cfg)
        yield Project.open(root).storage


def graph(store, nodes=2):
    stage = store.prepare("data", "graphs/G-0001", "G-0001")
    stage.write("metadata.json", {"узлы": nodes})
    stage.write("details/nodes.csv", [{"id": str(i)} for i in range(nodes)], header=["id"])
    return stage.build_manifest({
        "metadata.json": FileSpec("metadata", required=("узлы",)),
        "details/nodes.csv": FileSpec("nodes", required=("id",)),
    })


def test_lazy(store):
    subprocess.run([sys.executable, "-I", "-B", "-c", """
import sys
from pathlib import Path
def audit(event, args):
    if event == "sqlite3.connect":
        raise RuntimeError(event)
sys.addaudithook(audit)
from transport_equilibrium import Project
store = Project.open(Path.cwd()).storage
assert not {"numpy", "h5py"} & sys.modules.keys()
assert not store.workspace("generation", "run").path.exists()
assert not store.paths.data_root.exists()
"""], cwd=store.paths.project_root, check=True, timeout=20)


@pytest.mark.parametrize("name", [
    "", ".", "..", "a/../b", "/x", "C:x", "C:/x", "\\x", "//server/x", "a\\b",
    "a//b", "a/./b", "x/", "bad:stream", "a.", "b ", "NUL.txt", "a\0b", "a/*", "e\u0301",
])
def test_paths(store, name):
    with pytest.raises(ProjectPathError):
        store.resolve("data", name)
    assert not store.paths.data_root.exists()


def test_override_and_workspace(store, monkeypatch):
    override = store.paths.project_root.parent / "Внешний"
    service = Project.open(store.paths.project_root, overrides={"paths": {"data": str(override)}}).storage
    assert service.free_space("data", "work") > 0
    area = service.workspace("generation", "run_0001", stage="graphs")
    assert area.path == override / "work/generation/graphs/run_0001"
    assert not override.exists()
    for name in ("request", "plan", "state"):
        area.save(name, {"a": 1})
        area.save(name, {"a": 1})
        assert area.load(name) == {"a": 1}
    with pytest.raises(PublicationConflict):
        area.save("request", {"a": 2})
    assert service.check_writable("data", area.relative)
    area.save("state", {"a": 2})
    other = area.path / ".work-not-ours"
    other.write_bytes(b"keep")

    def fail(source, target):
        assert source.parent == target.parent
        raise InterruptedError

    monkeypatch.setattr(filesystem.os, "replace", fail)
    with pytest.raises(InterruptedError):
        area.save("state", {"a": 3})
    assert area.load("state") == {"a": 2} and other.read_bytes() == b"keep"
    assert service.pending("data", area.relative) == (area.relative + "/" + other.name,)


def redirect(link, outside):
    link.rename(link.with_name("saved-" + link.name))
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(outside), str(link))
    else:
        link.symlink_to(outside, target_is_directory=True)


def test_swapped_paths(store):
    outside = store.paths.project_root.parent / "outside"
    outside.mkdir()
    area = store.workspace("generation", "run")
    area.save("state", {"n": 1})
    link = area.path
    redirect(link, outside)
    with pytest.raises(ProjectPathError):
        area.save("state", {"n": 2})
    assert not list(outside.iterdir())
    stage = store.prepare("data", "graphs/G-0001", "G-0001")
    redirect(store.resolve("data", stage.staging), outside)
    with pytest.raises(ProjectPathError):
        stage.write("metadata.json", {})
    assert not list(outside.iterdir())
    ready = graph(store)
    redirect(store.paths.graphs_root, outside)
    with pytest.raises(ProjectPathError):
        store.publish(ready)
    assert not list(outside.iterdir())


def test_substitution_before_replace(store, monkeypatch):
    area = store.workspace("generation", "run")
    area.save("state", {"n": 1})
    outside = store.paths.project_root.parent / "outside"
    outside.mkdir()
    target = outside / "state.json"
    target.write_bytes(b"old")
    original = filesystem.resolve
    link = area.path

    def change(paths, root, name):
        if name.endswith("/state.json") and not link.is_junction() and not link.is_symlink() and list(link.glob(".work-*")):
            redirect(link, outside)
        return original(paths, root, name)

    monkeypatch.setattr(filesystem, "resolve", change)
    with pytest.raises(ProjectPathError):
        area.save("state", {"n": 2})
    assert target.read_bytes() == b"old"


@pytest.mark.parametrize("data", [b'{"a":1,"a":2}', b'{"a":NaN}', b'1e500', b'Infinity', b'\xff'])
def test_bad_json(store, data):
    path = store.paths.project_root / "bad.json"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        formats.read_json(path)


def test_bad_writes_and_csv(store):
    path = store.paths.project_root / "test"
    for value in (float("nan"), {1: 2}, float("inf")):
        with pytest.raises(ValueError):
            formats.write_json(path, value)
    for data in ("", "a,a\n1,2", "a,b\n1", "a,b\n1,2,3"):
        path.write_text(data, encoding="utf-8")
        with pytest.raises(ValueError):
            formats.read_csv(path)
    with pytest.raises(FileExistsError):
        formats.write_json(path, {})


def test_portable_and_repeat(store):
    prepared = graph(store)
    second = graph(store)
    assert prepared.sha256 == second.sha256
    assert prepared.staging in store.pending("data", "graphs")
    result = store.publish(prepared)
    assert not result.reused and store.publish(second).reused
    marker = store.resolve("data", result.address)
    data = marker.read_bytes()
    assert str(store.paths.project_root).encode() not in data
    assert hashlib.sha256(data).hexdigest() == result.sha256
    manifest = store.read_manifest("data", result.address, expected_sha256=result.sha256)
    assert [f.path for f in manifest.files] == ["details/nodes.csv", "metadata.json"]
    with pytest.raises(PublicationConflict):
        store.publish(graph(store, 3))
    assert marker.read_bytes() == data
    root = store.paths.project_root
    moved = Project.open(root.rename(root.parent / "новый каталог")).storage
    assert moved.verify("data", result.address, expected_sha256=result.sha256).ok
    assert moved.publish(prepared).reused


def test_reject_foreign_stage_file(store):
    prepared = graph(store)
    foreign = store.resolve("data", prepared.staging + "/extra")
    foreign.write_bytes(b"keep")
    with pytest.raises(CorruptPackage):
        store.publish(prepared)
    assert foreign.read_bytes() == b"keep"
    assert not store.resolve("data", "graphs/G-0001").exists()


@pytest.mark.parametrize("change", ["byte", "missing", "manifest", "lost", "wrong_hash"])
def test_damage(store, change):
    item = graph(store)
    store.publish(item)
    marker = store.resolve("data", item.address)
    path = marker.parent / "metadata.json"
    if change == "byte":
        path.write_bytes(path.read_bytes().replace(b"2", b"3"))
    elif change == "missing":
        path.unlink()
    elif change == "manifest":
        marker.write_bytes(marker.read_bytes().replace(b"metadata", b"metadatz"))
    elif change == "lost":
        marker.unlink()
    else:
        item = replace(item, sha256="0"*64)
    args = {"expected_sha256": item.sha256}
    assert store.verify("data", item.address, mode="quick", **args).ok == (change == "byte")
    assert not store.verify("data", item.address, **args).ok
    state = store.inspect_publication("data", item.address, **args).state
    assert state == ("incomplete" if change == "lost" else "corrupt")
    with pytest.raises((CorruptPackage, PublicationConflict)):
        store.publish(item)


@pytest.mark.parametrize("bad", ["files.manifest.json", "../secret", "a//b", "METADATA.JSON", "c:/abc"])
def test_untrusted_manifest_paths(store, bad):
    item = graph(store)
    store.publish(item)
    marker = store.resolve("data", item.address)
    content = json.loads(marker.read_bytes())
    content["files"][0]["path"] = bad
    marker.write_bytes(formats.json.encode(content))
    expected = hashlib.sha256(marker.read_bytes()).hexdigest()
    assert not store.verify("data", item.address, expected_sha256=expected, mode="quick").ok


@pytest.mark.parametrize("different", [True, False])
def test_two_writers(store, different, monkeypatch):
    items = [graph(store), graph(store, 3 if different else 2)]
    barrier = threading.Barrier(2, timeout=10)
    original = publication._move

    def simultaneous(source, target):
        barrier.wait()
        original(source, target)

    def publish(item):
        try:
            return store.publish(item).reused
        except PublicationConflict:
            return "conflict"

    monkeypatch.setattr(publication, "_move", simultaneous)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(publish, items))
    assert set(results) == {False, "conflict" if different else True}
    winner = items[results.index(False)]
    assert store.verify("data", winner.address, expected_sha256=winner.sha256).ok
