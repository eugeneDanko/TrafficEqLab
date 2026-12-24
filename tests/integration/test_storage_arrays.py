"""Array contracts, block layout and explicit continuation after interruption."""

import shutil
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium import Project
from transport_equilibrium.storage import (
    ArraySpec, CorruptPackage, FileSpec, Prepared, PublicationConflict, formats, publication,
)

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
FOLDER = "networks/NET-0001/samples"
DATA = "block_0001.h5"
SPECS = {"demand": ArraySpec("float64", (2, 2, 2)), "flow": ArraySpec("int32", (2, 3))}


@pytest.fixture
def store():
    with TemporaryDirectory() as temp:
        root = Path(temp).resolve() / "Проект"
        cfg = Path("configs/project/default.json")
        (root / cfg).parent.mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[2] / cfg, root / cfg)
        yield Project.open(root).storage


def arrays():
    return {"demand": np.arange(8, dtype="float64").reshape(2, 2, 2),
            "flow": np.arange(6, dtype="int32").reshape(2, 3)}


def block(store, *, specs=SPECS):
    stage = store.prepare("data", FOLDER, "BLK-000042", block_number=1)
    stage.write(DATA, arrays(), attrs={"schema_version": 1})
    return stage.build_manifest({DATA: FileSpec("block", ("schema_version",), specs)})


def test_numeric_formats(store):
    path = store.paths.project_root
    values = arrays()
    formats.write_npy(path / "f.npy", values["flow"])
    assert np.array_equal(formats.read_npy(path / "f.npy", spec=SPECS["flow"]), values["flow"])
    for write, read, name in [(formats.write_npz, formats.read_npz, "example.npz"),
                              (formats.write_hdf5, formats.read_hdf5, "samples.h5")]:
        write(path / name, values)
        result = read(path / name, specs=SPECS)
        for key in values:
            assert np.array_equal(result[key], values[key])
        for bad in ({"x": SPECS["flow"]}, {"flow": ArraySpec("float64", (2, 3))},
                    {"flow": ArraySpec("int32", (2, 2))}):
            with pytest.raises(ValueError):
                read(path / name, specs=bad)


def test_object_arrays(store):
    root = store.paths.project_root
    obj = np.array([{"x": 1}], dtype=object)
    for write, data in [(formats.write_npy, obj), (formats.write_npz, {"x": obj}),
                        (formats.write_hdf5, {"x": obj})]:
        with pytest.raises(ValueError):
            write(root / "bad", data)
    np.save(root / "unsafe.npy", obj)
    np.savez(root / "unsafe.npz", ok=arrays()["flow"], unsafe=obj)
    with pytest.raises(ValueError):
        formats.read_npy(root / "unsafe.npy")
    with pytest.raises(ValueError):
        formats.read_npz(root / "unsafe.npz")


def test_addressed_read(store, monkeypatch):
    item = block(store)
    store.publish(item)
    path = store.resolve("data", FOLDER + "/" + DATA)
    original = h5py.Dataset.__getitem__
    calls = []

    def spy(dataset, index):
        calls.append(index)
        return original(dataset, index)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", spy)
    row = formats.read_hdf5_row(path, 1, specs=SPECS)
    assert row["flow"].tolist() == [3, 4, 5]
    assert calls == [1, 1]
    with pytest.raises(IndexError):
        formats.read_hdf5_row(path, 2, specs=SPECS)
    with pytest.raises(ValueError):
        formats.read_hdf5_row(path, 0, specs=SPECS, required=("missing",))


def test_external_hdf5(store):
    path = store.paths.project_root / "links.h5"
    with h5py.File(path, "x") as file:
        file["flow"] = h5py.ExternalLink("other.h5", "/flow")
    with pytest.raises(ValueError):
        formats.read_hdf5_row(path, 1, specs=SPECS)


@pytest.mark.parametrize("spec", [ArraySpec("int32", (3, 2)), ArraySpec("int64", (2, 3))])
def test_bad_structure(store, spec):
    with pytest.raises(ValueError):
        block(store, specs={"flow": spec})
    assert not store.resolve("data", FOLDER + "/" + DATA).exists()


def test_network_and_block(store):
    net = store.prepare("data", "networks/NET-0001", "NET-0001")
    net.write("bpr.npz", {"bpr": np.ones((2, 4))})
    net.write("metadata.json", {"id": "NET-0001"})
    prepared = net.build_manifest({
        "metadata.json": FileSpec("network", ("id",)),
        "bpr.npz": FileSpec("roads", arrays={"bpr": ArraySpec("float64", (2, 4))}),
    })
    store.publish(prepared)
    marker = store.resolve("data", prepared.address)
    before = marker.read_bytes()
    item = block(store)
    published = store.publish(item)
    assert store.publish(item).reused
    assert published.object_id == "BLK-000042"
    assert published.address == FOLDER + "/block_0001.files.manifest.json"
    assert marker.read_bytes() == before
    for target in (prepared, item):
        assert store.verify("data", target.address, expected_sha256=target.sha256).ok


@pytest.mark.parametrize("damage", ["none", "payload", "marker", "hash"])
def test_resume(store, damage, monkeypatch):
    ready = block(store)
    data = store.resolve("data", FOLDER + "/" + DATA)
    marker = store.resolve("data", ready.address)
    staged = store.resolve("data", ready.staging + "/" + marker.name)
    original = publication._move

    def stop(source, target):
        if target == marker:
            raise InterruptedError
        original(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(publication, "_move", stop)
        with pytest.raises(InterruptedError):
            store.publish(ready)
    assert data.exists() and staged.exists() and not marker.exists()
    assert store.inspect_publication("data", ready.address, expected_sha256=ready.sha256).state == "incomplete"
    with pytest.raises(PublicationConflict):
        store.publish(ready)
    if damage == "payload":
        raw = data.read_bytes()
        data.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    elif damage == "marker":
        staged.write_bytes(b"{}")
    elif damage == "hash":
        ready = replace(ready, sha256="0"*64)
    before = data.stat()
    contents = data.read_bytes()
    reopened = Project.open(store.paths.project_root).storage
    saved = Prepared(**asdict(ready))
    if damage == "none":
        result = reopened.publish(saved, resume=True)
        assert not result.reused
        assert reopened.verify("data", ready.address, expected_sha256=ready.sha256).ok
    else:
        with pytest.raises(CorruptPackage):
            reopened.publish(saved, resume=True)
        assert not marker.exists()
    assert data.read_bytes() == contents
    assert (data.stat().st_ino, data.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_marker_changed_during_publication(store, monkeypatch):
    item = block(store)
    marker = store.resolve("data", item.address)
    staged = store.resolve("data", item.staging + "/" + marker.name)
    original = publication._move

    def change(source, target):
        original(source, target)
        if target.name == DATA:
            staged.write_bytes(b"{}")

    monkeypatch.setattr(publication, "_move", change)
    with pytest.raises(CorruptPackage):
        store.publish(item)
    assert not marker.exists()
    assert store.inspect_publication("data", item.address, expected_sha256=item.sha256).state == "incomplete"


def test_npy_full_validation(store):
    stage = store.prepare("data", "datasets/DS-0001", "DS-0001")
    stage.write("ids.npy", np.arange(2, dtype="int64"))
    ready = stage.build_manifest({"ids.npy": FileSpec("ids", arrays={"array": ArraySpec("int64", (2,))})})
    store.publish(ready)
    assert store.verify("data", ready.address, expected_sha256=ready.sha256).ok
