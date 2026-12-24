import json
import os
from dataclasses import FrozenInstanceError, astuple
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium import Project
from transport_equilibrium.core.exceptions import ConfigurationError, ProjectError, ProjectPathError

DEFAULT = Path("configs/project/default.json")
LOCAL = DEFAULT.with_name("local.json")
SAMPLE = Path(__file__).resolve().parents[2] / DEFAULT


@pytest.fixture
def root():
    with TemporaryDirectory() as temp:
        project = Path(temp).resolve() / "Проект с пробелами"
        (project / DEFAULT.parent).mkdir(parents=True)
        (project / DEFAULT).write_bytes(SAMPLE.read_bytes())
        yield project


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def test_defaults(root):
    before = set(root.rglob("*"))
    context = Project.open(str(root)).context
    assert context.config.schema_version == 1
    paths = context.paths
    assert all(p.is_absolute() for p in astuple(paths))
    assert paths.project_root == root
    for name in ("data", "artifacts", "registry", "logs", "cache"):
        assert getattr(paths, name + "_root") == root / name
        assert paths.resolve(name, "example") == root / name / "example"
    assert paths.registry_path == root / "registry/project.sqlite"
    assert set(root.rglob("*")) == before


def test_layers_and_snapshots(root):
    write(root / LOCAL, {"paths": {"artifacts": "Архив моделей", "data": "old"}})
    overrides = {"paths": {"data": "tmp/../набор данных"}}
    first = Project.open(root, overrides=overrides).context
    overrides["paths"]["data"] = "new"
    assert first.config.paths.data == "tmp/../набор данных"
    assert Project.open(root, overrides=overrides).context.paths.data_root == root / "new"
    assert Project.open(root, overrides={}).context.paths.data_root == root / "old"
    write(root / LOCAL, {})
    second = Project.open(root, overrides={"paths": {}}).context
    assert second.paths.data_root == root / "data"
    assert first.paths.logs_root == second.paths.logs_root
    for name in ("work", "graphs", "networks", "splits", "datasets"):
        assert getattr(first.paths, name + "_root") == root / "набор данных" / name
    for name in ("models", "evaluations", "experiments"):
        assert getattr(first.paths, name + "_root") == root / "Архив моделей" / name
    address = "models/MDL-0012/config.json"
    assert first.paths.resolve("artifacts", address) == root / "Архив моделей" / address
    assert second.paths.resolve("artifacts", address) == root / "artifacts" / address
    assert not (root / "Архив моделей").exists()
    for obj, attr in ((first, "paths"), (first.paths, "data_root"),
                      (first.config, "schema_version"), (first.config.paths, "data")):
        with pytest.raises(FrozenInstanceError):
            setattr(obj, attr, None)


@pytest.mark.parametrize("value", [None, [], {}, 1, True, "", "   "])
def test_bad_path_value(root, value):
    with pytest.raises(ConfigurationError, match=r"overrides.*paths.data"):
        Project.open(root, overrides={"paths": {"data": value}})


@pytest.mark.parametrize("layer", [[], {"paths": None}, {"paths": []}, {"schema_version": 1},
                                   {"extra": 0}, {"paths": {"model": "x"}}])
def test_bad_partial_layer(root, layer):
    write(root / LOCAL, layer)
    with pytest.raises(ConfigurationError, match="local.json"):
        Project.open(root, overrides={"paths": {"data": "other"}})
    write(root / LOCAL, {})
    with pytest.raises(ConfigurationError, match="overrides"):
        Project.open(root, overrides=layer)


@pytest.mark.parametrize("raw", [b"{", b"\xff", b'{"paths":{},"paths":{}}',
                                 b'{"paths":{"data":"a","data":"b"}}'])
def test_bad_json(root, raw):
    (root / LOCAL).write_bytes(raw)
    with pytest.raises(ConfigurationError, match="local.json") as error:
        Project.open(root)
    assert isinstance(error.value.__cause__, ValueError)


@pytest.mark.parametrize("version", [True, 1.0, 0, 2, "1", None])
def test_version(root, version):
    obj = json.loads(SAMPLE.read_bytes())
    obj["schema_version"] = version
    write(root / DEFAULT, obj)
    with pytest.raises(ConfigurationError, match="schema_version"):
        Project.open(root)


def test_required_paths(root):
    obj = json.loads(SAMPLE.read_bytes())
    del obj["paths"]["logs"]
    write(root / DEFAULT, obj)
    with pytest.raises(ConfigurationError, match="paths.logs"):
        Project.open(root, overrides={"paths": {"logs": "logs"}})
    obj["paths"]["logs"] = str(root / "logs")
    write(root / DEFAULT, obj)
    with pytest.raises(ProjectPathError, match="default.json.*logs"):
        Project.open(root, overrides={"paths": {"logs": "logs"}})


def test_invalid_root_and_files(root):
    assert issubclass(ProjectPathError, ProjectError)
    assert issubclass(ConfigurationError, ProjectError)
    for path in (None, ".", root / DEFAULT, root / "missing"):
        with pytest.raises(ProjectPathError, match="project_root"):
            Project.open(path)
    with pytest.raises(ConfigurationError, match="default.json") as error:
        Project.open(root.parent)
    assert isinstance(error.value.__cause__, FileNotFoundError)
    (root / LOCAL).mkdir()
    with pytest.raises(ConfigurationError, match="local.json") as error:
        Project.open(root)
    assert isinstance(error.value.__cause__, OSError)


@pytest.mark.parametrize("value", [".", "../outside", "data", "data/cache", "configs/project/default.json",
                                   "configs/project/default.json/sub"])
def test_conflict_or_invalid_directory(root, value):
    with pytest.raises(ProjectPathError, match="cache"):
        Project.open(root, overrides={"paths": {"cache": value}})


def test_absolute_parent_and_prefix(root):
    with pytest.raises(ProjectPathError):
        Project.open(root, overrides={"paths": {"cache": str(root.parent)}})
    assert Project.open(root, overrides={"paths": {"cache": "data2"}}).context.paths.cache_root == root / "data2"


@pytest.mark.parametrize("address", ["", " ", ".", "..", "a/../b", "/absolute", None])
def test_bad_address(root, address):
    paths = Project.open(root).context.paths
    with pytest.raises(ProjectPathError):
        paths.resolve("data", address)
    with pytest.raises(ProjectPathError):
        paths.resolve("work", "abc")


@pytest.mark.skipif(os.name != "nt", reason="Windows paths")
def test_windows(root):
    paths = Project.open(root).context.paths
    for value in ("D:folder", r"\folder", "/folder"):
        with pytest.raises(ProjectPathError):
            Project.open(value)
        with pytest.raises(ProjectPathError):
            Project.open(root, overrides={"paths": {"data": value}})
    for address in ("D:folder", r"\folder", r"D:\folder", r"\\host\share\x", r"a\..\b"):
        with pytest.raises(ProjectPathError):
            paths.resolve("artifacts", address)
    with pytest.raises(ProjectPathError):
        Project.open(root, overrides={"paths": {"cache": "DATA/inner"}})
    other = Path("Z:/Transport_Artifacts" if root.drive != "Z:" else "Y:/Transport_Artifacts")
    write(root / LOCAL, {"paths": {"artifacts": other.as_posix()}})
    moved = Project.open(root).context.paths
    assert moved.artifacts_root == other
    assert moved.work_root == paths.work_root
    assert moved.resolve("artifacts", "models/MDL-0012/config.json") == other / "models/MDL-0012/config.json"


def test_external_link(root):
    data = root / "data"
    data.mkdir()
    link = data / "graphs"
    outside = root.parent / "outside"
    outside.mkdir()
    paths = Project.open(root).context.paths
    try:
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(outside), str(link))
        else:
            link.symlink_to(outside, target_is_directory=True)
    except PermissionError as exc:
        pytest.skip(str(exc))
    assert link.resolve() == outside
    with pytest.raises(ProjectPathError, match="graphs"):
        Project.open(root)
    with pytest.raises(ProjectPathError):
        paths.resolve("data", "graphs/file")
    with pytest.raises(ProjectPathError):
        Project.open(root, overrides={"paths": {"data": "data/graphs"}})
