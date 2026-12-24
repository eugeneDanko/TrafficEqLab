from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium.registry import initialize, migrations
from transport_equilibrium.registry.exceptions import MigrationError, RegistryConflictError, RegistryOpenError


def test_resource():
    script, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh, twelfth, thirteenth, fourteenth = migrations.load_scripts()
    assert (fourteenth.step.version, fourteenth.step.name) == (14, "decisions")
    assert fourteenth.step.checksum == "e62f1b6b564d5380ac7d104296447288266a53e217bcf24117f6558b34d08165"
    assert (thirteenth.step.version, thirteenth.step.name) == (13, "executions")
    assert thirteenth.step.checksum == "1e722416b7304d0589bf3484085ceb912e529e6e5a4b249cc37ec67733996db4"
    assert (twelfth.step.version, twelfth.step.name) == (12, "experiments")
    assert twelfth.step.checksum == "6667eaf06fd2ed275aa3cf362b007d8319a15264d196e0873c7e11f130595436"
    assert (eleventh.step.version, eleventh.step.name) == (11, "evaluations")
    assert eleventh.step.checksum == "4c2ad520c70af2bc945523b8ea3e5b41da4eecd1d6243fde2dd0d23f69951e16"
    assert (tenth.step.version, tenth.step.name) == (10, "models")
    assert tenth.step.checksum == "c1c71a7303fa776c028f2a077236c6e2de85e7faa26d391d297b03524230b969"
    assert (ninth.step.version, ninth.step.name) == (9, "schemes")
    assert ninth.step.checksum == "88c7c84fa73a858cb5c6c77702fcbd99d965d4a2a500f843fb2ad36c7b859cc1"
    assert (eighth.step.version, eighth.step.name) == (8, "splits")
    assert eighth.step.checksum == "2279f7739e9ccb218b41982d759ef0889dcc55384bfa5f08b28b488f8200fa05"
    assert (seventh.step.version, seventh.step.name) == (7, "datasets")
    assert seventh.step.checksum == "f281b460bed2c26d0ad5ed97fbe9c713f88674ed0c115c26d952e5cfac0780aa"
    assert (sixth.step.version, sixth.step.name) == (6, "generation_runs")
    assert sixth.step.checksum == "906ee96c323f32282519447e480f840f7e5a6089441492fdd9d9989a9e6719ec"
    assert (fifth.step.version, fifth.step.name) == (5, "graphs_networks")
    assert fifth.step.checksum == "43a44756ace8ec61cbe86d913b75d14e441495fcf0694e41013148ed33940d80"
    assert (fourth.step.version, fourth.step.name) == (4, "publications")
    assert fourth.step.checksum == "c33df108ef42bfa893b5b4e8d7f78301ebe696c8e3abdb54bfbb9905ba634216"
    assert third.step.version == 3
    assert third.step.name == "objects"
    assert third.step.checksum == "fb3a2db5208fccecd73130c3a8f0670693ea98c5bed7e04944327fb8bfd1e5f6"
    assert second.step.version == 2
    assert second.step.name == "id_reservations"
    assert second.step.checksum == "7f238767b8aedcc1efe8717e0016a1f49eaba26a7d30ec7d6da8e752ae612c43"
    assert script.step.version == 1
    assert script.step.name == "initial_registry"
    assert script.step.checksum == "8020ef6236809b44057f4fab0acabc99e116c9e0bad061f4d91ce56a36fcbf8d"
    with pytest.raises(FrozenInstanceError):
        script.step.version = 2


@pytest.mark.parametrize("names", [
    [], ["0000_initial_registry"], ["0001_wrong"], ["1_initial_registry"],
    ["0001_initial_registry", "0002_Extra"], ["0001_initial_registry", "0002_2extra"],
    ["0001_initial_registry", "0001_other"], ["0001_initial_registry", "0002_initial_registry"],
    ["0001_initial_registry", "0003_other"],
])
def test_bad_names(names):
    with TemporaryDirectory() as temp:
        for name in names:
            (Path(temp) / f"{name}.sql").write_bytes(b"SELECT 1;\n")
        with pytest.raises(MigrationError):
            migrations.load_scripts(Path(temp))


@pytest.mark.parametrize("data", [
    b"", b"\n", b"\xff\n", b"\xef\xbb\xbfSELECT 1;\n", b"x\r\n", b"x", b"x\n\n", b"\x00\n",
])
def test_bad_bytes(data):
    with TemporaryDirectory() as temp:
        (Path(temp) / "0001_initial_registry.sql").write_bytes(data)
        with pytest.raises(MigrationError):
            migrations.load_scripts(Path(temp))


@pytest.mark.parametrize("name", ["", "  ", "a\0b", None, True])
def test_bad_project_name(name):
    with TemporaryDirectory() as temp:
        path = Path(temp) / "missing" / "test.sqlite"
        with pytest.raises(RegistryConflictError):
            initialize(path, project_name=name)
        assert not path.parent.exists()


def test_explicit_path():
    with pytest.raises(RegistryOpenError):
        initialize("relative.sqlite", project_name="x")
