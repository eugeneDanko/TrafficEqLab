"""Graph, road and crash recovery integration across temporary projects."""

import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium import Project
from transport_equilibrium.core.identifiers import ObjectType
from transport_equilibrium.registry import migrations
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import RegistryCompatibilityError, ReservationConflictError
from transport_equilibrium.registry.repositories import generation as rows
from transport_equilibrium.storage import ArraySpec, CorruptPackage, PublicationConflict, Storage, formats

np = pytest.importorskip("numpy")
pytest.importorskip("networkx")
from transport_equilibrium.generation import BprSpec, GraphSpec, generate_bpr, generate_graph


@pytest.fixture
def root():
    with TemporaryDirectory() as temp:
        path = Path(temp).resolve() / "Проект"
        cfg = Path("configs/project/default.json")
        (path / cfg).parent.mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[2] / cfg, path / cfg)
        yield path


@pytest.fixture
def p(root):
    project = Project.open(root)
    project.registry.initialize(project_name="generation")
    return project


@pytest.fixture
def graph():
    return generate_graph(GraphSpec("random", n=8, planar=True, connections=13), seed=2**64-1, candidate=7)


@pytest.fixture
def saved(p, graph):
    return p.generation.publish_graph(graph, request_key="g")


@pytest.fixture
def profile(graph):
    return generate_bpr(graph, BprSpec("bottleneck", bottleneck_edges=(1, 4)), seed=99)


@pytest.fixture
def net(p, saved, profile):
    return p.generation.publish_network(saved.object_id, profile, request_key="n")


def counts(p):
    with connection(p.registry.path, mode="ro") as db:
        return tuple(db.execute("SELECT COUNT(*) FROM " + table).fetchone()[0] for table in
                     ("id_reservations", "objects", "graphs", "bpr_profiles", "networks", "files"))


def test_v4(root, monkeypatch, graph):
    project = Project.open(root)
    scripts = migrations.load_scripts()[:5]
    monkeypatch.setattr(migrations, 'load_scripts', lambda: scripts)
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "load_scripts", lambda: scripts[:4])
        old = project.registry.initialize(project_name="old")
        res = project.registry.ids.reserve(ObjectType.GRAPH, request_key="older")
    with pytest.raises(RegistryCompatibilityError):
        project.generation.publish_graph(graph, request_key="g")
    assert project.registry.migrations.apply().current_version == 5
    assert project.project_id == old.project_id
    assert project.registry.ids.get_reservation_by_key("older") == res
    assert project.generation.publish_graph(graph, request_key="g").object_id.number == 2
    assert project.registry.check().ok


def test_npz_scalars(root):
    path = root / "example.npz"
    value = np.array("1")
    spec = ArraySpec("<U1", ())
    with pytest.raises(ValueError):
        formats.write_npz(path, {"schema_version": value})
    with pytest.raises(ValueError):
        formats.write_npz(path, {"bad": value}, specs={"bad": spec})
    with pytest.raises(ValueError):
        formats.write_npz(path, {"graph_id": np.array(["a"])}, specs={"graph_id": spec})
    with pytest.raises(ValueError):
        formats.write_npy(path, value)
    formats.write_npz(path, {"schema_version": value}, specs={"schema_version": spec})
    with pytest.raises(ValueError):
        formats.read_npz(path)
    assert formats.read_npz(path, specs={"schema_version": spec})["schema_version"].item() == "1"


def test_repeats(p, graph, saved, profile, net):
    api = p.generation
    assert api.publish_graph(graph, request_key="g").reused
    assert api.publish_network("G-0001", profile, request_key="n").reused
    assert api.recover_network("n").object_id == net.object_id
    for action in (lambda: api.publish_graph(graph, request_key="other"),
                   lambda: api.publish_network("G-0001", profile, request_key="another"),
                   lambda: api.publish_network("G-0001", generate_bpr(graph, BprSpec(), seed=99), request_key="n"),
                   lambda: api.publish_network("G-0001", replace(profile, seed=10), request_key="n")):
        with pytest.raises(PublicationConflict):
            action()
    assert counts(p) == (3, 2, 1, 1, 1, 6)
    assert p.registry.check().ok


def test_full_scenario_and_move(root, p):
    expected = []
    for spec in (GraphSpec("grid", rows=2, cols=3), GraphSpec("radial", rings=2, spokes=5),
                 GraphSpec("clustered", cluster_sizes=(3, 5)), GraphSpec("random", n=20, planar=True,
                                                                         maximum_fraction=0.5)):
        graph = generate_graph(spec, seed=2**64-1)
        g = p.generation.publish_graph(graph, request_key=spec.family)
        hashes = set()
        for scenario in ("constant", "random"):
            profile = generate_bpr(graph, BprSpec(scenario, symmetric=False), seed=88)
            net = p.generation.publish_network(g.object_id, profile, request_key=spec.family + scenario)
            hashes.add(profile.network_hash)
            expected.append([str(net.object_id), graph.graph_hash, profile.network_hash, len(profile.edge_id)])
        assert len(hashes) == 2
    assert counts(p) == (20, 12, 4, 8, 8, 36) and p.registry.check().ok
    moved = root.rename(root.parent / "новый корень")
    script = """
import json,sys
from pathlib import Path
from transport_equilibrium import Project
p=Project.open(Path.cwd())
assert 'numpy' not in sys.modules and 'networkx' not in sys.modules
items=[]
for i in range(1,9):
    net=p.generation.load_network(f'NET-{i:04d}')
    assert net.graph.seed == 2**64-1
    assert net.graph.edge_id.tolist()==net.profile.edge_id.tolist()
    items.append([str(net.network_id), net.graph.graph_hash, net.network_hash, len(net.profile.t0)])
print(json.dumps(items))
"""
    actual = subprocess.check_output([sys.executable, "-I", "-B", "-c", script], cwd=moved, timeout=60)
    assert json.loads(actual) == expected


def test_bad_order(p, saved, profile):
    for bad in (replace(profile, edge_id=profile.edge_id[::-1]), replace(profile, topology_hash="0"*64),
                replace(profile, capacity=profile.capacity[::-1])):
        with pytest.raises(ValueError):
            p.generation.publish_network(saved.object_id, bad, request_key="bad")
    assert counts(p) == (1, 1, 1, 0, 0, 3)


@pytest.mark.parametrize("network", [False, True])
@pytest.mark.parametrize("after", [False, True])
def test_prepared(p, graph, profile, network, after, monkeypatch):
    if network:
        p.generation.publish_graph(graph, request_key="g")
    original = Storage.publish

    def stop(*args, **kwargs):
        if after:
            original(*args, **kwargs)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(Storage, "publish", stop)
        with pytest.raises(InterruptedError):
            if network:
                p.generation.publish_network("G-0001", profile, request_key="n")
            else:
                p.generation.publish_graph(graph, request_key="g")
    assert p.registry.check().ok
    reopened = Project.open(p.context.paths.project_root)
    if network:
        assert counts(p) == (3, 1, 1, 1, 0, 3)
        assert reopened.generation.recover_network("n").content_hash == profile.network_hash
        assert counts(p) == (3, 2, 1, 1, 1, 6)
    else:
        assert reopened.generation.recover_graph("g").content_hash == graph.graph_hash
        assert counts(p) == (1, 1, 1, 0, 0, 3)
    assert p.registry.check().ok


def test_rollback(p, saved, profile, monkeypatch):
    original = rows.insert_network

    def fail(*args):
        original(*args)
        raise RuntimeError("domain rollback")

    with monkeypatch.context() as patch:
        patch.setattr(rows, "insert_network", fail)
        with pytest.raises(RuntimeError, match="domain rollback"):
            p.generation.publish_network(saved.object_id, profile, request_key="n")
    assert p.publications.status("n").phase == "Published"
    assert counts(p) == (3, 1, 1, 1, 0, 3)
    with connection(p.registry.path, mode="ro") as db:
        rid, = db.execute("SELECT reservation_id FROM bpr_profiles").fetchone()
    assert p.registry.ids.get_reservation(rid).status == "reserved"
    with pytest.raises(ReservationConflictError):
        p.registry.ids.cancel_reservation(rid)
    assert p.generation.recover_network("n").status == "available"
    assert p.registry.ids.get_reservation(rid).status == "committed"
    assert counts(p) == (3, 2, 1, 1, 1, 6) and p.registry.check().ok


@pytest.mark.parametrize("file", ["metadata.json", "edges.csv", "bpr.npz"])
def test_damage(p, net, file):
    path = p.storage.resolve(net.root, net.address).parent / file
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(CorruptPackage):
        p.generation.load_network(net.object_id)
    assert p.registry.objects.get_record(net.object_id).status == "invalid"


@pytest.mark.parametrize("sql", [
    "UPDATE bpr_profiles SET bpr_hash=lower(hex(zeroblob(32)))",
    "UPDATE networks SET network_hash=lower(hex(zeroblob(32)))",
    "UPDATE graphs SET topology_hash=lower(hex(zeroblob(32)))",
    "DELETE FROM networks",
])
def test_wrong_links(p, net, sql):
    with connection(p.registry.path, mode="rw") as db:
        db.execute(sql)
    assert not p.registry.check().ok
    with pytest.raises(CorruptPackage):
        p.generation.load_network(net.object_id)


@pytest.mark.parametrize("damage", ["arc", "value", "link", "hash"])
def test_domain_cross_checks(p, graph, net, damage):
    from transport_equilibrium.generation.files import read_network

    folder = p.storage.resolve(net.root, net.address).parent
    if damage in ("arc", "value"):
        path = folder / "edges.csv"
        lines = path.read_text(encoding="utf-8").splitlines()
        fields = lines[1].split(",")
        fields[0 if damage == "arc" else 3] = "99"
        lines[1] = ",".join(fields)
        path.write_text("\n".join(lines), encoding="utf-8")
    else:
        path = folder / "metadata.json"
        value = json.loads(path.read_bytes())
        if damage == "link":
            value["graph_id"] = "G-0002"
        else:
            value["bpr_hash"] = "0"*64
        path.write_text(json.dumps(value), encoding="utf-8")
    # Exercise the domain reader independently from outer byte integrity checks.
    with pytest.raises(CorruptPackage):
        read_network(lambda name: folder / name, p.publications.status("n"), graph, "G-0001", "BPR-0001")


def test_failure_during_profile_reservation(p, saved, profile, monkeypatch):
    original = rows.reserve_profile

    def stop(*args):
        original(*args)
        raise RuntimeError("fail reserve")

    with monkeypatch.context() as patch:
        patch.setattr(rows, "reserve_profile", stop)
        with pytest.raises(RuntimeError, match="fail reserve"):
            p.generation.publish_network(saved.object_id, profile, request_key="n")
    assert counts(p) == (1, 1, 1, 0, 0, 3)
    assert p.registry.ids.counters()[ObjectType.BPR] == 0
    assert p.registry.ids.counters()[ObjectType.NETWORK] == 0
    assert p.generation.publish_network(saved.object_id, profile, request_key="n").object_id.number == 1
    assert p.registry.check().ok
