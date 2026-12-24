"""Run directly or with pytest. Only a temporary project is modified."""

import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from transport_equilibrium import Project
from transport_equilibrium.publication_service import PublicationBusy
from transport_equilibrium.registry.database import connection

KEY = "trial/graph"
COMMON = """
import json, sys
from pathlib import Path
from transport_equilibrium import Project
from transport_equilibrium.storage import CorruptPackage
p = Project.open(Path.cwd())
key = "trial/graph"
"""

PRODUCER = COMMON + """
import numpy as np
from transport_equilibrium.core.hashing import content_hash
from transport_equilibrium.core.identifiers import ObjectType
from transport_equilibrium.publication_service import PublicationRequest
from transport_equilibrium.storage import ArraySpec, FileSpec, Storage

graph = {"nodes": 2, "edges": [[0, 1], [1, 0]]}
request = PublicationRequest(p.project_id, key, ObjectType.GRAPH, content_hash("graph", graph))

def write(stage):
    stage.write("metadata.json", {"nodes": graph["nodes"]})
    stage.write("topology.npz", {"edges": np.array(graph["edges"], dtype="int32")})
    return {"metadata.json": FileSpec("metadata", ("nodes",)),
            "topology.npz": FileSpec("topology", arrays={"edges": ArraySpec("int32", (2, 2))})}

publish = Storage.publish
def pause(store, item, **kwargs):
    result = publish(store, item, **kwargs)
    print(json.dumps([str(p.project_id), result.object_id, result.sha256, request.content_hash]), flush=True)
    sys.stdin.readline()
    raise AssertionError("Producer must be terminated before registration")

Storage.publish = pause
p.publications.publish(request, writer=write)
"""

RECOVER = COMMON + """
from transport_equilibrium.storage.formats import read_json, read_npz
r = p.publications.recover(key)
assert p.publications.get(r.object_id, verify="full").manifest_sha256 == r.manifest_sha256
root = p.storage.resolve(r.root, r.address).parent
assert read_json(root / "metadata.json") == {"nodes": 2}
assert read_npz(root / "topology.npz")["edges"].tolist() == [[0, 1], [1, 0]]
assert p.registry.check().ok
print(json.dumps([str(r.project_id), str(r.object_id), r.manifest_sha256, r.content_hash, r.reused]))
"""

DAMAGE = COMMON + """
try:
    p.publications.recover(key)
except CorruptPackage:
    assert p.registry.objects.get_record("G-0001").status == "invalid"
    assert not p.registry.objects.exists("G-0001")
    assert p.publications.status(key).error
    print("invalid")
else:
    raise AssertionError("Tampering was not detected")
"""


def _counts(p):
    with connection(p.registry.path, mode="ro") as db:
        return tuple(db.execute("SELECT COUNT(*) FROM " + name).fetchone()[0]
                     for name in ("id_reservations", "publications", "objects", "files"))


def _run(root, code):
    return subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=root,
                          check=True, stdout=subprocess.PIPE, text=True, timeout=45).stdout.strip()


def demonstrate():
    with TemporaryDirectory() as temp:
        root = Path(temp).resolve() / "Проект"
        cfg = root / "configs/project/default.json"
        cfg.parent.mkdir(parents=True)
        names = ("data", "artifacts", "registry", "logs", "cache")
        cfg.write_text(json.dumps({"schema_version": 1, "paths": {k: k for k in names}}), encoding="utf-8")
        project = Project.open(root)
        uid = project.registry.initialize(project_name="trial").project_id
        with subprocess.Popen([sys.executable, "-I", "-B", "-c", PRODUCER], cwd=root,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
            with ThreadPoolExecutor(1) as pool:
                try:
                    line = pool.submit(child.stdout.readline).result(timeout=45)
                    assert line and child.poll() is None
                    expected = json.loads(line)
                    assert expected[:2] == [str(uid), "G-0001"]
                    assert _counts(project) == (1, 1, 0, 0)
                    assert project.publications.status(KEY).phase == "Prepared"
                    try:
                        project.publications.recover(KEY)
                    except PublicationBusy:
                        pass
                    else:
                        raise AssertionError("Active publication was taken over")
                finally:
                    if child.poll() is None:
                        child.kill()
                    child.wait(timeout=10)
        assert child.returncode != 0
        # Windows can finish closing the terminated process's handles after wait().
        deadline = time.monotonic() + 5
        while True:
            try:
                moved = root.rename(root.parent / "Перенесённый проект")
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) != 32 or time.monotonic() >= deadline:
                    raise
                time.sleep(0.02)
        reopened = Project.open(moved)
        assert json.loads(_run(moved, RECOVER)) == expected + [False]
        assert json.loads(_run(moved, RECOVER)) == expected + [True]
        assert _counts(reopened) == (1, 1, 1, 2)
        assert reopened.registry.ids.get_reservation_by_key(KEY).status == "committed"
        assert reopened.registry.check().ok
        with connection(reopened.registry.path, mode="ro") as db:
            files = db.execute("SELECT path, size, sha256 FROM files ORDER BY path").fetchall()
        folder = moved / "data/graphs/G-0001"
        assert [x[0] for x in files] == ["metadata.json", "topology.npz"]
        for name, size, checksum in files:
            data = (folder / name).read_bytes()
            assert len(data) == size and hashlib.sha256(data).hexdigest() == checksum
        target = folder / "metadata.json"
        altered = target.read_bytes().replace(b"2", b"3")
        assert altered != target.read_bytes()
        target.write_bytes(altered)
        assert _run(moved, DAMAGE) == "invalid"
        assert target.read_bytes() == altered and _counts(reopened) == (1, 1, 1, 2)
        print("G-0001: 1 reservation, 1 publication, 1 object, 2 files. Tampering detected.")


def test_process_recovery():
    import pytest
    pytest.importorskip("numpy")
    demonstrate()


if __name__ == "__main__":
    demonstrate()
