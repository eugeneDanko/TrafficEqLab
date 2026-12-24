"""Roundtrip through the existing graph schema in isolated projects."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium import Project
from transport_equilibrium.core.hashing import file_sha256

pytest.importorskip("numpy")
pytest.importorskip("networkx")
from transport_equilibrium.generation.topology import GraphSpec, generate_graph, graph_passport


SPECS = (
    GraphSpec("grid", rows=1, cols=2),
    GraphSpec("grid", rows=3, cols=4),
    GraphSpec("radial", rings=2, spokes=5),
    GraphSpec("clustered", cluster_sizes=(4, 5, 4)),
) + tuple(GraphSpec("random", n=8, connections=13, planar=v) for v in (True, None, False))


def test_pre_passport_fingerprint():
    items = []
    for spec in SPECS:
        g = generate_graph(spec, seed=42)
        items.append([asdict(spec), [g.topology_hash, g.geometry_hash, g.graph_hash], asdict(g.metrics)])
    payload = json.dumps(items, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert (
        sha256(payload.encode()).hexdigest()
        == "e55f262066ffe55f6e478ab13a6e1e7e796e1f273e846acc73c9de353527da11"
    )


def snapshot(root):
    return {f.relative_to(root): file_sha256(f) for f in root.rglob("*") if f.is_file()}


@pytest.mark.parametrize("spec", SPECS)
def test_graph_roundtrip(spec):
    with TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        cfg = Path("configs/project/default.json")
        (root / cfg).parent.mkdir(parents=True)
        (root / cfg).write_bytes((Path(__file__).resolve().parents[2] / cfg).read_bytes())
        p = Project.open(root)
        p.registry.initialize(project_name="graph passport")
        g = generate_graph(spec, seed=42)
        gid = p.generation.publish_graph(g, request_key="graph").object_id
        before = snapshot(root)
        meta = json.loads(next(root.rglob("metadata.json")).read_text(encoding="utf-8"))
        assert meta["schema_version"] == 1 and "passport_version" not in meta
        loaded = Project.open(root).generation.load_graph(gid)
        result = graph_passport(loaded)
        assert result == graph_passport(g)
        assert result.metrics == g.metrics
        assert result.graph_hash == g.graph_hash and result.geometry_hash == g.geometry_hash
        assert result.topology_hash == g.topology_hash
        assert p.registry.check().ok
        assert before == snapshot(root)
