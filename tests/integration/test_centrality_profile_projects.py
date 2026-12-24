"""Detect changes to pre-centrality distance data and project files."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium import Project
from transport_equilibrium.core.hashing import file_sha256

pytest.importorskip("numpy")
pytest.importorskip("networkx")
from transport_equilibrium.generation.topology import (
    GraphSpec,
    generate_graph,
    graph_passport,
    distance_profile,
    centrality_profile,
)

SPECS = (
    GraphSpec("grid", rows=1, cols=2),
    GraphSpec("grid", rows=3, cols=4),
    GraphSpec("radial", rings=2, spokes=5),
    GraphSpec("clustered", cluster_sizes=(4, 5, 4)),
) + tuple(GraphSpec("random", n=8, connections=13, planar=v) for v in (True, None, False))


def test_distance_fingerprint():
    profiles = [distance_profile(generate_graph(s, seed=42)).to_dict() for s in SPECS]
    payload = json.dumps(profiles, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert (
        sha256(payload.encode()).hexdigest()
        == "1c6e8c47752143d3f7a46e53a58a79069cd4539ee583c0d41c23b4cabd05e0ff"
    )


def snapshot(root):
    return {f.relative_to(root): file_sha256(f) for f in root.rglob("*") if f.is_file()}


def test_published_graph():
    with TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        cfg = Path("configs/project/default.json")
        (root / cfg).parent.mkdir(parents=True)
        (root / cfg).write_bytes((Path(__file__).resolve().parents[2] / cfg).read_bytes())
        project = Project.open(root)
        project.registry.initialize(project_name="centrality")
        graph = generate_graph(GraphSpec("grid", rows=4, cols=4), seed=42)
        before = graph_passport(graph).to_dict()
        gid = project.generation.publish_graph(graph, request_key="graph").object_id
        files = snapshot(root)
        loaded = Project.open(root).generation.load_graph(gid)
        assert centrality_profile(loaded) == centrality_profile(graph)
        assert distance_profile(loaded) == distance_profile(graph)
        assert loaded.metrics == graph.metrics
        assert before == graph_passport(loaded).to_dict() == graph_passport(graph).to_dict()
        assert files == snapshot(root)
