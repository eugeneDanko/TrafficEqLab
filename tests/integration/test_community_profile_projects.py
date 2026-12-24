"""Community analysis preserves published graphs and prior profiles."""

import random
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("networkx")
from transport_equilibrium import Project
from transport_equilibrium.core.hashing import file_sha256
from transport_equilibrium.generation.topology import (
    GraphSpec, generate_graph, planted_partition, community_profile, graph_passport,
    distance_profile, centrality_profile, clustering_profile,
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
        project.registry.initialize(project_name="communities")
        graph = generate_graph(GraphSpec("clustered", cluster_sizes=(3, 5, 6)), seed=42)
        part = planted_partition(graph)
        profiles = graph_passport, distance_profile, centrality_profile, clustering_profile
        before = [f(graph).to_dict() for f in profiles]
        gid = project.generation.publish_graph(graph, request_key="graph").object_id
        files = snapshot(root)
        loaded = Project.open(root).generation.load_graph(gid)
        state, rng = random.getstate(), np.random.get_state()
        result = community_profile(loaded, part)
        assert result == community_profile(graph, part)
        assert result.summary.inter_bridge_count == 2
        assert random.getstate() == state
        new = np.random.get_state()
        assert rng[0] == new[0] and np.array_equal(rng[1], new[1]) and rng[2:] == new[2:]
        assert part == planted_partition(loaded)
        assert before == [f(loaded).to_dict() for f in profiles]
        with pytest.raises(ValueError, match="basic"):
            graph_passport(loaded, level="standard")
        assert project.registry.check().ok
        assert files == snapshot(root)
