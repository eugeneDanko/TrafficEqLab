"""The preview is read-only and uses the same graph before and after publication."""

import random
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("networkx")
pytest.importorskip("h5py")
from transport_equilibrium.core.hashing import file_sha256
from transport_equilibrium.generation.notebook import open_session, views
from transport_equilibrium.generation.topology import (
    GraphSpec, generate_graph, describe_graph, make_partition,
)

ALL = dict(distances=True, centrality=True, clustering=True, communities=True)


def snapshot(root):
    return {f.relative_to(root): file_sha256(f) for f in root.rglob("*") if f.is_file()}


def rows(p):
    html = views.graph_report_view(p)
    assert "Показаны первые" not in html
    return {r[1].text: r[2].text for r in ElementTree.fromstring(html).findall(".//tr")[1:]}


def test_published_report(monkeypatch):
    with TemporaryDirectory() as temp:
        dest = Path(temp).resolve() / "demo"
        monkeypatch.setenv("TRANSPORT_EQ_DEMO_ROOT", str(dest))
        session = open_session(mode="demo")
        graph = generate_graph(GraphSpec("clustered", cluster_sizes=(8, 8)), seed=42)
        state, rng = random.getstate(), np.random.get_state()
        report = describe_graph(graph, **ALL)
        values = rows(report)
        assert len(values) == 18
        assert values["Физические дороги"] == "17" and values["Направленные дуги"] == "34"
        assert values["Межрайонные мосты"] == "1" and values["Модулярность"] == "0.44118"
        assert not dest.exists()
        assert random.getstate() == state
        new = np.random.get_state()
        assert rng[0] == new[0] and np.array_equal(rng[1], new[1]) and rng[2:] == new[2:]
        session.initialize()
        gid = session.publish_graph(graph)
        before = snapshot(dest)
        loaded = open_session(mode="demo").graph(gid)
        assert describe_graph(loaded, **ALL).to_dict() == report.to_dict()
        assert snapshot(dest) == before


def test_two_nodes():
    graph = generate_graph(GraphSpec("grid", rows=1, cols=2), seed=42)
    basic = rows(describe_graph(graph))
    assert len(basic) == 6 and basic["Узлы"] == "2"
    assert basic["Физические дороги"] == "1" and basic["Направленные дуги"] == "2"
    values = rows(describe_graph(graph, **ALL))
    assert values["Разбиение не задано"] == "В рецепте нет районов"
    assert values["Среднее расстояние, шаги"] == "1"
    assert values["Максимум посредничества узлов"] == "0"
    assert values["Четырёхциклы"] == "0"
    part = make_partition(graph, groups=[[0], [1]])
    custom = rows(describe_graph(graph, communities=True, partition=part))
    assert custom["Источник разбиения"] == "Пользовательское (custom)"
    assert "Диаметр, шаги" not in custom
