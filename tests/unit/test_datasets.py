import json
import random
from dataclasses import FrozenInstanceError, replace
from uuid import UUID

import pytest

from transport_equilibrium.core.identifiers import ObjectId, ObjectType as T
from transport_equilibrium.datasets import DatasetSpec, SampleFilter
from transport_equilibrium.datasets.selection import _Candidate, collect, finish, priority


def spec(**kwargs):
    return DatasetSpec("trial", run_ids=["RUN-000001"], **kwargs)


def row(i, **kwargs):
    return replace(_Candidate(
        ObjectId(T.SAMPLE, i), ObjectId(T.GRAPH, 1), ObjectId(T.NETWORK, 1), None, 0,
        "a"*64, "b"*64, "c"*64, f"{i:064x}", f"{i:064x}", "grid", "constant",
        "uniform", "low", 8000, 0.0001, 1.0, 6, 14,
    ), **kwargs)


def preview(s, rows):
    return finish(s, UUID(int=1), *collect(s, ((r, r.nodes, r.edges) for r in rows)))


@pytest.mark.parametrize("kwargs", [
    {}, dict(run_ids=[]), dict(sample_ids="SMP-00000001"), dict(run_ids=["RUN-1"]),
    dict(run_ids=["G-0001"]), dict(sample_ids=[True]), dict(run_ids=[ObjectId(T.GRAPH, 1)]),
    dict(run_ids=["RUN-000001"], sample_ids=["SMP-00000001"]),
])
def test_bad_sources(kwargs):
    with pytest.raises((ValueError, TypeError)):
        DatasetSpec("invalid", **kwargs)


@pytest.mark.parametrize("kwargs", [
    dict(size=1), dict(seed=0), dict(selection="x"), dict(filters={}), dict(deduplication="other"),
    dict(selection="random", size=True, seed=2), dict(selection="random", size=1, seed=True),
    dict(selection="random", size=1, seed=2**64), dict(selection="random", size=1, seed=-1),
    dict(selection="random", size=0, seed=1), dict(stratify_by="family"), dict(quotas={}),
    dict(selection="stratified", stratify_by="family", quotas={"uniform": 2}, seed=2),
    dict(selection="stratified", stratify_by="family", quotas={"grid": False}, seed=2),
    dict(selection="stratified", stratify_by="family", quotas={}, seed=2),
])
def test_bad_spec(kwargs):
    with pytest.raises((ValueError, TypeError)):
        spec(**kwargs)


@pytest.mark.parametrize("kwargs", [
    dict(graph_ids=["NET-0001"]), dict(network_ids=[]), dict(families="grid"),
    dict(scenarios=["x"]), dict(patterns=[True]), dict(regimes=["x"]), dict(topology_hashes=["f"*63]),
    dict(nodes_min=True), dict(edges_max=0), dict(nodes_min=2.0), dict(q_min=10, q_max=9),
    dict(q_max=float("inf")), dict(max_relative_gap=float("nan")), dict(max_relative_gap=-1),
    dict(max_load_min=1, max_load_max=1, max_load_max_inclusive=False), dict(max_load_min_inclusive=1),
    dict(paired=1), dict(side=True), dict(side=2), dict(side=0, paired=False),
])
def test_bad_filter(kwargs):
    with pytest.raises((ValueError, TypeError)):
        SampleFilter(**kwargs)


@pytest.mark.parametrize("name", ["q_min", "q_max", "max_load_min", "max_load_max", "max_relative_gap"])
def test_unrepresentable_bound(name):
    with pytest.raises(ValueError, match="float range"):
        SampleFilter(**{name: 10**400})
    assert getattr(SampleFilter(**{name: 10**300}), name) == 10**300


def test_order():
    state = random.getstate()
    rows = [row(i) for i in range(1, 9)]
    s = spec(selection="random", size=3, seed=42)
    assert [r.sample_id.number for r in sorted(rows, key=lambda r: priority(s, r))] == [8,5,7,4,3,6,2,1]
    result = preview(s, rows)
    assert [i.number for i in result.sample_ids] == [5,7,8]
    assert preview(s, reversed(rows)) == result
    assert random.getstate() == state
    partial = preview(replace(s, size=9), rows)
    assert partial.deficit == 1 and not partial.can_publish
    assert preview(spec(selection="random", size=1, seed=2**64-1), rows).selected_count == 1


def test_representative_and_filters():
    records = [row(3, problem_hash="a"), row(2, problem_hash="a", relative_gap=.01),
               row(1, problem_hash="a"), row(4, sample_hash=row(1).sample_hash)]
    result = preview(spec(), records)
    assert result.sample_ids == (row(1).sample_id, row(4).sample_id)
    assert result.duplicate_count == 2
    assert preview(spec(deduplication="sample_hash"), records).unique_count == 3
    assert preview(spec(deduplication="sample_id"), records).unique_count == 4
    f = SampleFilter(graph_ids=["G-0001"], network_ids=["NET-0001"], topology_hashes=["a"*64],
                     families=["grid"], nodes_min=6, edges_max=14, scenarios=["constant"],
                     patterns=["uniform"], regimes=["low"], q_min=8000, q_max=8000,
                     paired=False, max_relative_gap=.0001, max_load_min=1, max_load_max=1)
    records = [row(1, q=8000+6e-9), row(2, q=8000-6e-9), row(3, q=8000+1e-8),
               row(4, family="random", scenario="random"), row(5, scenario="random", q=1),
               row(6, pair_id=ObjectId(T.DEMAND_PAIR, 1)), row(7, max_load=1+1e-14)]
    out = preview(spec(filters=f), records)
    assert out.selected_count == 2 and out.statistics.q_range == (records[1].q, records[0].q)
    assert out.excluded == dict(network=1, bpr=1, od=1, pairing=1, solution=1)
    for filt in (SampleFilter(side=0), SampleFilter(max_load_max=1, max_load_max_inclusive=False),
                 SampleFilter(max_load_min=1, max_load_min_inclusive=False)):
        empty = preview(spec(filters=filt), records[:2])
        assert empty.reasons == ("empty",) and not empty.can_publish and empty.statistics.q_range is None


@pytest.mark.parametrize("key,category", [("family", "grid"), ("scenario", "constant"),
                                           ("pattern", "uniform"), ("regime", "low")])
def test_quotas(key, category):
    quotas = {category: 2}
    source = ["RUN-000002", "RUN-000001", "RUN-000002"]
    s = DatasetSpec("s", run_ids=source, selection="stratified", seed=0, stratify_by=key, quotas=quotas)
    quotas.clear()
    source.clear()
    result = preview(s, [row(1)])
    assert result.repeated_input_count == 1 and s.run_ids[0].number == 1
    assert result.quotas[category].deficit == 1 and result.deficit == 1
    data = result.to_dict()
    json.dumps(data, allow_nan=False)
    data["spec"]["quotas"].clear()
    assert result.to_dict()["spec"]["quotas"] == {category: 2}
    with pytest.raises(TypeError):
        result.statistics.families["x"] = 1
    with pytest.raises(FrozenInstanceError):
        result.deficit = 0
