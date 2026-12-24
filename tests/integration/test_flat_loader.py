from dataclasses import replace
from importlib.util import find_spec

import pytest

from test_flat_inspection import published, MLPArchitecture, FlatAdapter, np
from transport_equilibrium.dataloading.loader import safe_inputs, Sampler
from transport_equilibrium.pipelines import prepare_model
from transport_equilibrium.splitting import DatasetView


def prepared(split, **kwargs):
    arch = MLPArchitecture()
    return prepare_model(split=split, architecture=arch, scheme=arch.create_scheme(),
                         batch_size=3, **kwargs)


def test_train_only_stream(published, monkeypatch):
    _, split = published
    original = DatasetView.iter_batches
    reads = []

    def spy(self, **kw):
        reads.append(self.partition)
        assert self.partition == "train"
        return original(self, **kw)

    monkeypatch.setattr(DatasetView, "iter_batches", spy)
    d = prepared(split).data
    assert reads == ["train"]
    rows = list(split.train.iter_samples())
    matrix = []
    for s in rows:
        p = s.network.profile
        roads = np.column_stack((p.t0, p.capacity, p.alpha, p.beta))
        matrix.append(np.r_[s.demand.ravel(), roads.ravel()])
    assert d.transform.count == len(rows)
    np.testing.assert_allclose(d.transform.center, np.mean(matrix, axis=0))
    std = np.std(matrix, axis=0)
    np.testing.assert_allclose(d.transform.scale, np.where(std == 0, 1, std))
    other = prepared(split, preprocessing="identity").data
    assert other.transform.count == 0
    np.testing.assert_array_equal(other.transform.apply(np.array(matrix)), matrix)
    s = rows[0]
    x = safe_inputs(s)
    changed = safe_inputs(replace(s, equilibrium_flow=-s.equilibrium_flow, diagnostics={"fake": 0}))
    np.testing.assert_array_equal(d.adapter.encode(x, d.spec)[0], d.adapter.encode(changed, d.spec)[0])
    for bad in (replace(x, demand=x.demand[:-1]), replace(x, demand=np.eye(d.spec.nodes)),
                replace(x, graph=replace(x.graph, head=x.graph.tail)),
                replace(x, profile=replace(x.profile, capacity=x.profile.capacity*2))):
        with pytest.raises(ValueError):
            d.adapter.encode(bad, d.spec)


def test_sampler(published):
    _, s = published
    sampler = Sampler(3, 7)
    for view in (s.train, s.val, s.test):
        first = list(sampler.positions(view, 0))
        assert first == list(sampler.positions(view, 0))
        assert sorted(i for batch in first for i in batch) == list(range(len(view)))
        assert (first == list(sampler.positions(view, 1))) == (view.partition != "train")
    for args in [(False, 1), (0, 1), (1, True), (1, 2**64)]:
        with pytest.raises(ValueError):
            Sampler(*args)


@pytest.mark.skipif(find_spec("torch") is None, reason="optional torch")
def test_lazy_tensor_batches(published, monkeypatch):
    _, s = published
    data = prepared(s).data
    original = DatasetView.read_positions
    calls = []

    def spy(self, positions):
        calls.append(tuple(positions))
        return original(self, positions)

    monkeypatch.setattr(DatasetView, "read_positions", spy)
    stream = data.batches("train", epoch=1)
    assert not calls
    first = next(stream)
    assert len(calls) == 1
    assert first.mapping.sample_ids == tuple(s.train.sample_ids[i] for i in calls[0])
    assert first.mapping.node_ptr == (0, 3, 6, 9)
    assert first.mapping.road_ptr == (0, 4, 8, 12)
    assert first.mapping.edge_ids.tolist() == [0, 1, 2, 3]*3
    assert first.model_inputs.capacity.tolist() == [60., 48., 60., 48.]*3
    assert first.model_inputs.features.shape == (3, 25)
    assert not hasattr(first.model_inputs, "targets")
    assert len(next(stream).mapping.sample_ids) == 1
    assert list(stream) == [] and len(calls) == 2
    for part in ("val", "test"):
        assert next(data.batches(part)).mapping.sample_ids == getattr(s, part).sample_ids


class Proxy:
    name = "flat-v1"
    describe = staticmethod(FlatAdapter.describe)
    statistics_rows = FlatAdapter().statistics_rows
    collate = FlatAdapter().collate


def test_replaceable_adapter(published):
    _, split = published
    canonical = prepared(split)
    actual = prepared(split, adapter=Proxy())
    assert canonical.data.spec == actual.data.spec
    assert canonical.data.transform == actual.data.transform

    class BadFormat(Proxy):
        def describe(self, *args):
            return replace(super().describe(*args), version=2)

    class BadColumns(Proxy):
        def collate(self, *args):
            result = super().collate(*args)
            return replace(result, capacity=result.capacity[::-1])

    class WrongStatistics(Proxy):
        def statistics_rows(self, *args):
            for row in super().statistics_rows(*args):
                yield row[::-1]

    for adapter in (BadFormat(), BadColumns(), WrongStatistics()):
        with pytest.raises(ValueError, match="Adapter"):
            prepared(split, adapter=adapter)
