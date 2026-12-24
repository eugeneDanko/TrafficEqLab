import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("networkx")

from transport_equilibrium.datasets import Dataset, reader
from transport_equilibrium.datasets.index import DatasetIndex


@pytest.fixture
def ds():
    args = dict.fromkeys(Dataset.__slots__)
    args["_index"] = DatasetIndex(np.arange(1, 101, dtype="<i8"), np.zeros((100, 32), dtype="u1"))
    return Dataset(**args)


@pytest.mark.parametrize("value", [0, -1, True, False, 2.5, "1", None])
def test_bad_size(ds, value):
    with pytest.raises(ValueError if type(value) is int else TypeError):
        ds.iter_batches(batch_size=value)


@pytest.mark.parametrize("size", [None, 1, 4, 33, 100, 101, 10**400])
def test_boundaries(ds, size, monkeypatch):
    calls = []

    def read(dataset, positions):
        calls.append(tuple(positions))
        return calls[-1]

    monkeypatch.setattr(reader, "read_positions", read)
    it = ds.iter_batches(**({} if size is None else {"batch_size":size}))
    assert not calls
    first = next(it)
    assert calls == [first]
    batches = [first, *it]
    assert all(type(b) is tuple and 0 < len(b) <= (size or 32) for b in batches)
    assert [i for batch in batches for i in batch] == list(range(100))
    assert len(batches) == 1 + 99 // (size or 32)
    if size is None:
        assert list(map(len, batches)) == [32, 32, 32, 4]
    assert next(ds.iter_batches(batch_size=size or 32)) == first
