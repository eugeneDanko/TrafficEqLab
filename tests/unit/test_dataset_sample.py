"""Argument validation and immutable nested values without physical reads."""

import pytest

np = pytest.importorskip("numpy")

from transport_equilibrium.core.exceptions import IdentifierError
from transport_equilibrium.core.identifiers import ObjectId, ObjectType as T
from transport_equilibrium.datasets import Dataset
from transport_equilibrium.datasets.index import DatasetIndex
from transport_equilibrium.datasets.sample import _immutable


def test_nested():
    source = {"a": [{"b": [1, 2]}]}
    data = _immutable(source)
    source["a"][0]["b"][1] = 3
    assert data["a"][0]["b"] == (1, 2)
    with pytest.raises(TypeError):
        data["a"][0]["b"] = ()
    with pytest.raises(TypeError):
        data["a"][0]["b"][0] = 9


def test_positions(monkeypatch):
    from transport_equilibrium.datasets import index

    numbers = np.array([3, 8, 15, 27], dtype="<i8")
    idx = DatasetIndex(numbers, np.zeros((4, 32), dtype="u1"))
    values = dict.fromkeys(Dataset.__slots__)
    values.update(_index=idx, dataset_id=ObjectId(T.DATASET, 1))
    ds = Dataset(**values)
    for value in (True, False, None, "1", 1., slice(None), slice(0, 1)):
        with pytest.raises(TypeError):
            ds[value]
    for i in (-5, 4, 10**80):
        with pytest.raises(IndexError):
            ds[i]
    for bad in ("SMP-3", "DS-0001", ds.dataset_id, 3, None):
        with pytest.raises((IdentifierError, TypeError)):
            ds.load_sample(bad)
    assert ds.sample_ids[1:3] == tuple(ObjectId(T.SAMPLE, i) for i in (8, 15))
    assert ds.sample_hashes[:] == ("00"*32,)*4
    calls = []
    bisect = index.bisect_left

    def counted(array, n):
        calls.append(n)
        return bisect(array, n)

    monkeypatch.setattr(index, "bisect_left", counted)
    monkeypatch.setattr(type(idx.ids), "__getitem__", lambda *_: pytest.fail("linear search"))
    for number in (1, 9, 28):
        with pytest.raises(LookupError, match="DS-0001"):
            ds.load_sample(ObjectId(T.SAMPLE, number))
    assert calls == [1, 9, 28]
