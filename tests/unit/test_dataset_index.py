import pytest

np = pytest.importorskip("numpy")

from transport_equilibrium.core.identifiers import ObjectId, ObjectType as T
from transport_equilibrium.datasets.index import DatasetIndex


def test_sparse_index(monkeypatch):
    numbers = np.array([3, 8, 15, 27], dtype="<i8")
    hashes = np.zeros((4, 32), dtype="u1")
    hashes[2, 0] = 255
    index = DatasetIndex(numbers, hashes)
    numbers[:] = 0
    hashes[:] = 0
    ids, values = index.ids, index.hashes
    assert ids[0].number == 3 and ids[-1].number == 27
    assert values[2] == "ff" + "00"*31 and values[0] == values[-1] == "00"*32
    for view in (ids, values):
        assert view[3:2] == () and view[::-1] == tuple(reversed(view))
        assert view[1::2] == (view[1], view[3])
        for bad in (True, False, 1.0, None, "0"):
            with pytest.raises(TypeError):
                view[bad]
        for bad in (-5, 4, 2**80):
            with pytest.raises(IndexError):
                view[bad]
        with pytest.raises(ValueError):
            view._array.setflags(write=True)
        with pytest.raises(TypeError):
            view[0] = 1
        assert not view._array.reshape(-1).flags.writeable
    assert values[2].startswith("ff")
    monkeypatch.setattr(type(ids), "__getitem__", lambda *_: pytest.fail("linear search"))
    for n in (1, 3, 4, 8, 15, 27, 99):
        assert (ObjectId(T.SAMPLE, n) in ids) == (n in (3, 8, 15, 27))
    assert ObjectId(T.GRAPH, 3) not in ids


@pytest.mark.parametrize("k", [10000, 100000])
def test_payload(k):
    idx = DatasetIndex(np.arange(1, k+1, dtype="<i8"), np.zeros((k, 32), dtype="u1"))
    assert idx.ids._array.nbytes + idx.hashes._array.nbytes == 40*k
    assert len(idx.ids._buffer) + len(idx.hashes._buffer) == 40*k


@pytest.mark.parametrize("ids", [[], [0], [-1], [1, 1], [2, 1]])
def test_invalid(ids):
    with pytest.raises(ValueError):
        DatasetIndex(np.array(ids, dtype="<i8"), np.zeros((len(ids), 32), dtype="u1"))
