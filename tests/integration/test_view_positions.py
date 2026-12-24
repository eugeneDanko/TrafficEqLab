from dataclasses import replace

import pytest

from test_split_package import prepared_split, case, tree
from test_dataset_publication import change
from transport_equilibrium.datasets import reader
from transport_equilibrium.storage import CorruptPackage


def opened(case):
    p, v, a = case
    result = p.splits.publish(v, audit=a, request_key="positions")
    return p.splits.load(result.split_id)


def test_arbitrary_order(case, monkeypatch):
    s = opened(case)
    before = tree(case[0])
    visits = []
    original = reader._read_block

    def track(ds, api, net, members, *args):
        visits.append(members[0].metadata.block_id)
        return original(ds, api, net, members, *args)

    monkeypatch.setattr(reader, "_read_block", track)
    order = [5, 1, 4, 3, 0]
    rows = s.train.read_positions(iter(order))
    assert tuple(r.sample_id for r in rows) == tuple(s.train.sample_ids[j] for j in order)
    assert len(set(visits)) == len(visits) < len(rows)
    assert tree(case[0]) == before
    assert s.train.read_positions([]) == ()
    for bad in ([False], [0.], [1, None], "1", {0}, b""):
        with pytest.raises(TypeError):
            s.train.read_positions(bad)
    for bad in (-1, 6):
        with pytest.raises(IndexError):
            s.train.read_positions([2, bad])
    with pytest.raises(ValueError):
        s.train.read_positions([3, 1, 3])
    with pytest.raises(CorruptPackage):
        replace(s.train, positions=s.val.positions).read_positions([1])


def test_mutation_and_wrong_order(case, monkeypatch):
    p = case[0]
    view = opened(case).train
    original = reader.read_positions

    def changed(ds, positions):
        result = original(ds, positions)
        change(p, "UPDATE split_members SET position=100 WHERE partition='train' AND position=1")
        return result

    monkeypatch.setattr(reader, "read_positions", lambda *args: original(*args)[::-1])
    with pytest.raises(CorruptPackage, match="order"):
        view.read_positions([4, 1])
    monkeypatch.setattr(reader, "read_positions", changed)
    with pytest.raises(CorruptPackage, match="membership"):
        view.read_positions([4, 1])
    monkeypatch.setattr(reader, "read_positions", lambda *args: pytest.fail("unexpected I/O"))
    with pytest.raises(CorruptPackage):
        view.read_positions([4, 1])
