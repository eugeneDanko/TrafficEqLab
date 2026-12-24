"""Integration with real SplitAnalysis on a disposable project."""

from pathlib import Path
import sqlite3

import pytest

pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("networkx")

from test_dataset_access import tree
from test_dataset_batches import recipe
from test_dataset_publication import create
from transport_equilibrium.datasets import Dataset, DatasetSpec
from transport_equilibrium.registry.repositories import datasets as sql
from transport_equilibrium.splitting import SplitSpec
from transport_equilibrium.splitting.allocation import AllocationState
from transport_equilibrium.storage import Storage


def test_allocate_from_two_runs_in_memory(tmp_path, monkeypatch):
    p = create(tmp_path)
    ids = []
    for key in ("first", "second"):
        run = p.generation.start(recipe(4, 4), request_key=key).run_id
        ids.extend(p.generation.resume(run).sample_ids)
    spec = DatasetSpec("all", sample_ids=ids, deduplication="sample_id")
    ds = p.datasets.publish(p.datasets.preview(spec), request_key="ds").dataset_id
    a = p.splits.analyze(SplitSpec("test", ds, "random_problem", 42, stratify_by=("family",),
                                  counts=dict(train=16, val=8, test=8)))
    assert a.sample_count == 32 and a.group_count == 16
    assert a.groups[0].sample_ids[1].number > a.groups[1].min_sample_id.number
    before = tree(p)
    original = a.to_dict()

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected external access")

    with monkeypatch.context() as mp:
        for obj, method in ((type(p.datasets), "load"), (Dataset, "iter_metadata"),
                            (type(p.splits), "analyze"), (sql, "session"), (Storage, "resolve"),
                            (Path, "open"), (sqlite3, "connect"), (h5py.h5f, "open")):
            mp.setattr(obj, method, forbidden)
        s = AllocationState(a)
        for i, g in enumerate(a.groups):
            s.assign(g.min_sample_id, ("train", "train", "val", "test")[i % 4])
        assert s.evaluate().feasible and s.evaluate().j == 0
        assert s.snapshot().analysis is a and a.to_dict() == original
        labels = (a.groups[0].min_sample_id, a.groups[2].min_sample_id)
        assert s.trial_swap(*labels) == s.swap(*labels)
        assert s.evaluate().feasible
    assert tree(p) == before
