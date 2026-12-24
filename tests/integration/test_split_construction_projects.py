"""Integration with real SplitAnalysis on a disposable project."""

import os
from pathlib import Path
import subprocess
import sys
import random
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
from transport_equilibrium.splitting import construction, service
from transport_equilibrium.storage import Storage


def test_construct_from_two_runs_in_memory(tmp_path, monkeypatch):
    p = create(tmp_path)
    ids = []
    for key in ("first", "second"):
        run = p.generation.start(recipe(4, 4), request_key=key).run_id
        ids.extend(p.generation.resume(run).sample_ids)
    spec = DatasetSpec("all", sample_ids=ids, deduplication="sample_id")
    ds = p.datasets.publish(p.datasets.preview(spec), request_key="ds").dataset_id
    split = SplitSpec("test", ds, "random_problem", 42, stratify_by=("family",),
                                  counts=dict(train=16, val=8, test=8))
    monkeypatch.setattr(service, "_BATCH_SIZE", 1)
    a = p.splits.analyze(split)
    monkeypatch.setattr(service, "_BATCH_SIZE", 13)
    other = p.splits.analyze(split)
    assert other == a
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
        rng = random.getstate()
        numpy = pytest.importorskip("numpy")
        np_state = numpy.random.get_state()
        result = construction.construct(a)
        assert result == construction.construct(other)
        assert random.getstate() == rng
        np_after = numpy.random.get_state()
        assert np_after[0] == np_state[0] and np_after[2:] == np_state[2:]
        assert numpy.array_equal(np_after[1], np_state[1])
        snap = result.snapshot
        assert snap.analysis is a and a.to_dict() == original
        assert snap.score.complete and result.assignments_count == 16
        assert tuple(snap.assignments) == tuple(g.min_sample_id for g in a.groups)
    assert tree(p) == before


def test_process_hash_seed_and_directory(tmp_path):
    src = Path(construction.__file__).resolve().parents[2]
    unit = Path(__file__).resolve().parents[1] / "unit"
    script = """
import sys
sys.path[:0] = sys.argv[1:]
from test_split_allocation import build
from transport_equilibrium.splitting.construction import construct
for a in (build([3,3,2],(4,2,2)), build([1]*12,(6,3,3)),
          build([1]*6,(2,2,2),{"regime":"ababab","pattern":"aabbab"})):
    result = construct(a, attempt=2)
    print(list(result.snapshot.assignments.items()), result.snapshot.score,
          result.path, result.probes, result.deadlocks, result.deadlock_examples)
"""
    outputs = []
    for seed in ("12", "345"):
        folder = tmp_path / seed
        folder.mkdir()
        outputs.append(subprocess.check_output(
            [sys.executable, "-B", "-c", script, str(src), str(unit)],
            env=dict(os.environ, PYTHONHASHSEED=seed), cwd=folder))
    assert outputs[0] == outputs[1]
