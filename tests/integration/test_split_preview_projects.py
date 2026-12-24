from pathlib import Path
import json
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("networkx")

from test_split_analysis import p, template, spec, tree
from transport_equilibrium import Project
from transport_equilibrium.splitting import service
from transport_equilibrium.storage import CorruptPackage, Storage


def test_four_policies_and_unavailable_arrays(p, tmp_path, monkeypatch):
    root = p.context.paths.project_root
    for folder in (root/"data").iterdir():
        if folder.name != "datasets":
            folder.rename(tmp_path/folder.name)
    before = tree(p)
    resolve = Storage.resolve

    def guard(self, root, address):
        assert root == "data" and str(address).startswith("datasets/")
        return resolve(self, root, address)

    monkeypatch.setattr(Storage, "resolve", guard)
    ids = p.datasets.load("DS-0001").sample_ids
    for strategy, kw in (("random_problem", {}), ("unseen_demand", {}),
                         ("unseen_network", {"allow_demand_overlap":True}), ("unseen_topology", {})):
        request = spec(strategy, **kw)
        if strategy == "unseen_network":
            from transport_equilibrium.splitting import SplitSpec
            request = SplitSpec("net","DS-0001",strategy,42,allow_demand_overlap=True,
                                counts=dict(train=16,val=8,test=8))
        preview = p.splits.preview(request)
        if strategy == "unseen_topology":
            assert preview.status == "infeasible" and not preview.partitions
            continue
        assert preview.status == "candidate_found" and preview.score.feasible
        assert tuple(sorted(sum(preview.partitions.values(), ()), key=lambda v:v.number)) == tuple(ids)
        assert preview.labels[0] == preview.labels[16]
        for part, members in preview.partitions.items():
            assert members == tuple(i for i, g in zip(ids, preview.labels) if preview.assignments[g] == part)
    assert tree(p) == before


def test_portable_and_repeatable(p, tmp_path, monkeypatch):
    root = p.context.paths.project_root
    copy = shutil.copytree(root, tmp_path/"elsewhere")
    request = spec(seed=2**64-1)
    reference = p.splits.preview(request)
    monkeypatch.setattr(service, "_BATCH_SIZE", 1)
    assert Project.open(copy).splits.preview(request) == reference
    script = """
import sys, json
sys.path.insert(0,sys.argv[1])
from transport_equilibrium import Project
from transport_equilibrium.splitting import SplitSpec
spec=SplitSpec('test','DS-0001','random_problem',2**64-1,counts=dict(train=24,val=4,test=4))
print(json.dumps(Project.open(sys.argv[2]).splits.preview(spec).to_dict(),allow_nan=False))
"""
    raw = subprocess.check_output([sys.executable, "-I", "-B", "-c", script,
                                   str(Path(service.__file__).resolve().parents[2]), str(copy)], cwd=tmp_path)
    assert json.loads(raw) == reference.to_dict()


def test_source_changed_during_search(p, monkeypatch):
    make = service.make_preview

    def changed(*args):
        result = make(*args)
        path = next((p.context.paths.project_root/"data"/"datasets").rglob("*.npy"))
        with path.open("ab") as out:
            out.write(b"!")
        return result

    monkeypatch.setattr(service, "make_preview", changed)
    with pytest.raises(CorruptPackage):
        p.splits.preview(spec())
