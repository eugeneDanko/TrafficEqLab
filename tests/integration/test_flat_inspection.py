"""Published split fixtures, also used to exercise the installed CPU pipeline."""

from dataclasses import replace
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("networkx")

from test_dataset_publication import create
from test_dataset_access import tree
from transport_equilibrium.datasets import DatasetSpec
from transport_equilibrium.generation import BprSpec, GraphSpec
from transport_equilibrium.generation.demand import DemandSpec
from transport_equilibrium.generation.series import GenerationRecipe, DemandGroup, GraphGroup
from transport_equilibrium.models import MLPArchitecture
from transport_equilibrium.models.common.adapters import FlatAdapter
from transport_equilibrium.pipelines import inspect_model
from transport_equilibrium.splitting import SplitSpec


def example(root, mode="single"):
    p = create(root)
    graphs = (GraphGroup(GraphSpec("grid", rows=1, cols=3)),)
    profiles = (BprSpec(capacity=60., symmetric=False),)
    if mode == "profile":
        profiles += (BprSpec(capacity=80.),)
    if mode == "shape":
        graphs = tuple(GraphGroup(GraphSpec("grid", rows=r, cols=c)) for r, c in ((2, 3), (3, 2)))
    scale = 8 // (len(graphs)*len(profiles))
    demands = tuple(DemandGroup(DemandSpec("uniform", 10*i, active_pairs=int(i != 0))) for i in range(scale))
    recipe = GenerationRecipe(graphs, profiles, demands, seed=42, block_size=3)
    run = p.generation.start(recipe, request_key="gen").run_id
    ids = p.generation.resume(run).sample_ids
    assert len(ids) == 8
    preview = p.datasets.preview(DatasetSpec("samples", sample_ids=ids))
    ds = p.datasets.publish(preview, request_key="dataset")
    spec = SplitSpec("flat", ds.dataset_id, "random_problem", 42, counts=dict(train=4, val=2, test=2))
    v = p.splits.preview(spec)
    a = p.splits.audit(v)
    assert a.can_publish, a.summary()
    result = p.splits.publish(v, audit=a, request_key="split")
    return p, p.splits.load(result.split_id)


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    return example(tmp_path_factory.mktemp("flat"))


@pytest.mark.parametrize("mode", ["single", "profile", "shape"])
def test_inspection_without_physical_reads(tmp_path, mode, monkeypatch):
    p, split = example(tmp_path, mode)
    before = tree(p)
    monkeypatch.setattr(h5py.h5f, "open", lambda *a, **k: pytest.fail("HDF5"))
    arch = MLPArchitecture()
    for bpr in (False, True):
        scheme = arch.create_scheme(include_bpr=bpr)
        report = inspect_model(split=split, architecture=arch, scheme=scheme, adapter=FlatAdapter())
        if mode == "shape" or mode == "profile" and not bpr:
            assert not report.ok and report.status == "INCOMPATIBLE"
            issue = report.issues[0]
            assert issue.expected != issue.actual and issue.sample_id.startswith("SMP-")
            assert issue.partition in ("train", "val", "test")
            assert ("topology" if mode == "shape" else "BPR") in issue.reason
            with pytest.raises(ValueError):
                report.require()
        else:
            assert report.ok and report.status == "UNVERIFIED"
            assert report.data_spec.width == (25 if bpr else 9)
    with pytest.raises(ValueError):
        inspect_model(split=split, architecture=arch, scheme=scheme, adapter=object())
    with pytest.raises(ValueError):
        inspect_model(split=replace(split, val=split.train), architecture=arch, scheme=scheme)
    forged = replace(split, registration=replace(split.registration, split_hash="0"*64))
    with pytest.raises(ValueError):
        inspect_model(split=forged, architecture=arch, scheme=scheme)
    assert tree(p) == before


def test_scheme_is_lightweight():
    code = """
import sys
from transport_equilibrium.models import MLPArchitecture
from transport_equilibrium.pipelines import inspect_model
arch = MLPArchitecture()
assert arch.get_requirements(arch.create_scheme()).fixed_topology
assert not set(('torch', 'h5py', 'numpy')).intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code], check=True)
    s = MLPArchitecture.create_scheme()
    for bad in (dict(version=True), dict(hidden_dims=[12]), dict(hidden_dims=(False,)),
                dict(include_bpr=1), dict(activation="bad")):
        with pytest.raises(ValueError):
            s.replace(**bad)
