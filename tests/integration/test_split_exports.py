"""Explicit work area, no overwrites and no dependency on plotting for JSON."""

from dataclasses import replace
import builtins

import pytest

pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("networkx")

from test_split_package import prepared_split, case, tree
from transport_equilibrium.core.exceptions import ProjectPathError
from transport_equilibrium.core.identifiers import ObjectId
from transport_equilibrium.splitting import SplitSpec, render_audit
from transport_equilibrium.splitting.construction import EqualSizeEvidence
from transport_equilibrium.storage import CorruptPackage, PublicationConflict


def test_export_attempt(case, monkeypatch):
    p,v,a = case
    root = p.context.paths.project_root
    for bad in ("..", "x/y", "x\\y", "CON", "C:temp", "x."):
        with pytest.raises(ProjectPathError):
            p.splits.export_attempt(v,audit=a,attempt_key=bad,render=False)
    real = builtins.__import__

    def no_plots(name,*args,**kw):
        if name.split(".")[0] == "matplotlib":
            raise ModuleNotFoundError("unavailable",name="matplotlib")
        return real(name,*args,**kw)

    monkeypatch.setattr(builtins, "__import__", no_plots)
    with pytest.raises(ModuleNotFoundError):
        render_audit(a)
    with pytest.raises(ModuleNotFoundError):
        p.splits.export_attempt(v,audit=a,attempt_key="optional")
    assert not (root/"data/work/splitting/optional").exists()
    result = p.splits.export_attempt(v,audit=a,attempt_key="ok",render=False)
    assert p.splits.load_attempt(attempt_key="ok") == result
    assert not result.rendered
    before = tree(p)
    with pytest.raises(PublicationConflict):
        p.splits.export_attempt(v,audit=a,attempt_key="ok",render=False)
    assert before == tree(p)
    foreign = root/"data/work/splitting/foreign"
    foreign.mkdir()
    (foreign/"x").write_bytes(b"keep")
    with pytest.raises(PublicationConflict):
        p.splits.export_attempt(v,audit=a,attempt_key="foreign",render=False)
    assert (foreign/"x").read_bytes() == b"keep"
    path = root/"data"/result.relative_path/"audit.json"
    path.write_bytes(b"{}")
    with pytest.raises(CorruptPackage):
        p.splits.load_attempt(attempt_key="ok")


def test_typed_blocked_and_failed(case):
    p,v,a = case
    for strategy in ("unseen_topology", "unseen_demand"):
        s = SplitSpec("negative", v.dataset_id, strategy, 42, counts=dict(train=7,val=3,test=2))
        preview = p.splits.preview(s)
        audit = p.splits.audit(preview)
        assert not audit.can_publish and audit.status == "blocked"
        original = p.splits.export_attempt(preview,audit=audit,attempt_key=strategy,render=False)
        loaded = p.splits.load_attempt(attempt_key=strategy)
        assert loaded.preview == preview and loaded == original
        if strategy == "unseen_topology":
            assert isinstance(loaded.preview.issues[0].group_examples[0],ObjectId)
        else:
            assert isinstance(loaded.preview.issues[0].actual,EqualSizeEvidence)
    forged = replace(v, preview_hash="0"*64)
    failed = p.splits.audit(forged)
    assert failed.status == "failed"
    original = p.splits.export_attempt(forged,audit=failed,attempt_key="failed",render=False)
    assert p.splits.load_attempt(attempt_key="failed") == original
