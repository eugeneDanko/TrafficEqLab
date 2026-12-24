from dataclasses import replace
from fractions import Fraction
from uuid import UUID
import json

import pytest

pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("networkx")

from test_split_analysis import p, template, spec, tree, change
from transport_equilibrium.core.identifiers import ObjectId, ObjectType
from transport_equilibrium.datasets import Dataset, DatasetSpec
from transport_equilibrium.splitting import SplitSpec, preview, service
from transport_equilibrium.splitting.identity import assignment_hash, report_hash, specification_hash
from transport_equilibrium.storage import CorruptPackage, Storage


def signed(v):
    digest = assignment_hash(v.source_hash, v.specification_hash, v.labels,
                             v.assignments, v.partitions)
    v = replace(v, assignment_hash=digest)
    return replace(v, preview_hash=report_hash("split-preview", v, "preview_hash"))


def test_independent_readonly(p, tmp_path, monkeypatch):
    s = spec(stratify_by=("family","regime"), fixed_factors=("family",), varying_factors=("nodes",))
    values = [p.splits.preview(request) for request in (
        s, spec("unseen_demand"), SplitSpec("net","DS-0001","unseen_network",42,
        counts=dict(train=16,val=8,test=8),allow_demand_overlap=True))]
    blocked = p.splits.preview(spec("unseen_topology"))
    root = p.context.paths.project_root
    for folder in (root/"data").iterdir():
        if folder.name != "datasets":
            folder.rename(tmp_path/folder.name)
    before = tree(p)

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected search or analysis")

    resolve = Storage.resolve

    def guard(self, root, address):
        assert root == "data" and str(address).startswith("datasets/")
        return resolve(self, root, address)

    monkeypatch.setattr(Storage, "resolve", guard)
    monkeypatch.setattr(preview, "find_candidate", forbidden)
    monkeypatch.setattr(service, "group", forbidden)
    for v in values:
        audit = p.splits.audit(v)
        assert audit.can_publish and audit.status == "passed" and audit == p.splits.audit(v)
        assert len(audit.intersections) == 15
        assert audit.intersections["sample_id"]["matrix"][0][0] == len(v.partitions["train"])
        assert audit.measurements["j"] == v.score.j
        assert audit.distributions["val"]["od_density"] is None
        assert sum(sum(x.values()) for x in audit.distributions["train"]["regime_pattern"].values()) == len(v.partitions["train"])
        with pytest.raises(TypeError):
            audit.intersections["sample_id"]["matrix"] = ()
        assert not replace(audit, distributions={}).can_publish
        assert json.loads(json.dumps(audit.to_dict(), allow_nan=False))["can_publish"]
    audit = p.splits.audit(blocked)
    assert audit.status == "blocked" and not audit.can_publish
    assert tree(p) == before


def test_forgery_even_with_new_hashes(p):
    v = p.splits.preview(spec(stratify_by=("regime",)))
    train, val = v.partitions["train"], v.partitions["val"]
    x, y = train[0], val[0]
    swapped = dict(v.partitions, train=tuple(sorted(train[1:]+(y,), key=lambda i:i.number)),
                   val=tuple(sorted(val[1:]+(x,), key=lambda i:i.number)))
    a = p.splits.audit(signed(replace(v, partitions=swapped)))
    assert not a.can_publish and "FORBIDDEN_OVERLAP" in a.issue_counts
    assert "GROUP_SPLIT" in a.issue_counts and "PREVIEW_HASH" not in a.issue_counts
    invalid = spec(fixed_factors=("nodes",))
    bad_spec = replace(v, spec=invalid, specification_hash=specification_hash(invalid,v.version,v.limits))
    assert "FACTOR" in p.splits.audit(signed(bad_spec)).issue_counts

    for variant, reason in (
        (replace(v, labels=v.labels[:-1]), "GROUP_LABELS"),
        (replace(v, assignments=dict(list(v.assignments.items())[1:])), "GROUP_ASSIGNMENTS"),
        (replace(v, partitions=dict(v.partitions, train=train[::-1])), "SAMPLE_ORDER"),
        (replace(v, partitions=dict(v.partitions, train=train[1:]+(y,))), "DUPLICATE_SAMPLE"),
        (replace(v, partitions=dict(v.partitions, train=train[:-1])), "MISSING_SAMPLE"),
        (replace(v, partitions=dict(v.partitions, train=train[:-1]+(ObjectId(ObjectType.SAMPLE,999),))), "FOREIGN_SAMPLE"),
        (replace(v, project_id=UUID(int=0)), "SOURCE"),
        (replace(v, membership_hash="0"*64), "SOURCE"),
        (replace(v, bounds={}), "BOUNDS"),
        (replace(v, score=replace(v.score,j=Fraction(8))), "SCORE"),
        (replace(v, attempts=()), "ALGORITHM"),
    ):
        report = p.splits.audit(signed(variant))
        assert report.status == "failed" and not report.can_publish and reason in report.issue_counts
    for name in ("source_hash", "specification_hash", "assignment_hash", "preview_hash"):
        assert not p.splits.audit(replace(v, **{name:"0"*64})).can_publish


def test_other_dataset_same_length(p):
    v = p.splits.preview(spec())
    ds = p.datasets.load(v.dataset_id)
    request = DatasetSpec("new", sample_ids=tuple(ds.sample_ids), deduplication="sample_id")
    other = p.datasets.publish(p.datasets.preview(request),request_key="new").dataset_id
    assert other != v.dataset_id
    assert "SOURCE" in p.splits.audit(replace(v,dataset_id=other)).issue_counts


@pytest.mark.parametrize("kind", ["metadata","registry","interrupt"])
def test_failed_read(p, monkeypatch, kind):
    v = p.splits.preview(spec())
    original = Dataset.iter_metadata
    closed = []

    def stream(ds, **kwargs):
        try:
            for i, row in enumerate(original(ds, **kwargs)):
                if kind == "metadata" and i == 0:
                    row = replace(row, record=replace(row.record, sample_hash="0"*64))
                yield row
            if kind == "registry":
                change(p, "DELETE FROM dataset_members WHERE sample_number=1")
            if kind == "interrupt":
                raise KeyboardInterrupt
        finally:
            closed.append(True)

    monkeypatch.setattr(Dataset, "iter_metadata", stream)
    with pytest.raises(KeyboardInterrupt if kind == "interrupt" else CorruptPackage):
        p.splits.audit(v)
    assert closed == [True]


def test_consistency_after_rehash(p):
    # Non-integral centers make a zero objective impossible.
    s = SplitSpec("fractional", "DS-0001", "random_problem", 1, size_tolerance_pp=10)
    v = p.splits.preview(s)
    assert v.score.j > 0 and v.stop == "EQUAL_OPTIMUM" and p.splits.audit(v).can_publish
    t, = v.attempts
    for forged in (replace(v, stop="ZERO_OBJECTIVE"), replace(v, stop="UNKNOWN"),
                   replace(v, attempts=(replace(t,stop="UNKNOWN"),)),
                   replace(v, attempts=(replace(t,stop="ZERO_OBJECTIVE"),)),
                   replace(v, attempts=(replace(t,path="general"),)),
                   replace(v, attempts=(replace(t,exact=5000),))):
        assert p.splits.audit(signed(forged)).status == "failed"
    v = p.splits.preview(SplitSpec("fractional", "DS-0001","random_problem",1,
                                  size_tolerance_pp=10, stratify_by=("family",)))
    assert v.score.j > 0 and v.stop == "BUDGET_EXHAUSTED"
    assert p.splits.audit(v).can_publish
    assert "SEARCH_STOP" in p.splits.audit(signed(replace(v,stop="ZERO_OBJECTIVE"))).issue_counts
    fake = replace(v, attempts=tuple(replace(t, stop="UNKNOWN") for t in v.attempts))
    assert "ATTEMPT_STOP" in p.splits.audit(signed(fake)).issue_counts
    assert not p.splits.audit(signed(replace(v, attempts=v.attempts[:1]))).can_publish
