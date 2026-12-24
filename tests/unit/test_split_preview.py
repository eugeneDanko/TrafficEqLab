from dataclasses import replace
from decimal import localcontext
import json

import pytest

from test_split_allocation import build
from transport_equilibrium.splitting.preview import make_preview


def show(a):
    ids = sorted((i for g in a.groups for i in g.sample_ids), key=lambda x: x.number)
    return make_preview(a, ids, ["0"*64]*len(ids))


def test_preview_identity_and_json():
    a = build([1]*6, (2,)*3, {"family": "ababab"})
    def with_seed(seed):
        return type(a.spec)("test", a.dataset_id, "random_problem", seed,
                            counts=a.spec.counts, stratify_by=a.spec.stratify_by)

    a = replace(a, spec=with_seed(2**64-1))
    v = show(a)
    with localcontext() as ctx:
        ctx.prec = 1
        assert show(a) == v
    assert v.status == "candidate_found" and not v.can_publish and len(repr(v)) < 100
    raw = json.loads(json.dumps(v.to_dict(), allow_nan=False))
    assert raw["spec"] == dict(a.spec.to_dict(), seed=str(a.spec.seed))
    assert raw["score"]["j"] == ["0","1"]
    raw["partitions"]["train"].clear()
    assert v.summary()["sizes"]["train"] == 2
    assert v.distribution("family")["train"]["a"]["actual_count"] == 1
    with pytest.raises(ValueError):
        v.distribution("regime")
    with pytest.raises(TypeError):
        v.assignments[v.labels[0]] = "val"
    with pytest.raises(TypeError):
        v.partitions["val"][0] = None
    other = show(replace(a, spec=with_seed(0)))
    assert other.source_hash == v.source_hash and other.specification_hash != v.specification_hash
    assert other.assignment_hash != v.assignment_hash and other.preview_hash != v.preview_hash


def test_no_assignment_on_refusal():
    for a, status in ((build([4]*3,(5,4,3)), "infeasible"),
                      (build([3,3,2],(4,2,2)), "no_candidate_found")):
        v = show(a)
        assert v.status == status and v.score and not v.score.feasible
        assert v.issues and not v.partitions and not v.assignments and not v.labels
        assert v.assignment_hash is None and not v.can_publish
        json.dumps(v.to_dict(), allow_nan=False)
