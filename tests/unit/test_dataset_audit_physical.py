"""Coverage is independent of detailed issue retention."""

from uuid import uuid4
import json

import pytest

from transport_equilibrium.core.identifiers import ObjectId, ObjectType as T
from transport_equilibrium.datasets.audit_issues import Report


def result(level="full"):
    return Report(ObjectId(T.DATASET, 1), level, 1)


@pytest.mark.parametrize("level", ["quick","standard","full"])
def test_summary(level):
    r = result(level)
    for k in (None, 0, 10):
        r.k = k
        a = r.finish(uuid4())
        assert not a.ok
        assert ("%" in a.summary()) == (level == "full" and k == 10)
        assert a.counts.blocked_samples == (k or 0 if level == "full" else 0)
        assert level.upper() in a.summary() and "FAILED" in repr(a)


def test_partial():
    r = result()
    r.k = 10
    r.outcomes = bytearray(10)
    for i in range(6):
        r.cover(i, i != 3)
    with pytest.raises(AssertionError):
        r.cover(3, True)
    for key in r.required:
        r.passed(key)
    for key in ("samples","graphs","blocks","networks"):
        r.add(key, "ERROR", "defect")
    r.add("samples", "ROW_READ_FAILED", "read", blocked=True)
    a = r.finish(uuid4())
    assert a.checks.samples == "failed"
    assert not a.ok and a.truncated and len(a.errors) == 1
    assert "60.00%" in a.summary() and "50.00%" in a.summary() and "Errors 5" in a.summary()
    assert "Omitted 4" in a.summary()
    doc = a.to_dict()
    assert json.loads(json.dumps(doc, allow_nan=False)) == doc
    doc["errors"].clear()
    assert a.to_dict()["errors"]


def test_false_success():
    r = result()
    r.k = 1
    r.outcomes = bytearray(1)
    for group in r.required:
        r.passed(group)
    assert not r.finish(uuid4()).ok
    r.cover(0, True)
    assert not r.finish(uuid4()).ok
    r.dataset_hash = r.publication_hash = "1"*64
    assert r.finish(uuid4()).ok
    r.add("blocks", "BLOCK_HASH_MISMATCH", "bad digest")
    assert not r.finish(uuid4()).ok
