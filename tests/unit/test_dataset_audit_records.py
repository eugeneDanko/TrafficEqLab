"""Audit severity, coverage and bounded retention."""

import json
from uuid import uuid4

import pytest

from transport_equilibrium.core.identifiers import ObjectId, ObjectType as T
from transport_equilibrium.datasets import AuditChecks, AuditCounts, AuditIssue, DatasetAudit
from transport_equilibrium.datasets.audit_issues import Report

DS = ObjectId(T.DATASET, 1)


def test_partial():
    r = Report(DS, "standard", 1)
    for stage in r.required[:-1]:
        r.passed(stage)
    a = r.finish(uuid4())
    assert isinstance(a, DatasetAudit) and isinstance(a.counts, AuditCounts) and isinstance(a.checks, AuditChecks)
    assert a.checks.dependencies == "blocked" and not a.ok and not a.errors
    assert a.checks.samples == "skipped" and a.counts.expected_samples is None


def test_priority():
    r = Report(DS, "quick", 1)
    for stage in r.required:
        r.passed(stage)
    r.add("files", "WARN", "advisory", warning=True)
    assert r.finish(uuid4()).ok
    for i in range(15432, 0, -1):
        r.add("files", "FAIL", "bad", ObjectId(T.SAMPLE, i))
        assert len(r.entries) == 1
    r.passed("files")
    a = r.finish(uuid4())
    assert a.checks.files == "failed" and not a.ok
    assert a.errors[0].object_id.number == 1 and not a.warnings
    assert (a.counts.error_count, a.counts.warning_count, a.omitted_issues, a.truncated) == (15432, 1, 15432, True)


def test_deep_immutable():
    data = {"source":[DS]}
    r = Report(DS, "standard", 10**400)
    r.add("files", "FAIL", "bad", expected=data)
    a = r.finish(uuid4())
    data["source"].clear()
    issue, = a.errors
    assert isinstance(issue, AuditIssue) and issue.expected["source"] == (DS,)
    with pytest.raises(TypeError):
        issue.expected["source"] = ()
    with pytest.raises(AttributeError):
        a.counts.error_count = 0
    obj = a.to_dict()
    assert json.loads(json.dumps(obj, allow_nan=False)) == obj
    obj["errors"][0]["expected"].clear()
    assert a.to_dict()["errors"][0]["expected"] == {"source":["DS-0001"]}
    assert "FAILED" in repr(a) and len(repr(a)) < 180
    with pytest.raises(ValueError):
        r.add("files", "FAIL", "bad", actual=float("nan"))
