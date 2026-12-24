"""Bound identity and series coverage, independent of any database."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from transport_equilibrium.core.hashing import content_hash
from transport_equilibrium.experiments import (
    DesignError, compile_design, iter_condition_checks, validate_conditions,
)
from transport_equilibrium.experiments import combination, identity


def sample_payload():
    settings = dict(
        model=dict(architecture="edge-v1", scheme={"version": 1, "hidden_dim": 8},
                   adapter="graph-v1", output={"unit": "veh/h"}, requirements={"warnings": ["example"]}),
        preprocessing="identity", training={"epochs": 4}, evaluation={"partition": "val"},
        data={"split_id": "SPL-0001", "dataset_hash": "0"*64},
    )
    registration = dict(project_id="00000000-0000-4000-8000-000000000001", dataset_id="DS-0001",
                        split_id="SPL-0001", membership_hash="a"*64, split_hash="b"*64,
                        publication_hash="c"*64, created_at="2026-01-01T00:00:00Z")
    spec = dict(fields=["t0", "capacity"], version=1)
    return identity.bound_condition(settings, registration, spec)


def test_exact_condition_hash_domain_and_exclusions():
    condition = sample_payload()
    before = deepcopy(condition)
    value = identity.condition_hash(condition)
    assert condition == before
    assert set(condition) == {"data", "model", "representation", "training", "evaluation", "versions"}
    assert "dataset_hash" not in condition["data"]
    assert condition["model"] == dict(architecture="edge-v1", scheme={"version": 1, "hidden_dim": 8})
    assert condition["representation"] == dict(adapter="graph-v1", preprocessing="identity",
                                               data_spec={"fields": ["t0", "capacity"], "version": 1},
                                               output_spec={"unit": "veh/h"})
    condition["data"].pop("created_at")
    assert value == content_hash("experiment-condition", condition, version=1)
    condition["data"].update(reused=True, created_at="2027-01-01T00:00:00Z")
    assert value == identity.condition_hash(condition)


@pytest.mark.parametrize(("section", "key", "changed"), [
    ("data", "project_id", "00000000-0000-4000-8000-000000000002"),
    ("data", "membership_hash", "d"*64), ("data", "split_id", "SPL-0002"),
    ("data", "publication_hash", "1"*64), ("model", "architecture", "mpnn-v1"),
    ("model", "scheme", {"version": 1, "hidden_dim": 9}),
    ("representation", "adapter", "flat-v1"), ("representation", "preprocessing", "standardize"),
    ("representation", "data_spec", {"version": 2}), ("representation", "output_spec", {"unit": "1"}),
    ("training", "epochs", 5), ("evaluation", "partition", "test"), ("versions", "evaluation", 2),
])
def test_effective_inputs_change_identity(section, key, changed):
    condition = sample_payload()
    before = identity.condition_hash(condition)
    condition[section][key] = changed
    assert identity.condition_hash(condition) != before


def test_bad_limit_and_validation_of_zero_cases():
    result = compile_design(condition={})
    with pytest.raises(TypeError):
        validate_conditions({}, project=None)
    with pytest.raises(DesignError, match="invalid_limit"):
        validate_conditions(result, project=None, limit=False)
    assert list(iter_condition_checks(result, project=None, limit=0)) == []
    preview = validate_conditions(result, project=None, limit=0)
    assert preview.processed == 0 and not preview.complete and not preview.ok
    full = validate_conditions(result, project=None)
    assert full.complete and full.failed == 1 and not full.ok
    with pytest.raises(ValueError):
        full.require()


def test_mismatched_zip_does_not_materialize_diagnostic(monkeypatch):
    labels = {str(i): i for i in range(10)}
    axes = {f"x{i}": {"$vary": labels} for i in range(6)}
    result = compile_design(condition=axes, design=dict(
        combinations=dict(A={"grid": list(axes)}, B={"grid": list(axes)[:-1]}, R={"zip": ["@A", "@B"]}),
        result="@R"))

    def fail(*args):
        pytest.fail("expanded a Cartesian key space")

    monkeypatch.setattr(combination.Product, "__iter__", fail)
    for limit in (None, 1):
        report = validate_conditions(result, project=None, limit=limit)
        assert not report.complete and not report.ok and report.processed == 0
        problem, = report.to_dict()["errors"]
        assert problem["stage"] == "validate" and problem["reason"] == "zip_keys"
        assert problem["case_index"] == 0 and problem["group_path"] == []
        with pytest.raises(ValueError):
            report.require()


def test_independent_stream_does_not_look_ahead(monkeypatch):
    labels = {str(i): i for i in range(10)}
    axes = {f"x{i}": {"$vary": labels} for i in range(6)}
    result = compile_design(condition=axes, design=dict(combinations=dict(R={"grid": list(axes)}), result="@R"))
    original = combination.Case
    visited = 0

    def counted(*args):
        nonlocal visited
        visited += 1
        assert visited <= 5
        return original(*args)

    def fail(*args):
        pytest.fail("premature validation")

    monkeypatch.setattr(combination, "Case", counted)
    monkeypatch.setattr(type(result), "validate", fail)
    monkeypatch.setattr(type(result), "case_count", property(fail))
    stream = iter_condition_checks(result, project=None, limit=5)
    assert visited == 0
    assert next(stream).case_index == 0 and visited == 1
    assert [row.case_index for row in stream] == [1, 2, 3, 4]
    assert visited == 5


def test_unexpected_error_not_a_source_failure():
    def broken(split_id):
        raise RuntimeError("implementation error")

    request = dict(data={"split_id": "SPL-0001"}, model={"architecture": "edge-v1"}, training={"epochs": 2})
    with pytest.raises(RuntimeError, match="implementation error"):
        validate_conditions(compile_design(condition=request), project=SimpleNamespace(splits=SimpleNamespace(load=broken)))
