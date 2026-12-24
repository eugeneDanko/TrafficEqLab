"""EXP-001.3 planning from real metadata, using disposable published splits only."""

from collections import Counter
from dataclasses import FrozenInstanceError, replace
import json
import subprocess
import sys

import pytest

from test_experiment_validation import SplitService, grid, pair, reference, settings, tree
from transport_equilibrium.core.hashing import canonical_bytes, content_hash
from transport_equilibrium.experiments import (
    Repetitions, ResolvedCondition, RunSpecification, compile_design,
    iter_run_specifications, repetitions, validate_conditions,
)


THREE = Repetitions(count=3, parent_seed=42)
MAX = 2**64 - 1


def planned(report, repeats=THREE):
    return list(iter_run_specifications(report, repetitions=repeats))


def test_nested_decoder_and_repeated_paths(pair, monkeypatch):
    project, _ = pair
    before = tree(project)
    decoder = validate_conditions(reference("decoder"), project=project)
    result = reference("nested")
    nested = validate_conditions(result, project=project)
    design = result.to_dict()
    design["design"]["combinations"]["Groups"] = dict(Left="@C6", Right="@C6")
    design["design"]["result"] = "@Groups"
    twice = validate_conditions(compile_design(**design), project=project)

    def forbidden(*args, **kwargs):
        pytest.fail("No split reload or seed derivation during expansion")

    monkeypatch.setattr(SplitService, "load", forbidden)
    monkeypatch.setattr(repetitions, "child_seed", forbidden)
    for report, total in ((decoder, 6), (nested, 60), (twice, 120)):
        runs = planned(report)
        assert len(runs) == total
        assert len({r.run_hash for r in runs}) == min(total, 60)
        assert len({r.group_path for r in runs}) == total // 3
        conditions = report.require()
        for i, run in enumerate(runs):
            assert isinstance(run, RunSpecification) and isinstance(run.condition, ResolvedCondition)
            assert (run.case_index, run.repetition_index) == divmod(i, 3)
            assert (run.model_seed, run.shuffle_seed) == THREE.pairs[i % 3]
            assert run.condition == conditions[i // 3] and run.condition is runs[i - i % 3].condition
            assert run.to_dict()["group_path"] == run.condition.to_dict()["origin"]["group_path"]
            assert run.condition.status == "UNVERIFIED" and not run.test_authorized
        if report is nested:
            assert runs[0].group_path == (("S1", "A"), ("large", "relu"))
            models = [r.condition.to_dict()["condition"]["model"] for r in runs]
            assert Counter(m["architecture"] for m in models) == {"flat-mlp-v1": 24, "hetgat-v1": 36}
            assert all(m["scheme"]["variant"] == "C" for m in models if m["architecture"] == "hetgat-v1")
        if report is twice:
            for left, right in zip(runs[:60], runs[60:], strict=True):
                assert left.run_hash == right.run_hash and left.group_path != right.group_path
    assert tree(project) == before


def test_only_first_spec_built_and_no_copy_per_repeat(pair, monkeypatch):
    project, _ = pair
    report = validate_conditions(reference("decoder"), project=project)
    created = 0

    def counted(**kwargs):
        nonlocal created
        created += 1
        return RunSpecification(**kwargs)

    monkeypatch.setattr(repetitions, "RunSpecification", counted)
    stream = iter_run_specifications(report, repetitions=Repetitions(pairs=[(i, 7) for i in range(1000)]))
    assert created == 0
    first = next(stream)
    assert created == 1 and first.condition._document is report.rows[0]._document
    second = next(stream)
    assert created == 2 and first.condition is second.condition
    assert first.group_path is second.group_path and first.shuffle_seed == second.shuffle_seed == 7
    stream.close()


def test_identity_ignores_path_order_mode_and_repetition_index(pair):
    project, _ = pair
    decoder = validate_conditions(reference("decoder"), project=project)
    fixed = validate_conditions(reference("fixed"), project=project)
    generated = planned(decoder)
    explicit = planned(fixed, Repetitions(pairs=THREE.pairs[::-1]))
    assert [r.run_hash for r in generated[:3]] == [r.run_hash for r in reversed(explicit)]
    assert generated[0].group_path != explicit[-1].group_path
    assert generated[0].seed_source == "derived" and generated[0].parent_seed == 42
    assert explicit[-1].seed_source == "explicit" and explicit[-1].parent_seed is None
    reordered = reference("decoder").to_dict()
    variants = reordered["condition"]["model"]["scheme"]["decoder"]["$vary"]
    variants["Z"] = variants.pop("KAN")
    changed = validate_conditions(compile_design(**reordered), project=project)
    extended = planned(changed, Repetitions(count=4, parent_seed=42))
    assert [r.run_hash for r in extended[4:7]] == [r.run_hash for r in generated[:3]]
    assert [r.run_hash for r in extended[:3]] == [r.run_hash for r in generated[3:]]


def test_admission_rejects_preview_partial_and_failed_series(pair):
    project, _ = pair
    result = reference("decoder")
    request = settings()
    request["training"]["epochs"] = {"$vary": {"A": 1, "B": 2}}
    interrupted = validate_conditions(grid(request, "training.epochs", "training.epochs"), project=project)
    assert interrupted.successful == 1 and interrupted.summary["interrupted"]
    request = settings()
    request["model"] = {"$vary": {"A": {"architecture": "edge-v1"}, "B": {"architecture": "unknown"}}}
    failed = validate_conditions(grid(request, "model"), project=project)
    assert failed.complete and failed.rows[0].ok and failed.failed == 1
    previews = [validate_conditions(result, project=project, limit=i) for i in (0, 1, 2, 20)]
    for report in [interrupted, failed, *previews, *(replace(p, limit=None) for p in previews)]:
        with pytest.raises(ValueError, match="complete, successful"):
            iter_run_specifications(report, repetitions=THREE)
        if report.rows:
            for invalid in (report.rows[0], report.rows[0].resolved, report.rows, report.to_dict()):
                with pytest.raises(TypeError, match="ValidationReport"):
                    iter_run_specifications(invalid, repetitions=THREE)
    full = validate_conditions(result, project=project)
    with pytest.raises(ValueError):
        iter_run_specifications(replace(full, rows=full.rows[:1]), repetitions=THREE)
    with pytest.raises(TypeError, match="Repetitions"):
        iter_run_specifications(full, repetitions=THREE.pairs)


def test_report_summary_bound_to_ordered_rows_including_origin(pair):
    project, _ = pair
    full = validate_conditions(reference("decoder"), project=project)
    partial = validate_conditions(reference("nested"), project=project, limit=2)
    assert full.ok and len(full.rows) == len(partial.rows) == 2 and partial.successful == 2
    assert "_rows_digest" not in full.summary and "_rows_digest" not in full.to_dict()
    first, second = full.rows
    row = first.to_dict()
    row["origin"]["group_path"] = ["other"]
    altered = replace(first, _document=canonical_bytes(row))
    assert altered.resolved.condition_hash == first.resolved.condition_hash
    for rows in (partial.rows, full.rows[::-1], (first, first), (altered, second)):
        mixed = replace(full, rows=rows)
        assert not mixed.ok and not mixed.complete
        with pytest.raises(ValueError):
            mixed.require()
        with pytest.raises(ValueError):
            iter_run_specifications(mixed, repetitions=THREE)
    assert planned(replace(full, rows=tuple(replace(r) for r in full.rows))) == planned(full)


def test_uint64_export_isolated_and_test_still_requires_approval(pair):
    project, _ = pair
    request = settings()
    request["evaluation"] = {"partition": {"$vary": {"A": "test", "B": "val"}}}
    report = validate_conditions(grid(request, "evaluation.partition"), project=project)
    test, val = planned(report, Repetitions(pairs=[(MAX, MAX)]))
    assert test.requires_test_approval and not val.requires_test_approval
    assert not test.test_authorized and not val.test_authorized
    assert type(test.model_seed) is type(test.shuffle_seed) is int
    assert test.model_seed == test.shuffle_seed == MAX
    assert test.run_hash == content_hash("experiment-run", dict(
        condition_hash=test.condition_hash, model_seed=str(MAX), shuffle_seed=str(MAX)), version=1)
    original = json.loads(canonical_bytes(test.to_dict()))
    assert original["model_seed"] == original["shuffle_seed"] == "18446744073709551615"
    assert original["condition"]["unverified"] == ["physical arrays and directed edge order"]
    assert original["condition"]["requires_test_approval"] and not original["test_authorized"]
    doc = test.to_dict()
    doc["condition"]["condition"]["evaluation"].clear()
    doc["group_path"].clear()
    assert test.to_dict() == original and report.rows[0].to_dict() == original["condition"]
    with pytest.raises(FrozenInstanceError):
        test.shuffle_seed = 0
    with pytest.raises((TypeError, ValueError), match="_admission"):
        replace(test, model_seed=0)
    derived = planned(report, Repetitions(count=1, parent_seed=MAX))[0]
    assert type(derived.parent_seed) is int and derived.parent_seed == MAX
    assert json.loads(canonical_bytes(derived.to_dict()))["parent_seed"] == str(MAX)


def test_fresh_process_plans_from_metadata_without_backend_or_io(pair):
    project, _ = pair
    report = validate_conditions(reference("fixed"), project=project)
    script = """
import json, sys
from transport_equilibrium.experiments import (
    Repetitions, ValidationReport, ConditionCheck, iter_run_specifications,
)
summary, row = json.load(sys.stdin)
report = ValidationReport((ConditionCheck(row.encode()),), None, summary.encode())
def forbid_io(event, args):
    if event in ("open", "sqlite3.connect"):
        raise AssertionError(event)
sys.addaudithook(forbid_io)
specs = iter_run_specifications(report, repetitions=Repetitions(count=3, parent_seed=42))
print(json.dumps([r.to_dict()["run_hash"] for r in specs]))
assert not {"torch", "numpy", "h5py"}.intersection(sys.modules)
"""
    raw = json.dumps([report._summary.decode(), report.rows[0]._document.decode()])
    proc = subprocess.run([sys.executable, "-I", "-B", "-c", script], input=raw,
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == [r.run_hash for r in planned(report)]
