"""EXP-001.2.1: concrete active values with replayable case provenance."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import subprocess
import sys

import pytest

from transport_equilibrium.core.hashing import canonical_bytes, content_hash
from transport_equilibrium.experiments import (
    Case, CombinationResult, DesignError, SelectedCondition, compile_design,
    iter_selected_conditions, resolver,
)
from transport_equilibrium.experiments import combination


TASKS = Path(__file__).resolve().parents[2] / "docs/tasks"
DATA = json.loads((TASKS / "EXP-001.2.1.examples.json").read_bytes())
REFERENCE = json.loads((TASKS / DATA["reference_file"]).read_bytes())
SOURCES = {item["name"]: item for item in REFERENCE["examples"]}


def compile_item(item):
    return compile_design(condition=item["condition"], design=item["design"])


def documents(result, **kwargs):
    return [row.to_dict() for row in iter_selected_conditions(result, **kwargs)]


def check_rows(result, rows, expected_rows):
    snapshot = result.to_dict()
    digest = content_hash("experiment-design", snapshot, version=1)
    ref = snapshot["design"]["result"] if snapshot["design"] is not None else None
    for index, (case, row) in enumerate(zip(result.iter_cases(), rows, strict=True)):
        assert set(row) == {"condition", "origin"}
        assert row["origin"] == dict(design_hash=digest, result_ref=ref,
                                     case_index=index, **case.to_dict())
    for probe in expected_rows:
        row = rows[probe["case_index"]]
        for key, value in probe.items():
            actual = row["condition"] if key == "condition" else row["origin"][key]
            assert canonical_bytes(actual) == canonical_bytes(value)


@pytest.mark.parametrize("item", DATA["reference_examples"], ids=lambda item: item["name"])
def test_reference_digests_and_positions(item):
    result = compile_item(SOURCES[item["name"]])
    rows = documents(result)
    assert len(rows) == item["count"]
    assert {row["origin"]["design_hash"] for row in rows} == {item["design_hash"]}
    check_rows(result, rows, item["expected_rows"])


@pytest.mark.parametrize("item", DATA["examples"], ids=lambda item: item["name"])
def test_all_selected_examples(item):
    result = compile_item(item)
    rows = documents(result)
    assert len(rows) == len(item["expected_rows"])
    check_rows(result, rows, item["expected_rows"])


def test_same_content_different_source():
    fixed, = documents(compile_item(SOURCES["fixed"]))
    kan, mlp = documents(compile_item(SOURCES["decoder"]))
    assert fixed["condition"] == kan["condition"]
    assert fixed["origin"]["design_hash"] != kan["origin"]["design_hash"]
    assert fixed["origin"]["result_ref"] is None
    assert fixed["origin"]["choices"] == {} and fixed["origin"]["group_path"] == []
    assert kan["condition"]["model"]["adapter"] == mlp["condition"]["model"]["adapter"] == "AUTO"


def expected_series():
    # Build conditions directly from the two permitted series and two training modes.
    for family in ("flat", "het"):
        for rate, batch in ((0.003, 6), (0.001, 12)):
            if family == "flat":
                split, arch = "SPL-0001", "flat-mlp-v1"
                schemes = [dict(hidden_dims=dims, activation=act)
                           for dims in ([32, 16], [16]) for act in ("relu", "silu")]
            else:
                split, arch = "SPL-0002", "hetgat-v1"
                schemes = [dict(variant="C", order="VR", all_bpr=True, hidden_dim=dim, decoder=dec)
                           for dim in (32, 16, 8) for dec in ("kan", "mlp")]
            for scheme in schemes:
                yield dict(data=dict(split_id=split), evaluation=dict(partition="val"),
                           training=dict(epochs=8, learning_rate=rate, batch_size=batch),
                           model=dict(architecture=arch, adapter="AUTO", scheme=scheme))


def test_independent_series_and_reused_groups():
    item = deepcopy(SOURCES["nested"])
    expected = [canonical_bytes(c) for c in expected_series()]
    rows = documents(compile_item(item))
    assert [canonical_bytes(r["condition"]) for r in rows] == expected
    design = item["design"]
    design["combinations"]["Groups"] = {"Right": "@C6", "Left": "@C6"}
    design["combinations"]["Both"] = {"zip": ["@Groups", "@Groups"]}
    for ref in ("@Groups", "@Both"):
        design["result"] = ref
        result = compile_item(item)
        combined = documents(result)
        check_rows(result, combined, [])
        assert [canonical_bytes(r["condition"]) for r in combined] == expected * 2
        assert len(set(expected)) == 20
        assert [r["origin"]["group_path"] for r in combined] == [
            [side, *row["origin"]["group_path"]] for side in ("Left", "Right") for row in rows]
        assert len({canonical_bytes(r["origin"]["group_path"]) for r in combined}) == 40


def test_identical_labels_at_three_levels_and_json_types():
    values = [0, False, 1, 1.0, None, {"a.b": [False, 0]}]
    condition = {"x": {"$vary": {"same": {"x": {"$vary": {"same": {
        "x": {"$vary": {"same": values}}}}}}}}}
    field = "x[same].x[same].x"
    design = {"combinations": {"A": {"grid": [field]}}, "result": "@A"}
    row, = documents(compile_design(condition=condition, design=design))
    assert row["origin"]["choices"] == {"x": "same", "x[same].x": "same", field: "same"}
    actual = row["condition"]["x"]["x"]["x"]
    assert canonical_bytes(actual) == canonical_bytes(values)
    assert list(map(type, actual)) == [int, bool, int, float, type(None), dict]


@pytest.mark.parametrize("item", DATA["invalid_examples"], ids=lambda item: item["name"])
def test_errors_and_successful_prefix(item):
    result = compile_item(item)
    expected = item["expected"]
    assert documents(result, limit=0) == []
    prefix = expected.get("prefix", [])
    if prefix:
        first, = documents(result, limit=1)
        assert first["condition"] == prefix[0]["condition"]
        assert first["origin"]["group_path"] == prefix[0]["group_path"]
    if "case_count" in expected:
        result.validate()
        assert result.case_count == expected["case_count"]
    stream = iter_selected_conditions(result)
    for probe in prefix:
        assert next(stream).to_dict()["condition"] == probe["condition"]
    with pytest.raises(DesignError) as caught:
        next(stream)
    details = caught.value.to_dict()
    for key, value in expected.items():
        if key not in ("prefix", "case_count"):
            assert details[key] == value
    if expected["stage"] == "resolve":
        assert details["result_ref"] == item["design"]["result"]
    else:
        with pytest.raises(DesignError) as structural:
            list(result.iter_cases())
        assert details == structural.value.to_dict()


@pytest.mark.parametrize("item", DATA["defensive_examples"], ids=lambda item: item["name"])
def test_defensive_choices(item):
    case = Case(item["choices"], (("A", "B"),))
    with pytest.raises(DesignError) as caught:
        resolver._select(item["condition"], case, case_index=4, result_ref="@C")
    details = caught.value.to_dict()
    assert details["group_path"] == [["A", "B"]]
    assert details["result_ref"] == "@C" and details["case_index"] == 4
    for key, value in item["expected"].items():
        assert details[key] == value
    if details["reason"] == "unknown_choice":
        assert details["choice"] == "B"


def test_first_active_error_precedes_unused_then_unicode():
    axis = {"$vary": {"z": 1, "A": 0}}
    result = compile_design(condition={"z": axis, "b": axis, "a": axis},
                            design={"combinations": {"R": {"grid": ["z"]}}, "result": "@R"})
    case = Case({"z": "A", "d": "bad", "c": "bad"}, ())
    for condition, reason, field in ((result.to_dict()["condition"], "unresolved_variation", "a"),
                                     ({"z": axis}, "unused_choice", "c")):
        with pytest.raises(DesignError) as err:
            resolver._select(condition, case, case_index=0, result_ref="@R")
        assert (err.value.reason, err.value.field) == (reason, field)


@pytest.mark.parametrize("limit", [True, False, -1, 1.0, "0"])
def test_limit_and_type(limit):
    result = compile_item(SOURCES["fixed"])
    with pytest.raises(DesignError) as error:
        iter_selected_conditions(result, limit=limit)
    assert (error.value.stage, error.value.reason) == ("validate", "invalid_limit")
    with pytest.raises(TypeError, match="CombinationResult"):
        iter_selected_conditions(next(result.iter_cases()))


def test_snapshot_isolation_and_independent_iterators():
    source = deepcopy(SOURCES["nested"])
    result = compile_item(source)
    baseline = documents(result)
    first, second = iter_selected_conditions(result), iter_selected_conditions(result)
    saved = next(first)
    assert isinstance(saved, SelectedCondition)
    with pytest.raises(FrozenInstanceError):
        saved._document = b"{}"
    copy = saved.to_dict()
    copy["origin"]["group_path"][0].clear()
    copy["origin"]["choices"].clear()
    copy["condition"]["model"]["scheme"]["hidden_dims"].append(999)
    source["condition"]["model"]["$vary"]["MLP"]["scheme"]["hidden_dims"]["$vary"]["large"].clear()
    source["design"]["combinations"].clear()
    result.to_dict()["condition"].clear()
    assert saved.to_dict() == baseline[0]
    assert [r.to_dict() for r in first] == baseline[1:]
    assert [r.to_dict() for r in second] == documents(result) == baseline
    assert result.to_dict()["condition"] == SOURCES["nested"]["condition"]


def test_prefix_work_for_million(monkeypatch):
    condition = {f"x{i}": {"$vary": {str(n): n for n in range(10)}} for i in range(6)}
    result = compile_design(condition=condition, design={
        "combinations": {"R": {"grid": list(condition)}}, "result": "@R"})
    assert result.case_count == 10**6
    calls = dict(snapshot=0, digest=0, case=0, select=0)
    original_snapshot = CombinationResult.to_dict
    original_hash = resolver.content_hash
    original_select = resolver._select
    original_case = combination.Case

    def snapshot(*args):
        calls["snapshot"] += 1
        return original_snapshot(*args)

    def digest(*args, **kwargs):
        calls["digest"] += 1
        return original_hash(*args, **kwargs)

    def leaf(*args):
        calls["case"] += 1
        assert calls["case"] <= 5, "read the sixth case"
        return original_case(*args)

    def select(*args, **kwargs):
        calls["select"] += 1
        return original_select(*args, **kwargs)

    def forbidden(*args):
        pytest.fail("unexpected full validation")

    monkeypatch.setattr(CombinationResult, "validate", forbidden)
    monkeypatch.setattr(CombinationResult, "case_count", property(forbidden))
    monkeypatch.setattr(CombinationResult, "to_dict", snapshot)
    monkeypatch.setattr(resolver, "content_hash", digest)
    monkeypatch.setattr(resolver, "_select", select)
    monkeypatch.setattr(combination, "Case", leaf)
    assert documents(result, limit=0) == [] and calls["case"] == 0
    rows = documents(result, limit=5)
    assert [row["condition"]["x5"] for row in rows] == list(range(5))
    assert calls == dict(snapshot=1, digest=1, case=5, select=5)
    print("Selected 5/1000000", calls)


def test_large_zip_error_keeps_lazy_differences(monkeypatch):
    condition = {f"x{i}": {"$vary": {str(n): n for n in range(10)}} for i in range(6)}
    result = compile_design(condition=condition, design={
        "combinations": {"A": {"grid": list(condition)}, "B": {"grid": list(condition)[:-1]},
                         "R": {"zip": ["@A", "@B"]}}, "result": "@R"})

    def forbidden(*args):
        pytest.fail("expanded a Cartesian key space")

    monkeypatch.setattr(combination.Product, "__iter__", forbidden)
    with pytest.raises(DesignError, match="zip_keys") as caught:
        next(iter_selected_conditions(result, limit=1))
    assert caught.value.stage == "validate"


def test_reordered_source_in_isolated_process(tmp_path):
    result = compile_item(SOURCES["nested"])
    reordered = json.loads(json.dumps(result.to_dict()), object_pairs_hook=lambda pairs: dict(reversed(pairs)))
    program = """
import json, sys
from transport_equilibrium.experiments import compile_design, iter_selected_conditions
def guard(event, args):
    if event in ('open', 'sqlite3.connect'):
        raise AssertionError(event)
sys.addaudithook(guard)
result = compile_design(**json.loads(sys.argv[1]))
rows = [r.to_dict() for r in iter_selected_conditions(result)]
assert not {'torch', 'numpy', 'h5py', 'networkx'}.intersection(sys.modules)
print(json.dumps(rows, allow_nan=False))
"""
    data = subprocess.check_output([sys.executable, "-I", "-B", "-c", program, json.dumps(reordered)],
                                   cwd=tmp_path)
    assert canonical_bytes(json.loads(data)) == canonical_bytes(documents(result))
    assert list(tmp_path.iterdir()) == []
