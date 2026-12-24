"""EXP-001.1 reference documents, path grammar and snapshot boundaries."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import subprocess
import sys

import pytest

from transport_equilibrium.experiments import Case, CombinationResult, DesignError, compile_design


REFERENCE = Path(__file__).resolve().parents[2] / "docs/tasks/EXP-001.1.examples.json"
DOCUMENT = json.loads(REFERENCE.read_text(encoding="utf-8"))
EXAMPLES = {item["name"]: item for item in DOCUMENT["examples"]}


def compile_item(item):
    return compile_design(condition=item["condition"], design=item["design"])


def grid(*fields):
    return {"combinations": {"C": {"grid": list(fields)}}, "result": "@C"}


def test_fixed():
    item = EXAMPLES["fixed"]
    a = compile_item(item)
    b = compile_design(condition=item["condition"])
    assert isinstance(a, CombinationResult) and a == b
    assert a.to_dict()["condition"]["model"]["scheme"]["decoder"] == "kan"
    assert a.to_dict()["design"] is None
    assert a.case_count == item["expected"]["case_count"] == 1
    assert [c.to_dict() for c in a.iter_cases()] == [{"choices": {}, "group_path": []}]
    assert compile_design(condition={"text": "@C", "width": [32, 16]}).case_count == 1
    with pytest.raises(DesignError):
        compile_design(condition=item["condition"], design={})


def test_decoder_snapshot_and_isolation():
    item = deepcopy(EXAMPLES["decoder"])
    result = compile_item(item)
    cases = list(result.iter_cases())
    assert result.case_count == 2 and isinstance(cases[0], Case)
    assert [c.to_dict()["choices"] for c in cases] == item["expected"]["choices"]
    assert [c.to_dict()["group_path"] for c in cases] == item["expected"]["group_paths"]
    source = result.to_dict()
    assert source["condition"]["model"]["scheme"]["decoder"]["$vary"]["KAN"] == "kan"
    for obj in (source, item):
        obj["condition"]["model"]["scheme"]["decoder"]["$vary"].clear()
        obj["design"]["combinations"]["C1"]["grid"].clear()
    leaf = cases[0].to_dict()
    leaf["choices"].clear()
    leaf["group_path"].clear()
    with pytest.raises(TypeError):
        cases[0].choices["model.scheme.decoder"] = "MLP"
    with pytest.raises(FrozenInstanceError):
        cases[0].group_path = ()
    assert list(result.iter_cases()) == cases
    assert result.to_dict()["condition"] == EXAMPLES["decoder"]["condition"]
    assert compile_design(**json.loads(json.dumps(result.to_dict()))) == result


def independent_cases():
    # Directly enumerate only the two allowed series, in the specified order.
    for split, model, width, sizes, option, options in (
        ("S1", "MLP", "hidden_dims", ("large", "small"), "activation", ("relu", "silu")),
        ("S2", "HetGAT", "hidden_dim", ("large", "medium", "small"), "decoder", ("KAN", "MLP")),
    ):
        for mode in ("A", "B"):
            for size in sizes:
                for choice in options:
                    yield dict(group_path=[[split, mode], [size, choice]], choices={
                        "data.split_id": split, "model": model,
                        f"model[{model}].scheme.{width}": size,
                        f"model[{model}].scheme.{option}": choice,
                        "training.learning_rate": mode, "training.batch_size": mode,
                    })


def test_nested_origin_and_order():
    item = EXAMPLES["nested"]
    expected = item["expected"]
    for name, (keys, leaves) in expected["counts"].items():
        result = compile_design(condition=item["condition"], design=dict(item["design"], result="@"+name))
        assert result.validate() is None
        assert len({c.group_path[0] for c in result.iter_cases()}) == keys
        assert result.case_count == len(list(result.iter_cases())) == leaves

    result = compile_item(item)
    rows = [c.to_dict() for c in result.iter_cases()]
    assert rows == list(independent_cases())
    assert len(rows) == expected["case_count"]
    for index, choices, path in zip(expected["example_indices"], expected["example_leaves"],
                                    expected["example_group_paths"], strict=True):
        assert rows[index] == dict(choices=choices, group_path=path)
    source = result.to_dict()
    assert source["design"] == item["design"]
    training = source["condition"]["training"]
    for split, amount in expected["by_split"].items():
        selected = [r for r in rows if r["choices"]["data.split_id"] == split]
        assert len(selected) == amount
        for row in selected:
            choices = row["choices"]
            assert choices["model"] == expected["model_by_split"][split]
            values = [training[k]["$vary"][choices["training."+k]]
                      for k in ("learning_rate", "batch_size")]
            assert values == expected["training_pairs"][row["group_path"][0][1]]


@pytest.mark.parametrize("item", DOCUMENT["invalid_examples"], ids=lambda item: item["name"])
def test_reference_diagnostics(item):
    expected = item["expected"]
    with pytest.raises(DesignError) as caught:
        result = compile_item(item)
        assert expected["stage"] == "validate"
        if "first_choices" in expected:
            assert next(result.iter_cases(limit=1)).to_dict() == dict(
                choices=expected["first_choices"], group_path=expected["first_group_path"])
        result.validate()
    error = caught.value
    assert (error.stage, error.reason) == (expected["stage"], expected["reason"])
    details = json.loads(json.dumps(error.to_dict(), allow_nan=False))
    for key in ("left_only", "right_only", "field"):
        if key in expected:
            assert details[key] == expected[key]
    if "error_group_path" in expected:
        assert details["group_path"] == expected["error_group_path"]


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan"), {1: "A"},
                                  ("A",), {1}, 2**63, -(2**63)-1, b"bytes", "\ud800"])
def test_core_json(value):
    with pytest.raises(DesignError, match="invalid_json"):
        compile_design(condition={"x": value})


def test_cycles_and_shared_input():
    same = [32, 16]
    assert compile_design(condition={"a": same, "b": same}).to_dict()["condition"]["a"] == same
    same.append(same)
    with pytest.raises(DesignError, match="invalid_json"):
        compile_design(condition={"a": same})
    expressions = {"C": {"grid": ["x"]}}
    condition = {"x": {"$vary": {"a": 1}}}
    # All declarations are checked, including unused ones.
    expressions.update(A={"grid": ["@B"]}, B={"group": "@D"}, D={"grid": ["@A"]})
    with pytest.raises(DesignError, match="cycle") as error:
        compile_design(condition=condition, design=dict(combinations=expressions, result="@C"))
    chain = error.value.cycle
    assert len(chain) == 4 and chain[0] == chain[-1]
    assert dict(zip(chain, chain[1:])) == {"@A": "@B", "@B": "@D", "@D": "@A"}
    expressions["D"] = {"grid": ["@missing"]}
    with pytest.raises(DesignError, match="unknown_reference") as error:
        compile_design(condition=condition, design=dict(combinations=expressions, result="@C"))
    assert error.value.reference == "@missing" and error.value.combination == "D"


@pytest.mark.parametrize("condition", [
    [], {"$vary": {"a": 1}}, {"x": {"$vary": {}}}, {"x": {"$vary": [1]}},
    {"x": {"$vary": {"a": 1}, "extra": 0}}, {"x": [{"v": {"$vary": {"a": 1}}}]},
    {"x": {"$vary": {"a": {"$vary": {"b": 1}}}}},
    {"x": {"$vary": {"a": [[{"$vary": {"b": 1}}]]}}},
    {"x": {"$vary": {"a.b": 1}}}, {"bad path": {"x": {"$vary": {"a": 1}}}},
])
def test_bad_markers(condition):
    with pytest.raises(DesignError) as caught:
        compile_design(condition=condition)
    assert caught.value.stage == "compile" and caught.value.reason != "design_required"


@pytest.mark.parametrize("path", [
    "", " x", "x\n", "a..x", "a.x", "a[1]", "a[1].x[1]", "a[1].x.", "a[1].y",
    "a[2].x", "a.0.x", "b[1].x", "fixed", "a[1].width[0]", "a[1].width.0",
    "a[1].x()", "a[1].x+1", "a[1].x ", r"a[1]\.x", "@C.more",
])
def test_invalid_operand_paths(path):
    axis = {"$vary": {"yes": True}}
    condition = {"a": {"$vary": {"1": {"x": axis, "width": [32]}}}, "b": {"x": axis}, "fixed": 2}
    with pytest.raises(DesignError) as caught:
        compile_design(condition=condition, design=grid(path))
    assert caught.value.stage == "compile" and caught.value.combination == "C"


@pytest.mark.parametrize("expr", [
    None, {}, [], {"grid": []}, {"zip": ["x"]}, {"grid": "x"}, {"grid": [1]},
    {"grid": ["x"], "zip": ["x", "x"]}, {"grid": ["x"], "A": "@C"},
    {"A": "x"}, {"A": 1}, {"grid": "@C"}, {"-bad": "@C"},
])
def test_expression_shape(expr):
    with pytest.raises(DesignError) as caught:
        compile_design(condition={"x": {"$vary": {"A": 1}}},
                       design={"combinations": {"C": expr}, "result": "@C"})
    assert caught.value.stage == "compile"


@pytest.mark.parametrize("design", [
    {}, [], {"combinations": {}}, {"result": "@C"}, dict(grid("x"), result="x"),
    dict(grid("x"), result="@Missing"), dict(grid("x"), extra=1),
    {"combinations": {"1": {"grid": ["x"]}}, "result": "@1"},
])
def test_design_shape(design):
    with pytest.raises(DesignError) as caught:
        compile_design(condition={"x": {"$vary": {"A": 1}}}, design=design)
    assert caught.value.stage == "compile"


def test_replay_in_new_process(tmp_path):
    item = EXAMPLES["nested"]
    expected = list(independent_cases())
    source = json.loads(json.dumps(item), object_pairs_hook=lambda pairs: dict(reversed(pairs)))
    assert [c.to_dict() for c in compile_item(source).iter_cases()] == expected
    program = """
import sys, json
from transport_equilibrium.experiments import compile_design
def guard(event, args):
    if event == 'sqlite3.connect' or event == 'open':
        raise AssertionError(event)
sys.addaudithook(guard)
r = compile_design(**json.loads(sys.argv[1]))
assert r.case_count == 20
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
assert not any(k.startswith('transport_equilibrium.training') for k in sys.modules)
print(json.dumps([c.to_dict() for c in r.iter_cases()]))
"""
    replay = subprocess.check_output([sys.executable, "-I", "-B", "-c", program,
                                      json.dumps(compile_item(source).to_dict())], cwd=tmp_path)
    assert json.loads(replay) == expected
    assert list(tmp_path.iterdir()) == []
