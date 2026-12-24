"""Streaming traversal, provenance, conflicts and size of structural designs."""

import json
from time import perf_counter
import tracemalloc

import pytest

from transport_equilibrium.experiments import DesignError, compile_design
from transport_equilibrium.experiments import combination as tree


def axis(*labels):
    return {"$vary": {label: n for n, label in enumerate(labels or ("B", "A"))}}


def compile_root(condition, expression, **named):
    return compile_design(condition=condition, design={
        "combinations": {"Root": expression, **named}, "result": "@Root",
    })


def errors(result):
    for action in (lambda: list(result.iter_cases()), result.validate, lambda: result.case_count):
        with pytest.raises(DesignError) as caught:
            action()
        assert caught.value.stage == "validate"
        yield caught.value


@pytest.mark.parametrize("limit", [-1, True, False, "1", 1.0, [], object()])
def test_bad_limit(limit):
    result = compile_design(condition={})
    with pytest.raises(DesignError, match="invalid_limit"):
        list(result.iter_cases(limit=limit))


@pytest.mark.parametrize("preview", [False, True])
def test_no_lookahead_and_no_partial_count(preview):
    result = compile_root({"x": axis()}, {"grid": ["x", "x"]})
    if preview:
        assert list(result.iter_cases(limit=0)) == []
        first, = result.iter_cases(limit=1)
        assert first.group_path == (("A", "A"),) and first.choices == {"x": "A"}
    with pytest.raises(DesignError, match="choice_conflict"):
        _ = result.case_count
    for error in errors(result):
        assert error.group_path == (("A", "B"),)
        assert (error.field, error.left, error.right) == ("x", "A", "B")
    assert len(list(result.iter_cases(limit=1))) == 1
    same = compile_root({"x": axis()}, {"zip": ["x", "x"]})
    assert same.case_count == 2
    assert [c.group_path for c in same.iter_cases()] == [("A",), ("B",)]


@pytest.mark.parametrize(("operands", "key"), [
    (["@L", "z"], (("A", "B"), "A")), (["z", "@L"], ("A", ("A", "B"))),
])
def test_full_path_on_error_in_factored_product(operands, key):
    result = compile_root({"x": axis(), "z": axis()}, {"grid": operands}, L={"grid": ["x", "x"]})
    for error in errors(result):
        assert error.combination == "L" and error.group_path == (key,)


@pytest.mark.parametrize("operation", ["grid", "zip"])
def test_parent_conflict_and_nested_parent_identity(operation):
    condition = {"m": {"$vary": {"v": {"branch": {"$vary": {
        "One": {"left": axis(), "other": axis()}, "Two": {"right": axis()}}}}}}}
    left = "m[v].branch[One].left"
    result = compile_root(condition, {operation: [left, "m[v].branch[Two].right"]})
    for err in errors(result):
        assert err.reason == "choice_conflict"
        assert (err.field, err.left, err.right) == ("m[v].branch", "One", "Two")
    other = "m[v].branch[One].other"
    compatible = compile_root(condition, {operation: [left, other]})
    assert compatible.case_count == (4 if operation == "grid" else 2)
    assert next(compatible.iter_cases()).choices == {
        "m": "v", "m[v].branch": "One", left: "A", other: "A"}


def test_zip_mismatch_at_visited_level_only():
    result = compile_root({"x": axis(), "y": axis("A", "C")},
                          {"zip": ["@Left", "@Right"]},
                          Left={"first": "@X", "second": "@X"},
                          Right={"first": "@X", "second": "@Y"},
                          X={"grid": ["x"]}, Y={"grid": ["y"]})
    assert [c.group_path for c in result.iter_cases(2)] == [("first", "A"), ("first", "B")]
    for error in errors(result):
        assert error.reason == "zip_keys" and error.group_path == ("second",)
        assert error.left_only == ("B",) and error.right_only == ("C",)
    top = compile_root({"x": axis(), "y": axis("A", "C")}, {"zip": ["x", "y"]})
    assert list(top.iter_cases(0)) == []
    with pytest.raises(DesignError, match="zip_keys"):
        next(top.iter_cases(1))


def test_unreachable_joins_are_not_evaluated():
    result = compile_root({"x": axis(), "y": axis("A")}, {"grid": ["x"]},
                          Conflict={"grid": ["x", "x"]}, Mismatch={"zip": ["x", "y"]})
    assert result.case_count == 2


def test_references_provenance_unicode_and_independent_iterators():
    labels = ["ё", "Z", "2", "10", "а", "_k", "Ё", "Я", "z"]
    result = compile_root({"имя_Ё-1": axis(*labels)}, {"two": "@Я", "one": "@Я"},
                          Я={"grid": ["имя_Ё-1"]})
    paths = [(outer, k) for outer in ("one", "two") for k in sorted(labels)]
    assert result.case_count == len(paths)
    assert [c.group_path for c in result.iter_cases()] == paths
    rows = list(result.iter_cases(None))
    assert rows[0].choices == rows[len(labels)].choices
    it = result.iter_cases()
    assert next(it) == next(result.iter_cases()) == rows[0]
    assert list(it) == rows[1:]
    assert result.to_dict()["design"]["combinations"]["Root"]["two"] == "@Я"


def test_key_pairs_left_fold_and_order():
    condition = {"x": axis("a-b", "a"), "y": axis("c", "b-c"), "z": axis("1")}
    xy = compile_root(condition, {"grid": ["x", "y"]})
    pairs = [c.group_path[0] for c in xy.iter_cases()]
    assert pairs == [("a", "b-c"), ("a", "c"), ("a-b", "b-c"), ("a-b", "c")]
    yx = compile_root(condition, {"grid": ["y", "x"]})
    assert [c.group_path[0] for c in yx.iter_cases()] == [
        ("b-c", "a"), ("b-c", "a-b"), ("c", "a"), ("c", "a-b")]
    xyz = compile_root(condition, {"grid": ["x", "y", "z"]})
    assert [c.group_path for c in xyz.iter_cases()] == [((k, "1"),) for k in pairs]
    row = json.loads(json.dumps(next(xyz.iter_cases()).to_dict()))
    assert row["group_path"] == [[["a", "b-c"], "1"]]


def test_zip_compares_the_entire_key_structure():
    condition = {name: axis("k") for name in "xyz"}
    result = compile_root(condition, {"zip": ["@L", "@R"]},
                          L={"grid": ["x", "y", "z"]},
                          R={"grid": ["x", "@YZ"]}, YZ={"grid": ["y", "z"]})
    for error in errors(result):
        assert error.left_only == ((("k", "k"), "k"),)
        assert error.right_only == (("k", ("k", "k")),)


@pytest.mark.parametrize("op", ["zip", "grid"])
@pytest.mark.parametrize("reverse", [False, True])
def test_case_broadcasts_through_groups(op, reverse):
    args = ["outer", "@G"]
    if reverse:
        args.reverse()
    result = compile_root({"outer": axis(), "x": axis()}, {op: args},
                          G={"A": "@X", "B": "@X"}, X={"grid": ["x"]})
    assert result.case_count == (4 if op == "zip" else 8)
    for case in result.iter_cases():
        key, x = case.group_path
        outer = key if op == "zip" else key[int(reverse)]
        assert case.choices == {"outer": outer, "x": x}


def test_repeated_zip_shares_the_subtree(monkeypatch):
    nodes = {"Z0": {"grid": ["x"]}}
    for i in range(1, 61):
        nodes[f"Z{i}"] = {"zip": [f"@Z{i-1}", f"@Z{i-1}"]}
    original = tree._open
    calls = 0

    def counted(*args):
        nonlocal calls
        calls += 1
        assert calls < 500
        return original(*args)

    monkeypatch.setattr(tree, "_open", counted)
    result = compile_root({"x": axis()}, {"u": "@Z60", "v": "@Z60"}, **nodes)
    assert result.case_count == 4
    assert [c.group_path for c in result.iter_cases()] == [
        ("u", "A"), ("u", "B"), ("v", "A"), ("v", "B")]
    assert len(result.to_dict()["design"]["combinations"]) == 62


def test_large_zip_error_keeps_products_lazy(monkeypatch):
    labels = tuple(map(str, range(10)))
    fields = [f"x{i}" for i in range(6)]
    original = tree.Product.__iter__
    steps = 0

    def counted(self):
        nonlocal steps
        for key in original(self):
            steps += 1
            assert steps < 100, "zip diagnostics expanded the Cartesian product"
            yield key

    monkeypatch.setattr(tree.Product, "__iter__", counted)
    result = compile_root({k: axis(*labels) for k in fields}, {"zip": ["@A", "@B"]},
                          A={"grid": fields}, B={"grid": fields[:-1]})
    for action in (lambda: next(result.iter_cases(limit=1)), result.validate, lambda: result.case_count):
        with pytest.raises(DesignError) as caught:
            action()
        error = caught.value
        assert (error.stage, error.reason, error.combination) == ("validate", "zip_keys", "Root")
        assert "zip_keys" in str(error) and len(str(error)) < 256
        assert steps == 0


def test_zip_product_differences_export_exact_keys():
    result = compile_root({"x": axis(), "y": axis("B", "C"), "z": axis("D", "B")},
                          {"zip": ["@A", "@B"]}, A={"grid": ["x", "y"]}, B={"grid": ["x", "z"]})
    for error in errors(result):
        document = json.loads(json.dumps(error.to_dict()))
        assert document["left_only"] == [["A", "C"], ["B", "C"]]
        assert document["right_only"] == [["A", "D"], ["B", "D"]]
        assert error.left_only == (("A", "C"), ("B", "C"))
        assert error.right_only == (("A", "D"), ("B", "D"))
        assert error.to_dict() == document


def test_six_independent_axes_and_lazy_zip(monkeypatch):
    labels = list(map(str, range(10)))
    fields = [f"x{i}" for i in range(6)]
    condition = {k: axis(*labels) for k in fields}
    original, old_product = tree._merge, tree.Product.__iter__
    merges = pairs = 0

    def counted(*args):
        nonlocal merges
        merges += 1
        assert merges < 200
        return original(*args)

    def products(self):
        nonlocal pairs
        for key in old_product(self):
            pairs += 1
            assert pairs < 200
            yield key

    monkeypatch.setattr(tree, "_merge", counted)
    monkeypatch.setattr(tree.Product, "__iter__", products)
    owned_trace = not tracemalloc.is_tracing()
    if owned_trace:
        tracemalloc.start()
    try:
        start = perf_counter()
        result = compile_root(condition, {"grid": fields})
        assert list(result.iter_cases(0)) == [] and (merges, pairs) == (0, 0)
        prefix = list(result.iter_cases(5))
        assert [c.choices["x5"] for c in prefix] == labels[:5]
        work = (merges, pairs)
        result.validate()
        assert result.case_count == 10**6
        assert (merges, pairs) == work
        elapsed = perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1]
        print(f"million prefix merges/pairs={work}, validation extra=0, {elapsed:.6f}s, peak={peak}B")
    finally:
        if owned_trace:
            tracemalloc.stop()

    # Separately compiled operands ensure this exercises structural key equality.
    zipped = compile_root(condition, {"zip": ["@A", "@B"]}, A={"grid": fields}, B={"grid": fields})
    assert list(zipped.iter_cases(5)) == prefix
    assert pairs < 200 and merges < 200
