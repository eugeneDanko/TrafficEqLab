"""Compile declarative paths and references without accessing a project."""

from graphlib import CycleError, TopologicalSorter
import json
import re
from types import MappingProxyType

from ..core.exceptions import CanonicalizationError
from ..core.hashing import canonical_bytes
from .combination import Axis, Group, Join, Leaf
from .records import DesignError
from .result import CombinationResult


_NAME = r"[A-Za-zА-Яа-яЁё_][A-Za-zА-Яа-яЁё0-9_-]*"
_KEY = r"[A-Za-zА-Яа-яЁё0-9_][A-Za-zА-Яа-яЁё0-9_-]*"
_SEGMENT = re.compile(rf"({_NAME})(?:\[({_KEY})\])?")


def _condition(value, field="", *, in_list=False, branch=False):
    """Check all markers, even on branches not reached by the result."""
    if isinstance(value, list):
        for element in value:
            _condition(element, field, in_list=True)
        return False
    if not isinstance(value, dict):
        return False
    if "$vary" in value:
        choices = value["$vary"]
        if (in_list or not field or branch or len(value) != 1
                or not isinstance(choices, dict) or not choices):
            raise DesignError("compile", "invalid_marker", field=field)
        for label, child in choices.items():
            if not re.fullmatch(_KEY, label):
                raise DesignError("compile", "invalid_key", field=field, key=label)
            _condition(child, f"{field}[{label}]", branch=True)
        return True
    varies = False
    for name, child in value.items():
        path = f"{field}.{name}" if field else name
        if _condition(child, path, in_list=in_list):
            if not re.fullmatch(_NAME, name):
                raise DesignError("compile", "invalid_name", field=path)
            varies = True
    return varies


def _axis(condition, path, combination):
    def error(reason):
        return DesignError("compile", reason, combination=combination, field=path)

    segments = path.split(".")
    if not re.fullmatch(_NAME, segments[-1]):
        raise error("invalid_path")
    parents = []
    current = condition
    prefix = ""
    for index, part in enumerate(segments):
        match = _SEGMENT.fullmatch(part)
        if not match:
            raise error("invalid_path")
        name, selector = match.groups()
        if not isinstance(current, dict) or name not in current:
            raise error("unknown_field")
        current = current[name]
        marker = isinstance(current, dict) and "$vary" in current
        if index == len(segments) - 1:
            if not marker:
                raise error("not_axis")
            return Axis(path, tuple(current["$vary"]), tuple(parents))
        if selector is not None:
            if not marker:
                raise error("unexpected_selector")
            if selector not in current["$vary"]:
                raise error("unknown_variant")
            parents.append((prefix + name, selector))
            current = current["$vary"][selector]
        elif marker:
            raise error("variant_required")
        prefix += part + "."


def _build(condition, design):
    if (not isinstance(design, dict) or set(design) != {"combinations", "result"}
            or not isinstance(design["combinations"], dict) or not design["combinations"]):
        raise DesignError("compile", "invalid_design")
    expressions = design["combinations"]
    for name in expressions:
        if not re.fullmatch(_NAME, name):
            raise DesignError("compile", "invalid_name", combination=name)

    def reference(value, owner):
        if not isinstance(value, str) or not re.fullmatch("@" + _NAME, value):
            raise DesignError("compile", "invalid_reference", combination=owner,
                              reference=value if isinstance(value, str) else None)
        if value[1:] not in expressions:
            raise DesignError("compile", "unknown_reference", combination=owner, reference=value)
        return value[1:]

    root = reference(design["result"], "result")
    graph = TopologicalSorter()
    parsed = {}
    for name, expr in expressions.items():
        if not isinstance(expr, dict) or not expr:
            raise DesignError("compile", "invalid_expression", combination=name)
        if "grid" in expr or "zip" in expr:
            if len(expr) != 1:
                raise DesignError("compile", "mixed_expression", combination=name)
            op, operands = next(iter(expr.items()))
            if not isinstance(operands, list) or len(operands) < (1 if op == "grid" else 2):
                raise DesignError("compile", "invalid_arity", combination=name)
            args = []
            for item in operands:
                if not isinstance(item, str):
                    raise DesignError("compile", "invalid_operand", combination=name)
                args.append(reference(item, name) if item.startswith("@") else _axis(condition, item, name))
            parsed[name] = op, args
            graph.add(name, *(arg for arg in args if isinstance(arg, str)))
        else:
            entries = {}
            for key, value in expr.items():
                if not re.fullmatch(_KEY, key):
                    raise DesignError("compile", "invalid_key", combination=name, key=key)
                entries[key] = reference(value, name)
            parsed[name] = None, entries
            graph.add(name, *entries.values())

    nodes = {}
    try:
        for name in graph.static_order():
            op, args = parsed[name]
            if op is None:
                nodes[name] = Group(MappingProxyType({key: nodes[ref] for key, ref in args.items()}))
            else:
                operands = (nodes[arg] if isinstance(arg, str) else arg for arg in args)
                node = next(operands)
                for other in operands:
                    # Zipping one shared subtree with itself preserves every key,
                    # choice and conflict. The snapshot retains both references.
                    if op != "zip" or node is not other:
                        node = Join(name, op, node, other)
                nodes[name] = node
    except CycleError as exc:
        # graphlib reports predecessor -> consumer. Show references in source direction.
        cycle = tuple("@" + name for name in reversed(exc.args[1]))
        raise DesignError("compile", "cycle", combination=cycle[0][1:], cycle=cycle) from exc
    return nodes[root]


def compile_design(*, condition: dict, design: dict | None = None) -> CombinationResult:
    """Check the complete syntax. Use validate() to check all reachable joins."""
    try:
        snapshot = canonical_bytes(dict(condition=condition, design=design))
    except CanonicalizationError as exc:
        raise DesignError("compile", "invalid_json") from exc
    # Core canonical JSON orders every object by Unicode keys and preserves lists.
    source = json.loads(snapshot)
    condition, design = source["condition"], source["design"]
    if not isinstance(condition, dict):
        raise DesignError("compile", "invalid_condition")
    varies = _condition(condition)
    if design is None:
        if varies:
            raise DesignError("compile", "design_required")
        return CombinationResult(snapshot, Leaf())
    return CombinationResult(snapshot, _build(condition, design))
