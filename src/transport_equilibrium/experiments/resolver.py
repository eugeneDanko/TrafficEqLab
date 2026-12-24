"""Select the active values of each structural case without access to a project."""

from collections.abc import Iterator

from ..core.hashing import canonical_bytes, content_hash
from .records import Case, DesignError, SelectedCondition
from .result import CombinationResult


def _select(condition: dict, case: Case, *, case_index: int, result_ref: str | None) -> dict:
    """Follow named selectors only in lookup addresses, retaining ordinary output keys."""
    used = set()

    def error(reason, field, **details):
        return DesignError("resolve", reason, field=field, case_index=case_index,
                           group_path=case.group_path, result_ref=result_ref, **details)

    def visit(value, field):
        if not isinstance(value, dict):
            # Lists are atomic in the compiler. Snapshot values are never modified.
            return value
        if "$vary" in value:
            options = value["$vary"]
            if field not in case.choices:
                raise error("unresolved_variation", field, available=tuple(options))
            label = case.choices[field]
            if label not in options:
                raise error("unknown_choice", field, choice=label, available=tuple(options))
            used.add(field)
            return visit(options[label], f"{field}[{label}]")
        return {key: visit(child, f"{field}.{key}" if field else key)
                for key, child in value.items()}

    selected = visit(condition, "")
    unused = case.choices.keys() - used
    if unused:
        raise error("unused_choice", min(unused))
    return selected


def _inputs(result: CombinationResult, cases: Iterator[Case]):
    source = result.to_dict()
    digest = content_hash("experiment-design", source, version=1)
    ref = source["design"]["result"] if source["design"] is not None else None
    for index, case in enumerate(cases):
        origin = dict(design_hash=digest, result_ref=ref, case_index=index, **case.to_dict())
        yield source["condition"], case, origin


def _selected(condition, case, origin):
    active = _select(condition, case, case_index=origin["case_index"], result_ref=origin["result_ref"])
    return SelectedCondition(canonical_bytes(dict(origin=origin, condition=active)))


def _rows(result: CombinationResult, cases: Iterator[Case]) -> Iterator[SelectedCondition]:
    for condition, case, origin in _inputs(result, cases):
        yield _selected(condition, case, origin)


def iter_selected_conditions(result: CombinationResult, *, limit: int | None = None) -> Iterator[SelectedCondition]:
    """Substitute active choices in traversal order. A prefix checks only its own cases."""
    if type(result) is not CombinationResult:
        raise TypeError("Expected a CombinationResult from compile_design")
    cases = result.iter_cases(limit=limit)
    return iter(()) if limit == 0 else _rows(result, cases)
