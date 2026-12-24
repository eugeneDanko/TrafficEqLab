"""Expand admitted experiment conditions without loading a project or a backend."""

from collections.abc import Iterator
from dataclasses import dataclass

from ..core.randomness import child_seed
from .identity import run_hash
from .records import _ADMITTED, Key, ResolvedCondition, RunSpecification, ValidationReport


_MISSING = object()


def _seed(value, field):
    if type(value) is not int or not 0 <= value < 2**64:
        raise ValueError(f"{field} must be a uint64 integer")
    return value


def _derived(parent, count):
    for i in range(count):
        prefix = ["experiments", "repetition", i]
        yield child_seed(parent, [*prefix, "model"]), child_seed(parent, [*prefix, "shuffle"])


def _checked_pairs(source):
    seen = set()
    for i, pair in enumerate(source):
        if type(pair) not in (tuple, list) or len(pair) != 2:
            raise ValueError(f"pairs[{i}] must contain exactly a model_seed and a shuffle_seed")
        item = (_seed(pair[0], f"pairs[{i}].model_seed"), _seed(pair[1], f"pairs[{i}].shuffle_seed"))
        if item in seen:
            raise ValueError(f"Duplicate seed pair at repetition {i}")
        seen.add(item)
        yield item


@dataclass(frozen=True, slots=True, init=False)
class Repetitions:
    """One immutable sequence shared by all cases. Storage is linear in count."""

    parent_seed: int | None
    pairs: tuple[tuple[int, int], ...]

    def __init__(self, *, count=_MISSING, parent_seed=_MISSING, pairs=_MISSING):
        if pairs is _MISSING:
            if type(count) is not int or not 1 <= count < 2**63:
                raise ValueError("count must be a positive int64 integer")
            parent = _seed(parent_seed, "parent_seed")
            source = _derived(parent, count)
        else:
            if count is not _MISSING or parent_seed is not _MISSING:
                raise ValueError("Use either count with parent_seed or explicit pairs")
            if type(pairs) not in (tuple, list) or not pairs:
                raise ValueError("pairs must be a nonempty list or tuple")
            parent = None
            source = pairs
        object.__setattr__(self, "parent_seed", parent)
        object.__setattr__(self, "pairs", tuple(_checked_pairs(source)))

    @property
    def count(self) -> int:
        return len(self.pairs)

    def to_dict(self) -> dict:
        if self.parent_seed is not None:
            return dict(count=self.count, parent_seed=str(self.parent_seed))
        return dict(pairs=[[str(model), str(shuffle)] for model, shuffle in self.pairs])


def _key(value) -> Key:
    if isinstance(value, str):
        return value
    left, right = value
    return _key(left), _key(right)


def _runs(conditions: tuple[ResolvedCondition, ...], repetitions: Repetitions):
    for condition in conditions:
        row = condition.to_dict()
        origin = row["origin"]
        path = tuple(_key(key) for key in origin["group_path"])
        for index, (model, shuffle) in enumerate(repetitions.pairs):
            yield RunSpecification(
                condition=condition, case_index=origin["case_index"], group_path=path,
                repetition_index=index, model_seed=model, shuffle_seed=shuffle,
                parent_seed=repetitions.parent_seed,
                run_hash=run_hash(row["condition_hash"], model, shuffle),
                _admission=_ADMITTED,
            )


def iter_run_specifications(
    report: ValidationReport, *, repetitions: Repetitions,
) -> Iterator[RunSpecification]:
    """Admit the entire report first, then yield case-major bindings on demand."""
    if type(report) is not ValidationReport:
        raise TypeError("Expected a ValidationReport from validate_conditions")
    if type(repetitions) is not Repetitions:
        raise TypeError("Expected Repetitions")
    return _runs(report.require(), repetitions)
