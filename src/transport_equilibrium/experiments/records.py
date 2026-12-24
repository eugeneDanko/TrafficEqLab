"""Immutable leaf values and structured design diagnostics."""

from collections.abc import Mapping
from dataclasses import InitVar, dataclass
import hashlib
import json
from types import MappingProxyType


type Key = str | tuple[Key, Key]
type Path = tuple[Key, ...]


def _json(value):
    if isinstance(value, tuple):
        return [_json(item) for item in value]
    return value


class DesignError(ValueError):
    """The stage and reason are stable, other fields describe the location."""

    def __init__(self, stage, reason, **details):
        self.stage = stage
        self.reason = reason
        self._details = details
        for key, value in details.items():
            setattr(self, key, value)
        super().__init__(f"{stage}: {reason} {details}")

    def to_dict(self):
        return dict(stage=self.stage, reason=self.reason,
                    **{k: _json(v) for k, v in self._details.items()})


@dataclass(frozen=True, slots=True)
class Case:
    choices: Mapping[str, str]
    group_path: Path

    def __post_init__(self):
        object.__setattr__(self, "choices", MappingProxyType(dict(self.choices)))

    def to_dict(self):
        return dict(choices=dict(self.choices), group_path=_json(self.group_path))


@dataclass(frozen=True, slots=True)
class SelectedCondition:
    """One selected JSON document with its original choices and group path."""

    _document: bytes

    def to_dict(self) -> dict:
        return json.loads(self._document)


@dataclass(frozen=True, slots=True)
class ConfiguredCondition:
    """Effective settings and provenance, before any project or split binding."""

    _document: bytes

    def to_dict(self) -> dict:
        return json.loads(self._document)


@dataclass(frozen=True, slots=True)
class ResolvedCondition:
    """Bound settings. Metadata compatibility does not certify physical arrays."""

    _document: bytes

    @property
    def condition_hash(self):
        return self.to_dict()["condition_hash"]

    @property
    def status(self):
        return self.to_dict()["status"]

    def to_dict(self):
        return json.loads(self._document)


@dataclass(frozen=True, slots=True)
class ConditionCheck:
    """One position in the design, including unsuccessful selections."""

    _document: bytes

    def to_dict(self):
        return json.loads(self._document)

    @property
    def ok(self):
        return "condition_hash" in self.to_dict()

    @property
    def case_index(self):
        return self.to_dict()["origin"]["case_index"]

    @property
    def status(self):
        return self.to_dict()["status"]

    @property
    def resolved(self) -> ResolvedCondition | None:
        return ResolvedCondition(self._document) if self.ok else None


def _rows_digest(rows):
    # Length-framed canonical documents bind order, provenance and all validated data.
    digest = hashlib.sha256()
    for row in rows:
        digest.update(len(row._document).to_bytes(8, "big"))
        digest.update(row._document)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """A full or bounded metadata pass. Successful rows retain their positions."""

    rows: tuple[ConditionCheck, ...]
    limit: int | None
    _summary: bytes

    @property
    def preview(self):
        return self.limit is not None

    @property
    def complete(self):
        summary = json.loads(self._summary)
        return (
            not self.preview and summary["complete"] and summary["processed"] == self.processed
            and type(self.rows) is tuple
            and all(type(row) is ConditionCheck and type(row._document) is bytes for row in self.rows)
            and summary.get("_rows_digest") == _rows_digest(self.rows)
        )

    @property
    def ok(self):
        return self.complete and bool(self.rows) and self.failed == 0 and not self.summary["errors"]

    @property
    def processed(self):
        return len(self.rows)

    @property
    def successful(self):
        return self.summary["successful"]

    @property
    def failed(self):
        return self.processed - self.successful

    @property
    def unique_conditions(self):
        return self.summary["unique_conditions"]

    @property
    def requires_test_approval(self):
        return self.summary["requires_test_approval"]

    @property
    def summary(self):
        summary = json.loads(self._summary)
        summary.pop("_rows_digest", None)
        return summary

    def to_dict(self):
        return dict(self.summary, ok=self.ok, limit=self.limit, rows=[row.to_dict() for row in self.rows])

    def require(self) -> tuple[ResolvedCondition, ...]:
        """Only for planning. No permission to read test or skip physical checks."""
        if not self.ok:
            raise ValueError("A complete, successful metadata validation is required for planning")
        return tuple(ResolvedCondition(row._document) for row in self.rows)


# A single successful row (e.g. from a preview) cannot issue a specification.
_ADMITTED = object()


@dataclass(frozen=True, slots=True)
class RunSpecification:
    """A scientific run bound to one design path. No execution or test permission."""

    condition: ResolvedCondition
    case_index: int
    group_path: Path
    repetition_index: int
    model_seed: int
    shuffle_seed: int
    parent_seed: int | None
    run_hash: str
    _admission: InitVar[object]

    def __post_init__(self, _admission):
        if _admission is not _ADMITTED:
            raise TypeError("Use iter_run_specifications with a complete ValidationReport")

    @property
    def seed_source(self) -> str:
        return "explicit" if self.parent_seed is None else "derived"

    @property
    def condition_hash(self) -> str:
        return self.condition.condition_hash

    @property
    def requires_test_approval(self) -> bool:
        return self.condition.to_dict()["requires_test_approval"]

    @property
    def test_authorized(self) -> bool:
        return False

    def to_dict(self) -> dict:
        return dict(
            condition=self.condition.to_dict(), case_index=self.case_index,
            group_path=_json(self.group_path), repetition_index=self.repetition_index,
            model_seed=str(self.model_seed), shuffle_seed=str(self.shuffle_seed),
            parent_seed=None if self.parent_seed is None else str(self.parent_seed),
            seed_source=self.seed_source, run_hash=self.run_hash,
            test_authorized=self.test_authorized,
        )
