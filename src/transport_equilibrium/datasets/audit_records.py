"""Immutable public audit results and bounded, independent JSON views."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from uuid import UUID

from ..core.identifiers import ObjectId
from .records import _Result


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(v) for v in value)
    if value is None or isinstance(value, (str, int, ObjectId, UUID)):
        return value
    if isinstance(value, float) and isfinite(value):
        return value
    raise ValueError("Invalid audit detail")


@dataclass(frozen=True, slots=True)
class AuditIssue(_Result):
    code: str
    severity: str
    stage: str
    object_id: ObjectId
    message: str
    path: str | None = None
    row_index: int | None = None
    expected: object = None
    actual: object = None
    affected_count: int | None = None
    sample_examples: tuple[ObjectId, ...] = ()

    def __post_init__(self):
        for key in ("expected", "actual", "sample_examples"):
            object.__setattr__(self, key, _freeze(getattr(self, key)))


@dataclass(frozen=True, slots=True)
class AuditCounts(_Result):
    expected_samples: int | None
    checked_samples: int = 0
    passed_samples: int = 0
    failed_samples: int = 0
    blocked_samples: int = 0
    checked_graphs: int = 0
    checked_networks: int = 0
    checked_blocks: int = 0
    error_count: int = 0
    warning_count: int = 0


@dataclass(frozen=True, slots=True)
class AuditChecks(_Result):
    registration: str
    manifest: str
    files: str
    hashes: str
    membership: str
    statistics: str
    dependencies: str
    graphs: str = "skipped"
    networks: str = "skipped"
    blocks: str = "skipped"
    samples: str = "skipped"


@dataclass(frozen=True, slots=True, repr=False)
class DatasetAudit(_Result):
    dataset_id: ObjectId
    project_id: UUID
    level: str
    ok: bool
    checked_at: str
    duration: float
    dataset_hash: str | None
    publication_hash: str | None
    counts: AuditCounts
    checks: AuditChecks
    errors: tuple[AuditIssue, ...]
    warnings: tuple[AuditIssue, ...]
    truncated: bool
    omitted_issues: int

    def __post_init__(self):
        for key in ("errors", "warnings"):
            object.__setattr__(self, key, tuple(getattr(self, key)))

    def summary(self) -> str:
        """Show coverage and totals without opening the project."""
        c = self.counts
        k = c.expected_samples
        coverage = share = "n/a"
        if self.level == "full" and k:
            coverage = f"{c.checked_samples / k:.2%}"
            share = f"{c.passed_samples / k:.2%}"
        groups = [f"{key} {value}" for key, value in self.checks.to_dict().items()]
        return "\n".join((
            f"{self.dataset_id}   {self.level.upper()}   {'PASSED' if self.ok else 'FAILED'}",
            "   ".join(groups[:4]), "   ".join(groups[4:7]), "   ".join(groups[7:]),
            f"Started G {c.checked_graphs}   NET {c.checked_networks}   BLK {c.checked_blocks}",
            f"Expected {k if k is not None else 'n/a'}   Checked {c.checked_samples}   "
            f"Passed {c.passed_samples}   Failed {c.failed_samples}   Blocked {c.blocked_samples}",
            f"Coverage {coverage}   Passed share {share}",
            f"Errors {c.error_count}   Warnings {c.warning_count}   Omitted {self.omitted_issues}   "
            f"Truncated {self.truncated}   {self.duration:.3f}s",
        ))

    def __repr__(self):
        c = self.counts
        state = "PASSED" if self.ok else "FAILED"
        return (f"DatasetAudit({self.dataset_id}, {self.level}, {state}, expected={c.expected_samples}, "
                f"physical={self.checks.samples}, errors={c.error_count}, warnings={c.warning_count}, "
                f"omitted={self.omitted_issues}, {self.duration:.3f}s)")
