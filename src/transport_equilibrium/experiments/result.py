"""A replayable view over one immutable Condition and Design snapshot."""

from collections.abc import Iterator
from dataclasses import dataclass, field
import json

from .combination import Node, count, walk
from .records import Case, DesignError


@dataclass(frozen=True, slots=True)
class CombinationResult:
    _snapshot: bytes
    _root: Node = field(repr=False, compare=False)
    _count: int | None = field(default=None, init=False, repr=False, compare=False)

    def to_dict(self) -> dict:
        """Return the source expressions, including names and operand order."""
        return json.loads(self._snapshot)

    def iter_cases(self, limit: int | None = None) -> Iterator[Case]:
        """Every call starts at the root. A prefix never certifies the rest."""
        if limit is None:
            return walk(self._root)
        if type(limit) is not int or limit < 0:
            raise DesignError("validate", "invalid_limit")
        # range is consumed first, even at zero. No lookahead past the limit.
        return (case for _, case in zip(range(limit), walk(self._root)))

    def validate(self) -> None:
        if self._count is None:
            object.__setattr__(self, "_count", count(self._root))

    @property
    def case_count(self) -> int:
        self.validate()
        return self._count
