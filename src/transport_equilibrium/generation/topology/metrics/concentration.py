"""Concentration of nonnegative scores in canonical ID order."""

from dataclasses import dataclass
from math import fsum, isclose, isfinite, sqrt

Road = tuple[int, int]
Element = int | Road


@dataclass(frozen=True, slots=True)
class CentralityGroup:
    betweenness: tuple[float, ...]
    minimum: float
    maximum: float
    maximizer_ids: tuple[Element, ...]
    mean: float
    std: float
    cv: float | None
    gini: float | None
    top10_count: int
    top10_fraction: float
    top10_ids: tuple[Element, ...]
    top10_threshold: float
    top10_share: float | None
    cv_reason: str | None
    gini_reason: str | None
    top10_share_reason: str | None
    normalization_reason: str | None
    normalization_denominator: int

    def normalized(self) -> tuple[float, ...] | None:
        d = self.normalization_denominator
        return tuple(v / d for v in self.betweenness) if d else None


@dataclass(frozen=True, slots=True)
class EdgeCentrality(CentralityGroup):
    road_endpoints: tuple[Road, ...]


def _close(x, y):
    return isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)


def _top(values, order, k):
    """Reserve the threshold tie first. Earlier groups use their own maxima."""
    threshold = values[order[k - 1]]
    above = [i for i in order[:k] if not _close(values[i], threshold)]
    selected = []
    start = 0
    while start < len(above):
        anchor = values[above[start]]
        end = start + 1
        while end < len(above) and _close(values[above[end]], anchor):
            end += 1
        selected.extend(sorted(above[start:end]))
        start = end
    boundary = [i for i, v in enumerate(values) if _close(v, threshold)]
    selected.extend(boundary[:k - len(selected)])
    return selected, threshold


def _concentration(values, ids, denominator, *, edges=False):
    """Inputs are aligned by ascending, unique ID (node or pair of endpoints)."""
    b = tuple(values)
    n = len(b)
    if not n or len(ids) != n or any(v < 0 or not isfinite(v) for v in b):
        raise ValueError("Expected one finite nonnegative score per ID")
    order = sorted(range(n), key=b.__getitem__, reverse=True)
    maximum = b[order[0]]
    total = fsum(b)
    mean = maximum if maximum == b[order[-1]] else total / n
    std = sqrt(fsum((v - mean) ** 2 for v in b) / n)
    k = (n + 9) // 10
    selected, threshold = _top(b, order, k)
    reason = None if total else "zero_sum"
    # Summation by parts of the sorted Gini formula: each gap separates
    # i * (n - i) pairs. No cancellation even for a constant vector.
    gaps = fsum(i * (n - i) * (b[order[i - 1]] - b[order[i]]) for i in range(1, n))
    fields = dict(
        betweenness=b,
        minimum=b[order[-1]],
        maximum=maximum,
        maximizer_ids=tuple(ids[i] for i, v in enumerate(b) if _close(v, maximum)),
        mean=mean,
        std=std,
        cv=std / mean if total else None,
        gini=gaps / (n * total) if total else None,
        top10_count=k,
        top10_fraction=k / n,
        top10_ids=tuple(ids[i] for i in selected),
        top10_threshold=threshold,
        top10_share=fsum(b[i] for i in selected) / total if total else None,
        cv_reason=reason,
        gini_reason=reason,
        top10_share_reason=reason,
        normalization_reason=None if denominator else "zero_denominator",
        normalization_denominator=denominator,
    )
    if edges:
        return EdgeCentrality(**fields, road_endpoints=tuple(ids))
    return CentralityGroup(**fields)
