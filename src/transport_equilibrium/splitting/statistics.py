"""Exact allocation measurements for a fixed Dataset. No search policy."""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor
from types import MappingProxyType

from .specification import PARTS


@dataclass(frozen=True, slots=True)
class AllocationIssue:
    code: str
    partition: str | None = None
    axis: str | None = None
    category: str | None = None


@dataclass(frozen=True, slots=True)
class _Measurement:
    target_count: Fraction
    actual_count: int
    target_share: Fraction
    actual_share: Fraction | None
    lower: int | None
    upper: int | None
    delta_count: Fraction
    delta_pp: Fraction | None
    excess_count: int | None
    excess_pp: Fraction | None


@dataclass(frozen=True, slots=True)
class CategoryStatistics(_Measurement):
    pass


@dataclass(frozen=True, slots=True)
class PartitionStatistics(_Measurement):
    effective_upper: int
    categories: Mapping[str, Mapping[str, CategoryStatistics]]
    issues: tuple[AllocationIssue, ...]


@dataclass(frozen=True, slots=True)
class AllocationScore:
    partitions: Mapping[str, PartitionStatistics]
    free_groups: int
    free_samples: int
    complete: bool
    feasible: bool
    issues: tuple[AllocationIssue, ...]
    j_size: Fraction | None
    j_by_axis: Mapping[str, Fraction] | None
    j: Fraction | None


@dataclass(frozen=True, slots=True)
class Targets:
    k: int
    sizes: Mapping[str, Fraction]
    shares: Mapping[str, Mapping[str, Fraction]]
    tolerance: Fraction

    @classmethod
    def from_analysis(cls, analysis):
        spec = analysis.spec
        k = analysis.sample_count
        sizes = {p: Fraction(spec.counts[p]) if spec.counts is not None
                 else k * Fraction(spec.fractions[p]) for p in PARTS}
        counts = analysis.statistics["category_counts"]
        shares = {
            axis: MappingProxyType({c: Fraction(n, k) for c, n in sorted(counts[axis].items())})
            for axis in spec.stratify_by
        }
        return cls(k, MappingProxyType(sizes), MappingProxyType(shares),
                   Fraction(spec.allocation_tolerance_pp) / 100)


def _distance(n, lo, hi):
    return max(0, lo - n, n - hi)


def category(n, count, share, tolerance):
    target = n * share
    if not n:
        return CategoryStatistics(target, count, share, None, None, None, count-target, None, None, None)
    lo = ceil(n * max(0, share - tolerance))
    hi = floor(n * min(1, share + tolerance))
    actual = Fraction(count, n)
    delta = actual - share
    return CategoryStatistics(target, count, share, actual, lo, hi, count-target, 100*delta,
                              _distance(count, lo, hi), 100*max(Fraction(0), abs(delta)-tolerance))


def partition(targets, bounds, part, previous=None, changes=()):
    """Apply signed group contributions together, then use the new denominator."""
    n = previous.actual_count if previous is not None else 0
    n += sum(sign * group.size for sign, group in changes)
    lo, hi = bounds["lower"], bounds["upper"]
    excess = _distance(n, lo, hi)
    issues = []
    if not n:
        issues.append(AllocationIssue("EMPTY_PARTITION", part))
    if excess:
        issues.append(AllocationIssue("SIZE_OUT_OF_BOUNDS", part))

    categories = {}
    for axis, shares in targets.shares.items():
        local = {}
        for c, q in shares.items():
            value = previous.categories[axis][c].actual_count if previous is not None else 0
            value += sum(sign * group.category_counts[axis].get(c, 0) for sign, group in changes)
            stat = category(n, value, q, targets.tolerance)
            local[c] = stat
            if n and stat.lower > stat.upper:
                issues.append(AllocationIssue("EMPTY_CATEGORY_INTERVAL", part, axis, c))
            elif stat.excess_count:
                issues.append(AllocationIssue("CATEGORY_OUT_OF_BOUNDS", part, axis, c))
        categories[axis] = MappingProxyType(local)

    t = targets.sizes[part]
    k = targets.k
    return PartitionStatistics(t, n, t/k, Fraction(n, k), lo, hi, n-t, 100*(n-t)/k,
                               excess, Fraction(100*excess, k), bounds["effective_upper"],
                               MappingProxyType(categories), tuple(issues))


def score(targets, partitions, free_groups, free_samples):
    complete = free_groups == 0 and free_samples == 0
    issues = [] if complete else [AllocationIssue("INCOMPLETE_ASSIGNMENT")]
    for p in PARTS:
        issues.extend(partitions[p].issues)
    size = by_axis = total = None
    if complete and all(partitions[p].actual_count for p in PARTS):
        size = sum((partitions[p].delta_count / targets.k)**2 for p in PARTS)
        by_axis = MappingProxyType({
            axis: sum((v.actual_share - v.target_share)**2
                      for p in PARTS for v in partitions[p].categories[axis].values())
            for axis in targets.shares
        })
        total = size + sum(by_axis.values())
    return AllocationScore(MappingProxyType(partitions), free_groups, free_samples,
                           complete, complete and not issues, tuple(issues), size, by_axis, total)
