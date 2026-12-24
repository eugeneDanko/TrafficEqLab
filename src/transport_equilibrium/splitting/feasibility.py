"""Necessary conditions only. No assignment or search is performed here."""

from fractions import Fraction
from math import ceil, floor

from .records import SplitIssue
from .specification import PARTS


def check(spec, k, groups, stats):
    issues = []

    def issue(code, message, **context):
        issues.append(SplitIssue(code, message, **context))

    for factor in spec.fixed_factors:
        n = stats["distinct"][factor]
        if n != 1:
            issue("FIXED_FACTOR_MISMATCH", "Fixed factor varies", factor=factor, expected=1, actual=n)
    for factor in spec.varying_factors:
        n = stats["distinct"][factor]
        if n < 2:
            issue("NO_FACTOR_VARIATION", "Varying factor is constant", factor=factor,
                  expected={"minimum": 2}, actual=n)

    bounds = {}
    delta = Fraction(spec.size_tolerance_pp) / 100
    for part in PARTS:
        if spec.counts is not None:
            lo = hi = spec.counts[part]
        else:
            f = Fraction(spec.fractions[part])
            lo = max(1, ceil(k * (f - delta)))
            hi = min(k, floor(k * (f + delta)))
        bounds[part] = dict(lower=lo, upper=hi, effective_upper=None)
        if lo > hi:
            issue("SIZE_BOUNDS_INFEASIBLE", "No admissible integer size", partition=part,
                  expected={"minimum": lo}, actual={"maximum": hi})

    lower = sum(b["lower"] for b in bounds.values())
    upper = sum(b["upper"] for b in bounds.values())
    valid = all(b["lower"] <= b["upper"] for b in bounds.values())
    if not lower <= k <= upper:
        if spec.counts is not None:
            issue("COUNT_TOTAL_MISMATCH", "Counts do not cover the Dataset", expected=k, actual=lower)
        elif valid:
            issue("SIZE_BOUNDS_INFEASIBLE", "Total outside aggregate bounds",
                  expected={"minimum": lower, "maximum": upper}, actual=k)
        valid = False
    if len(groups) < len(PARTS):
        issue("INSUFFICIENT_GROUPS", "Each partition needs an independent group",
              expected={"minimum": len(PARTS)}, actual=len(groups),
              group_examples=tuple(g.min_sample_id for g in groups))
    if valid:
        for b in bounds.values():
            b["effective_upper"] = min(b["upper"], k - (lower - b["lower"]))
        limit = max(b["effective_upper"] for b in bounds.values())
        largest = max(g.size for g in groups)
        if largest > limit:
            issue("GROUP_TOO_LARGE", "No partition can fit the largest group",
                  expected={"maximum": limit}, actual=largest,
                  group_examples=tuple(g.min_sample_id for g in groups if g.size == largest)[:20])

    tolerance = Fraction(spec.allocation_tolerance_pp) / 100
    for axis in spec.stratify_by:
        for value, n in sorted(stats["category_counts"][axis].items()):
            # A zero lower share permits an absent category, including exact equality.
            if Fraction(n, k) <= tolerance:
                continue
            carriers = [g.min_sample_id for g in groups if value in g.category_counts[axis]]
            if len(carriers) < len(PARTS):
                issue("INSUFFICIENT_STRATUM_GROUPS", "Required category occurs in too few groups",
                      factor=axis, category=value, expected={"minimum": len(PARTS)},
                      actual=len(carriers), group_examples=tuple(carriers))
    return bounds, tuple(issues)
