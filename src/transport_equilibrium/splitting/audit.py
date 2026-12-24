"""Audit from published index and fresh metadata, without replaying the optimizer."""

from collections import Counter, defaultdict
from dataclasses import fields, replace
from fractions import Fraction as F
from math import ceil, floor

from ..core.exceptions import ProjectError
from ..core.hashing import canonical_bytes
from ..core.identifiers import ObjectId
from ..datasets.statistics import summarize
from ..storage import CorruptPackage
from .audit_records import SplitAudit
from .candidates import limits_for
from .construction import VERSION
from .identity import (assignment_hash, metadata_hash, report_hash, source_hash,
                       specification_hash, wire)
from .records import SplitIssue
from .specification import PARTS, SplitSpec

_KEYS = ("sample_id", "sample_hash", "problem_hash", "demand_id", "demand_hash", "pair_id",
         "graph_id", "graph_hash", "topology_hash", "network_id", "network_hash", "bpr_id",
         "run_id", "graph_id+bpr_id", "graph_id+demand_id")


class _Issues:
    def __init__(self):
        self.counts = Counter()
        self.examples = []

    def __call__(self, code, **kwargs):
        self.counts[code] += 1
        if self.counts[code] <= 20:
            self.examples.append(SplitIssue(code, code.replace("_", " ").capitalize(), **kwargs))


def _normalize(spec):
    args = {f.name: getattr(spec, f.name) for f in fields(SplitSpec) if f.init}
    if spec.strategy != "unseen_network":
        del args["allow_demand_overlap"]
    return SplitSpec(**args)


def _key(row, name):
    if "+" in name:
        return tuple(getattr(row, field) for field in name.split("+"))
    return getattr(row, name)


def _components(rows, keys):
    # Independent traversal of the sample/key incidence graph. Consume each bucket once.
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        for key in keys:
            value = _key(row, key)
            if value is not None:
                buckets[key, value].append(i)
    labels = [None]*len(rows)
    for i, row in enumerate(rows):
        if labels[i] is not None:
            continue
        pending = [i]
        while pending:
            j = pending.pop()
            if labels[j] is not None:
                continue
            labels[j] = row.sample_id
            for key in keys:
                pending.extend(buckets.pop((key, _key(rows[j], key)), ()))
    return tuple(labels)


def _coverage(v, rows, labels, issue):
    by_id = {r.sample_id: r for r in rows}
    owners = {}
    groups = tuple(dict.fromkeys(labels))
    if type(v.group_count) is not int or v.group_count != len(groups) or v.labels != labels:
        issue("GROUP_LABELS")
    if tuple(v.assignments) != groups or any(x not in PARTS for x in v.assignments.values()):
        issue("GROUP_ASSIGNMENTS")
    if tuple(v.partitions) != PARTS:
        issue("PARTITIONS")
    selected = {p: [] for p in PARTS}
    for p in PARTS:
        last = 0
        for member in v.partitions.get(p, ()):
            if type(member) is not ObjectId or member not in by_id:
                issue("FOREIGN_SAMPLE", partition=p)
                continue
            if member.number <= last:
                issue("SAMPLE_ORDER", partition=p)
            last = member.number
            if member in owners:
                issue("DUPLICATE_SAMPLE", partition=p, actual=member)
            owners[member] = p
            selected[p].append(by_id[member])
        if not selected[p]:
            issue("EMPTY_PARTITION", partition=p)
    for row, label in zip(rows, labels):
        if row.sample_id not in owners:
            issue("MISSING_SAMPLE", actual=row.sample_id)
        elif owners[row.sample_id] != v.assignments.get(label):
            issue("GROUP_SPLIT", actual=row.sample_id)
    return selected


def _matrices(selected, spec, issue):
    matrices = {}
    for key in _KEYS:
        forbidden = key == "sample_id" or key in spec.effective_keys
        sets = [{v for row in selected[p] if (v := _key(row, key)) is not None} for p in PARTS]
        matrix = tuple(tuple(len(a & b) for b in sets) for a in sets)
        matrices[key] = dict(forbidden=forbidden, order=PARTS, matrix=matrix)
        if forbidden:
            for i, part in enumerate(PARTS):
                for j in range(i):
                    if matrix[i][j]:
                        issue("FORBIDDEN_OVERLAP", factor=key, partition=part,
                              category=PARTS[j], actual=matrix[i][j])
    return matrices


def _distributions(selected):
    result = {}
    for part, rows in selected.items():
        data = {}
        for name in ("family", "scenario", "pattern", "regime", "q", "nodes", "edges",
                     "graph_id", "bpr_id", "network_id", "demand_id", "run_id",
                     "relative_gap", "max_load"):
            data[name] = Counter(str(getattr(r, name)) for r in rows)
        joint = defaultdict(Counter)
        for r in rows:
            joint[r.regime][r.pattern] += 1
        data["regime_pattern"] = joint
        data["od_density"] = None
        result[part] = data
    return result


def _measure(n, total, target, lo, hi, tolerance=None):
    share = F(n, total)
    error = share-target
    excess = max(0, lo-n, n-hi)
    return dict(target_count=target*total, actual_count=n, target_share=target, actual_share=share,
                lower=lo, upper=hi, delta_count=n-target*total, delta_pp=100*error,
                excess_count=excess, excess_pp=100*(F(excess, total) if tolerance is None
                                                   else max(F(0), abs(error)-tolerance)))


def _recount(spec, rows, selected, v, issue):
    k = len(rows)
    eps = F(spec.allocation_tolerance_pp)/100
    delta = F(spec.size_tolerance_pp)/100
    bounds, targets = {}, {}
    for p in PARTS:
        if spec.counts:
            lo = hi = spec.counts[p]
            targets[p] = F(lo, k)
        else:
            targets[p] = q = F(spec.fractions[p])
            lo, hi = max(1, ceil(k*(q-delta))), min(k, floor(k*(q+delta)))
        bounds[p] = dict(lower=lo, upper=hi)
    for p, b in bounds.items():
        b["effective_upper"] = min(b["upper"], k-sum(bounds[o]["lower"] for o in PARTS if o != p))
    if canonical_bytes(wire(v.bounds)) != canonical_bytes(bounds):
        issue("BOUNDS")
    totals = {f: Counter(getattr(r, f) for r in rows) for f in spec.stratify_by}
    sizes = F(0)
    axes = dict.fromkeys(totals, F(0))
    parts = {}
    for p, members in selected.items():
        n = len(members)
        b = bounds[p]
        data = _measure(n, k, targets[p], b["lower"], b["upper"])
        parts[p] = data
        data.update(effective_upper=b["effective_upper"], categories={}, issues=())
        if data["excess_count"]:
            issue("SIZE", partition=p, actual=n)
        sizes += (F(n, k)-targets[p])**2
        if not n:
            continue
        for axis, counts in totals.items():
            local = Counter(getattr(r, axis) for r in members)
            details = data["categories"][axis] = {}
            for name, count in counts.items():
                target = F(count, k)
                lo = max(0, ceil(n*(target-eps)))
                hi = min(n, floor(n*(target+eps)))
                details[name] = _measure(local[name], n, target, lo, hi, eps)
                error = F(local[name], n)-target
                axes[axis] += error**2
                if abs(error) > eps:
                    issue("QUOTA", factor=axis, category=name, partition=p, actual=local[name])
    defined = all(selected.values())
    result = dict(partitions=parts, j_size=sizes if defined else None,
                  j_by_axis=axes if defined else None, j=sizes+sum(axes.values()) if defined else None)
    expected = dict(result, free_groups=0, free_samples=0, complete=True, feasible=True, issues=())
    if canonical_bytes(wire(v.score)) != canonical_bytes(wire(expected)):
        issue("SCORE")
    return result


def _valid_rank(key):
    return (type(key) is tuple and len(key) in (2, 3) and type(key[0]) is int
            and 0 <= key[0] <= 2 and len(key) == (2 if key[0] else 3)
            and all(type(n) is F and n >= 0 for n in key[1:]))


def _check_attempts(v, issue):
    """Check observable invariants of the log without replaying RNG or search."""
    limits = limits_for(v.group_count)
    if (v.version != VERSION or v.limits != limits or type(v.limits) is not type(limits)
            or not 1 <= len(v.attempts) <= limits.attempts):
        issue("ALGORITHM")
        return
    if type(v.best_attempt) is not int or not 0 <= v.best_attempt < len(v.attempts):
        issue("BEST_ATTEMPT")
        return
    sizes = Counter(v.labels)
    equal = not v.spec.stratify_by and len(set(sizes.values())) == 1
    remaining = rounds = limits.budget
    terminal = None
    for i, t in enumerate(v.attempts):
        slots = limits.attempts-i
        cap = (remaining+slots-1)//slots
        max_rounds = (rounds+slots-1)//slots
        values = (t.number, t.placements, t.increments, t.assignments, t.deadlocks, t.rounds,
                  t.fast, t.exact, t.repair_exact, t.moves, t.swaps)
        if (terminal or any(type(n) is not int or n < 0 for n in values) or t.number != i
                or t.assignments != v.group_count or t.deadlocks > v.group_count
                or t.fast > limits.width*t.rounds or t.rounds > max_rounds
                or t.exact > min(cap, t.fast, limits.exact_width*t.rounds)
                or t.moves+t.swaps > min(t.exact, t.rounds) or t.repair_exact > t.exact
                or not _valid_rank(t.initial) or not _valid_rank(t.final)
                or t.final > t.initial or (t.final < t.initial) != bool(t.moves+t.swaps)
                or (t.initial[:2] == (0, 0) and t.repair_exact)
                or (t.final[:2] != (0, 0) and t.repair_exact != t.exact)):
            issue("ATTEMPT", actual=i)
            return
        if equal:
            size = next(iter(sizes.values()))
            extra = v.group_count-sum(ceil(F(b["lower"], size)) for b in v.bounds.values())
            if (t.path != "equal_size" or t.placements or t.deadlocks or t.rounds
                    or not extra <= t.increments <= 3*extra or t.final[:2] != (0, 0)):
                issue("PATH", actual=i)
        elif t.path != "general" or t.placements != 3*v.group_count or t.increments:
            issue("PATH", actual=i)
        remaining -= t.exact
        rounds -= t.rounds
        if t.final == (0, 0, 0):
            expected = terminal = "ZERO_OBJECTIVE"
            if t.initial == t.final and t.rounds:
                issue("ATTEMPT", actual=i)
        elif equal:
            expected = terminal = "EQUAL_OPTIMUM"
        elif t.stop == "STAGNATION" and (t.exact >= limits.stagnation
                                         or t.rounds >= limits.empty_rounds and
                                         t.fast <= (t.rounds-limits.empty_rounds)*limits.width):
            expected = "STAGNATION"
        else:
            expected = "BUDGET_EXHAUSTED"
            if t.exact < cap and t.rounds < max_rounds:
                issue("ATTEMPT_BUDGET", actual=i)
        if t.stop != expected:
            issue("ATTEMPT_STOP", actual=i)
        if not terminal and (not remaining or not rounds):
            terminal = "BUDGET_EXHAUSTED"
    if not terminal and len(v.attempts) == limits.attempts:
        terminal = "ATTEMPTS_EXHAUSTED"
    if not terminal or v.stop != terminal:
        issue("SEARCH_STOP")
    if ((v.attempts[v.best_attempt].final, v.best_attempt)
            != min((t.final, t.number) for t in v.attempts)
            or v.attempts[v.best_attempt].final != (0, F(0), v.score.j)):
        issue("SEARCH_SUMMARY")


def _factors(spec, rows, filters, issue):
    for name in (*spec.fixed_factors, *spec.varying_factors):
        distinct = len({getattr(r, name) for r in rows})
        if (name in spec.fixed_factors) != (distinct == 1):
            issue("FACTOR", factor=name, actual=distinct)
    for row in rows:
        if ((filters.max_relative_gap is not None and row.relative_gap > filters.max_relative_gap)
                or (filters.max_load_min is not None and row.max_load < filters.max_load_min)
                or (filters.max_load_max is not None and row.max_load > filters.max_load_max)
                or (not filters.max_load_min_inclusive and row.max_load == filters.max_load_min)
                or (not filters.max_load_max_inclusive and row.max_load == filters.max_load_max)):
            issue("QUALITY", actual=row.sample_id)


def verify(ds, rows, v):
    if (tuple(r.sample_id for r in rows) != tuple(ds.sample_ids)
            or tuple(r.sample_hash for r in rows) != tuple(ds.sample_hashes)
            or summarize(rows) != ds.statistics):
        raise CorruptPackage("Dataset metadata inconsistent with published index or statistics")
    source = source_hash(ds, [metadata_hash(row) for row in rows])
    issue = _Issues()
    matrices, distributions, measurements = {}, {}, {}
    blocked = v.status != "candidate_found"
    if blocked:
        issue("NO_CANDIDATE")
    if (v.project_id != ds.project_id or v.dataset_id != ds.dataset_id
            or v.dataset_hash != ds.dataset_hash or v.membership_hash != ds.membership_hash
            or v.publication_hash != ds.publication_hash or v.source_hash != source
            or type(v.sample_count) is not int or v.sample_count != len(rows)):
        issue("SOURCE")
    try:
        spec = _normalize(v.spec)
        if type(v.spec) is not SplitSpec or spec != v.spec or spec.dataset_id != ds.dataset_id:
            issue("POLICY")
        if specification_hash(spec, VERSION, limits_for(v.group_count)) != v.specification_hash:
            issue("SPECIFICATION_HASH")
        if report_hash("split-preview", v, "preview_hash") != v.preview_hash:
            issue("PREVIEW_HASH")
        if not blocked:
            if v.issues or v.reason_code is not None:
                issue("CANDIDATE_STATUS")
            labels = _components(rows, spec.effective_keys)
            selected = _coverage(v, rows, labels, issue)
            matrices = _matrices(selected, spec, issue)
            distributions = _distributions(selected)
            _factors(spec, rows, ds.spec.filters, issue)
            measurements = _recount(spec, rows, selected, v, issue)
            _check_attempts(v, issue)
            if assignment_hash(source, v.specification_hash, labels, v.assignments,
                               v.partitions) != v.assignment_hash:
                issue("ASSIGNMENT_HASH")
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, ProjectError, ArithmeticError):
        issue("MALFORMED_PREVIEW")
    status = "blocked" if blocked else "failed" if issue.counts else "passed"
    report = SplitAudit(ds.project_id, ds.dataset_id, ds.dataset_hash, ds.membership_hash,
                        ds.publication_hash, v.spec, source, v.specification_hash, v.assignment_hash,
                        v.preview_hash, "split_audit_v1", status, tuple(issue.examples),
                        issue.counts, matrices, distributions, measurements, "")
    return replace(report, audit_hash=report_hash("split-audit", report, "audit_hash"))
