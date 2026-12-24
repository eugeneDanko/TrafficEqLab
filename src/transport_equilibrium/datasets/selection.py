"""Filter before global deduplication, then select independently of scan order."""

from collections import defaultdict
from dataclasses import dataclass
from math import isclose

from ..core.identifiers import ObjectId
from ..core.randomness import child_seed
from .records import DatasetPreview, QuotaSummary
from .statistics import summarize

VERSION = 1


@dataclass(frozen=True, slots=True)
class _Candidate:
    sample_id: ObjectId
    graph_id: ObjectId
    network_id: ObjectId
    pair_id: ObjectId | None
    side: int
    topology_hash: str
    network_hash: str
    demand_hash: str
    problem_hash: str
    sample_hash: str
    family: str
    scenario: str
    pattern: str
    regime: str
    q: float
    relative_gap: float
    max_load: float
    nodes: int
    edges: int


def _outside(value, low, high, *, approximate=False):
    for bound, outside in ((low, low is not None and value < low),
                           (high, high is not None and value > high)):
        if outside and not (approximate and isclose(value, bound, rel_tol=1e-12, abs_tol=1e-9)):
            return True
    return False


def _reason(f, allowed, r, n, e):
    if (any(getattr(r, key) not in values for key, values in allowed.items())
            or _outside(n, f.nodes_min, f.nodes_max) or _outside(e, f.edges_min, f.edges_max)):
        return "network"
    if f.scenarios and r.scenario not in f.scenarios:
        return "bpr"
    if ((f.patterns and r.pattern not in f.patterns) or (f.regimes and r.regime not in f.regimes)
            or _outside(r.q, f.q_min, f.q_max, approximate=True)):
        return "od"
    paired = r.pair_id is not None
    if ((f.paired is not None and f.paired != paired)
            or (f.side is not None and (not paired or r.side != f.side))):
        return "pairing"
    if ((f.max_relative_gap is not None and r.relative_gap > f.max_relative_gap)
            or _outside(r.max_load, f.max_load_min, f.max_load_max)
            or (not f.max_load_min_inclusive and r.max_load == f.max_load_min)
            or (not f.max_load_max_inclusive and r.max_load == f.max_load_max)):
        return "solution"


def collect(spec, rows):
    f = spec.filters
    allowed = {key: set(values) for key, values in (
        ("graph_id", f.graph_ids), ("network_id", f.network_ids),
        ("topology_hash", f.topology_hashes), ("family", f.families)
    ) if values}
    excluded = dict.fromkeys(("network", "bpr", "od", "pairing", "solution"), 0)
    best = {}
    total = 0
    for r, n, e in rows:
        total += 1
        reason = _reason(f, allowed, r, n, e)
        if reason:
            excluded[reason] += 1
            continue
        key = getattr(r, spec.deduplication)
        old = best.get(key)
        if old is None or (r.relative_gap, r.sample_id.number) < (old.relative_gap, old.sample_id.number):
            best[key] = _Candidate(
                r.sample_id, r.graph_id, r.network_id, r.pair_id, r.side, r.topology_hash,
                r.network_hash, r.demand_hash, r.problem_hash, r.sample_hash, r.family,
                r.scenario, r.pattern, r.regime, r.q, r.relative_gap, r.max_load, n, e,
            )
    return total, excluded, best.values()


def priority(spec, item):
    number = item.sample_id.number
    path = ["datasets", "selection", VERSION, spec.selection]
    if spec.selection == "stratified":
        path.extend((spec.stratify_by, getattr(item, spec.stratify_by)))
    return child_seed(spec.seed, [*path, number]), number


def finish(spec, uid, total, excluded, candidates):
    unique = len(candidates)
    filtered = total - sum(excluded.values())
    quotas = {}
    if spec.selection == "all":
        requested, selected = unique, list(candidates)
    elif spec.selection == "random":
        requested = spec.size
        selected = sorted(candidates, key=lambda r: priority(spec, r))[:requested]
    else:
        requested = sum(spec.quotas.values())
        selected = []
        groups = defaultdict(list)
        for r in candidates:
            groups[getattr(r, spec.stratify_by)].append(r)
        for category, quota in spec.quotas.items():
            group = groups[category]
            group.sort(key=lambda r: priority(spec, r))
            take = min(quota, len(group))
            selected.extend(group[:take])
            quotas[category] = QuotaSummary(quota, len(group), take, quota - take)
    selected.sort(key=lambda r: r.sample_id.number)
    ids = tuple(r.sample_id for r in selected)
    count = len(ids)
    deficit = requested - count
    if (not 0 <= count <= unique <= filtered <= total or deficit < 0 or len(set(ids)) != count
            or (quotas and sum(q.deficit for q in quotas.values()) != deficit)):
        raise RuntimeError("Unbalanced selection counts")
    reasons = tuple(key for key, active in (("empty", not count), ("deficit", deficit)) if active)
    return DatasetPreview(
        spec, uid, VERSION, ids, tuple(r.sample_hash for r in selected), spec.repeated_input_count,
        total, filtered, excluded, unique, filtered - unique, requested, count, deficit, quotas,
        not reasons, reasons, summarize(selected),
    )
