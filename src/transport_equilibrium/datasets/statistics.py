"""Statistics for selected samples only."""

from collections import Counter

from ..storage import CorruptPackage
from .records import DatasetStatistics
from .specification import CATEGORIES


def summarize(selected):
    count = len(selected)
    frequencies = [Counter(getattr(r, key) for r in selected) for key in CATEGORIES]
    pairs = {}
    singles = 0
    for r in selected:
        if r.pair_id is None:
            singles += 1
        else:
            sides = pairs.setdefault((r.network_id, r.pair_id), set())
            sides.add(r.side)
    complete = sum(len(sides) == 2 for sides in pairs.values())
    incomplete = len(pairs) - complete
    if 2 * complete + incomplete + singles != count or any(sum(f.values()) != count for f in frequencies):
        raise CorruptPackage("Unbalanced sample counts")

    def bounds(name):
        if not selected:
            return None
        return min(getattr(r, name) for r in selected), max(getattr(r, name) for r in selected)

    return DatasetStatistics(
        count, *(len({getattr(r, key) for r in selected}) for key in (
            "graph_id", "topology_hash", "network_hash", "demand_hash", "problem_hash", "sample_hash"
        )), *frequencies, *(bounds(key) for key in ("nodes", "edges", "q", "relative_gap", "max_load")),
        sum(r.max_load > 1 for r in selected), complete, incomplete, singles,
    )
