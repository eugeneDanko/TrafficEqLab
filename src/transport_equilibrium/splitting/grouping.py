"""Stream metadata once. Keep only index positions, keys and factor summaries."""

from collections import Counter, defaultdict
from operator import attrgetter

from ..storage import CorruptPackage
from .records import SplitGroup
from .specification import AXES, FACTORS


class _Components:
    def __init__(self, n):
        # Roots store negative component sizes. Other entries point to parents.
        self.parent = [-1] * n

    def find(self, i):
        p = self.parent
        while p[i] >= 0:
            if p[p[i]] >= 0:
                p[i] = p[p[i]]
            i = p[i]
        return i

    def union(self, i, j):
        a, b = self.find(i), self.find(j)
        if a != b:
            p = self.parent
            if p[a] > p[b]:
                a, b = b, a
            p[a] += p[b]
            p[b] = a


def group(spec, ids, hashes, rows):
    k = len(ids)
    if not k or len(hashes) != k:
        raise CorruptPackage("Invalid Dataset index length")
    components = _Components(k)
    rules = [(attrgetter(*key.split("+")), {}) for key in spec.effective_keys]
    unique = {key: set() for key in (*FACTORS, "problem_hash", "sample_hash")}
    pairs = defaultdict(set)
    singles = 0
    categories = []
    axes = attrgetter(*AXES)
    for i, row in enumerate(rows):
        if (i >= k or row.sample_id != ids[i] or row.sample_hash != hashes[i]
                or (i and row.sample_id.number <= ids[i-1].number)):
            raise CorruptPackage(f"Dataset metadata mismatch at position {i}")
        for key, first in rules:
            value = key(row)
            if value is not None:
                representative = first.setdefault(value, i)
                if representative != i:
                    components.union(i, representative)
        for key, values in unique.items():
            values.add(getattr(row, key))
        categories.append(axes(row))
        if row.pair_id is None:
            singles += 1
        else:
            pairs[row.pair_id].add(row.side)
    if len(categories) != k:
        raise CorruptPackage(f"Expected {k} metadata records, found {len(categories)}")
    del rules

    positions = defaultdict(list)
    for i in range(k):
        positions[components.find(i)].append(i)
    groups = []
    frequencies = {axis: Counter() for axis in AXES}
    for indices in positions.values():
        members = tuple(ids[i] for i in indices)
        counts = {}
        for j, axis in enumerate(AXES):
            counts[axis] = Counter(categories[i][j] for i in indices)
            frequencies[axis].update(counts[axis])
        groups.append(SplitGroup(members[0], members, len(members), counts))

    complete = sum(len(sides) == 2 for sides in pairs.values())
    stats = dict(
        distinct={name: len(values) for name, values in unique.items()},
        complete_pairs=complete, incomplete_pairs=len(pairs)-complete, singletons=singles,
        ranges={key: (min(unique[key]), max(unique[key])) for key in ("q", "nodes", "edges")},
        category_counts=frequencies,
        shares={axis: {v: n/k for v, n in frequencies[axis].items()} for axis in spec.stratify_by},
    )
    return tuple(groups), stats
