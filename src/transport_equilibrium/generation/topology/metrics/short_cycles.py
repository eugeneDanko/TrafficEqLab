"""Short undirected cycles on validated adjacency, without cycle enumeration."""

from math import comb


def _participation(adj, roads):
    neighbors = list(map(set, adj))
    triangles = tuple(len(neighbors[u] & neighbors[v]) for u, v in roads)
    rank = [(len(row), v) for v, row in enumerate(adj)]
    indices = {road: i for i, road in enumerate(roads)}
    squares = [0] * len(roads)
    for v, row in enumerate(adj):
        # Only the highest ranked vertex of a cycle can act as v. Reset
        # only the groups reached from v, even on a large sparse graph.
        groups = {}
        for a in row:
            if rank[a] < rank[v]:
                for w in adj[a]:
                    if rank[w] < rank[v]:
                        groups[w] = groups.get(w, 0) + 1
        if not groups:
            continue
        # Each path has h-1 partners through a different intermediary.
        for a in row:
            if rank[a] < rank[v]:
                va = indices[v, a] if v < a else indices[a, v]
                for w in adj[a]:
                    h = groups.get(w, 0)
                    if h > 1:
                        aw = indices[a, w] if a < w else indices[w, a]
                        squares[va] += h - 1
                        squares[aw] += h - 1
    return triangles, tuple(squares)


def _cliques(adj):
    rank = [(len(row), v) for v, row in enumerate(adj)]
    higher = [{v for v in row if rank[u] < rank[v]} for u, row in enumerate(adj)]
    count = 0
    for u, row in enumerate(higher):
        for v in row:
            common = row & higher[v]
            # The first edge fixes the two lowest vertices. Each higher
            # edge inside their common neighborhood completes one clique.
            if len(common) >= 2:
                count += sum(len(higher[w] & common) for w in common)
    return count


def _chorded(adj, triangles):
    incidences = sum(comb(t, 2) for t in triangles)
    # A doubly chorded perimeter was counted twice, three per K4.
    return incidences - 3 * _cliques(adj) if incidences else 0


def _long_girth(adj):
    """Minimum over all BFS roots removes any shared prefix of the two paths."""
    best = len(adj) + 1
    for source in range(len(adj)):
        distance = [-1] * len(adj)
        parent = [-1] * len(adj)
        distance[source] = 0
        queue = [source]
        for u in queue:
            for v in adj[u]:
                if distance[v] < 0:
                    distance[v] = distance[u] + 1
                    parent[v] = u
                    queue.append(v)
                elif parent[u] != v and parent[v] != u:
                    best = min(best, distance[u] + distance[v] + 1)
                    if best == 5:
                        return best
    if not 5 <= best <= len(adj):
        raise ValueError("Inconsistent long cycle length")
    return best
