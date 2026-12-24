"""Direct small-graph reference independent of ranked two-step groups."""

from math import comb

import pytest

nx = pytest.importorskip("networkx")
pytest.importorskip("numpy")
from transport_equilibrium.generation.topology.metrics import short_cycles as sc


def test_skip_cliques_and_sparse_star(monkeypatch):
    monkeypatch.setattr(sc, "_cliques", lambda *_: pytest.fail("unnecessary K4 search"))
    n = 10000
    adj = [list(range(1, n))] + [[0] for _ in range(1, n)]
    t, q = sc._participation(adj, [(0, i) for i in range(1, n)])
    assert t == q == (0,) * (n - 1)
    assert sc._chorded(adj, t) == 0


@pytest.mark.parametrize("n", [4, 5, 9, 20])
def test_complete(n):
    g = nx.complete_graph(n)
    adj = [list(g[i]) for i in g]
    t, q = sc._participation(adj, sorted(g.edges))
    assert sum(t) == 3 * comb(n, 3)
    assert sum(q) == 12 * comb(n, 4)
    assert sc._cliques(adj) == comb(n, 4)
    assert sc._chorded(adj, t) == 3 * comb(n, 4)


def test_girth_late_shorter():
    g = nx.disjoint_union(nx.cycle_graph(9), nx.cycle_graph(6))
    # The long connector makes the first BFS minimum nine.
    nx.add_path(g, [0, 15, 16, 17, 9])
    assert sc._long_girth([list(g[i]) for i in range(len(g))]) == 6


def test_girth_tail():
    g = nx.path_graph(31)
    nx.add_cycle(g, [30, 31, 32, 33, 34])
    assert sc._long_girth([list(g[i]) for i in range(len(g))]) == 5
