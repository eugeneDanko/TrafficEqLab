from math import fsum
from statistics import mean, pstdev

import pytest

pytest.importorskip("numpy")
pytest.importorskip("networkx")
from transport_equilibrium.generation.topology.metrics.concentration import _concentration


def profile(values):
    return _concentration(values, range(len(values)), 10)


@pytest.mark.parametrize("b", [(0, 0, 4), (0, 1, 2, 1), (0.1,) * 11, (1.0, 1.0 + 1e-14)])
def test_gini(b):
    p = profile(b)
    expected = fsum(abs(x - y) for x in b for y in b) / (2 * len(b) * fsum(b))
    assert 0 <= p.gini <= 1 - 1 / len(b)
    assert p.gini == pytest.approx(expected, rel=1e-12, abs=1e-20)
    assert p.mean == pytest.approx(mean(b))
    assert p.std == pytest.approx(pstdev(b), abs=1e-15)
    assert p.cv == pytest.approx(pstdev(b) / mean(b), abs=1e-15)
    assert p.gini_reason is p.cv_reason is p.top10_share_reason is None
    if len(set(b)) == 1:
        assert p.std == p.cv == p.gini == 0


def test_zero():
    p = profile([0] * 11)
    assert p.maximizer_ids == tuple(range(11))
    assert p.top10_ids == (0, 1) and p.top10_threshold == 0
    assert p.cv is p.gini is p.top10_share is None
    assert p.cv_reason == p.gini_reason == p.top10_share_reason == "zero_sum"
    assert p.normalized() == (0,) * 11


def test_top():
    assert profile([1] * 10).top10_ids == (0,)
    p = profile([1, 1 + 5e-13, 2] + [0] * 8)
    assert p.top10_ids == (2, 0)
    assert p.top10_count == 2 and p.top10_fraction == 2 / 11
    assert p.top10_threshold == 1 + 5e-13
    assert p.top10_share == 3 / fsum(p.betweenness)
    # First two form a group relative to its maximum. The third is close
    # only to the smaller of those two, so it remains separate.
    p = profile([1 - 1.5e-12, 1 - 8e-13, 1, 0.5, 0.5] + [0] * 26)
    assert p.maximizer_ids == (1, 2)
    assert p.top10_ids == (1, 2, 0, 3)


@pytest.mark.parametrize("bad", [[], [-1], [float("nan")], [float("inf")]])
def test_invalid(bad):
    with pytest.raises(ValueError):
        profile(bad)
