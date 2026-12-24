from types import SimpleNamespace
import pytest

from transport_equilibrium.splitting import SplitSpec
from transport_equilibrium.splitting.audit import _Issues, _KEYS, _matrices, _components


def row(i):
    return SimpleNamespace(**{key: i for key in _KEYS if "+" not in key})


@pytest.mark.parametrize("strategy", ["random_problem", "unseen_network", "unseen_demand", "unseen_topology"])
def test_active_keys_individually(strategy):
    spec = SplitSpec("policy","DS-0001",strategy,42)
    for name in spec.effective_keys:
        a, b, d = row(1), row(2), row(3)
        for key in name.split("+"):
            setattr(b, key, getattr(a, key))
        assert _components((a,b,d), spec.effective_keys) == (1,1,3)
        issue = _Issues()
        m = _matrices(dict(train=[a], val=[b], test=[d]), spec, issue)
        assert m[name]["forbidden"] and m[name]["matrix"][0][1] == 1
        assert any(i.factor == name for i in issue.examples)


def test_transitive_optional_overlap_and_examples():
    spec = SplitSpec("policy","DS-0001","random_problem",42)
    a, b, d = row(1), row(2), row(3)
    a.pair_id = b.pair_id = d.pair_id = None
    a.network_id = b.network_id
    issue = _Issues()
    m = _matrices(dict(train=[a], val=[b], test=[d]), spec, issue)
    assert not issue.counts and m["network_id"]["matrix"][0][1] == 1
    assert not m["network_id"]["forbidden"] and not any(map(any,m["pair_id"]["matrix"]))
    a.sample_hash = b.sample_hash
    d.problem_hash = b.problem_hash
    assert _components((a,b,d), spec.effective_keys) == (1,1,1)
    for _ in range(50):
        issue("EXAMPLE")
    assert issue.counts["EXAMPLE"] == 50 and len(issue.examples) == 20


def test_quota_violation_with_correct_sizes():
    from test_split_allocation import build
    from test_split_preview import show
    from transport_equilibrium.splitting.audit import _recount

    a = build([1]*6, (2,2,2), {"family":"aaabbb"}, allocation_tolerance_pp=0)
    v = show(a)
    assert v.score.feasible and v.score.j == 0
    rows = [SimpleNamespace(family=f) for f in "aaabbb"]
    issue = _Issues()
    measured = _recount(a.spec, rows, dict(train=rows[:2],val=rows[2:4],test=rows[4:]), v, issue)
    assert measured["j"] == 1 and measured["j_size"] == 0
    assert issue.counts == {"QUOTA":4, "SCORE":1}
