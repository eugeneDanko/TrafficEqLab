import random

import pytest

from transport_equilibrium.core.exceptions import SeedError, VersionError
from transport_equilibrium.core.randomness import _seed_digest, child_seed


def test_seed_vector():
    path = ["generation", "demand", 500, "attempt", 0]
    assert _seed_digest(42, path, 1, 1).hex() == (
        "62ff8ead9cb42b06acdb6dc35f3240606fd0fabde48c555a69cc39087bbb196a"
    )
    assert child_seed(42, path) == 7133577211087694598


def test_full_range():
    high = child_seed(0, ["x"])
    assert high == 16727029835634836333
    assert child_seed(2**64 - 1, ["x"]) == 8961389943688256159
    assert 0 <= child_seed(high, [2**63 - 1]) < 2**64
    assert child_seed(high, ["y"]) != child_seed(0, ["x", "y"])


def test_attempt_and_order():
    state = random.getstate()

    def candidate(index, attempt=0):
        return child_seed(42, ["generation", "demand", index, "attempt", attempt])

    plan = {i: candidate(i) for i in (1, 2, 3)}
    changed = {i: candidate(i, int(i == 2)) for i in (4, 3, 2, 1)}
    assert [i for i in plan if plan[i] != changed[i]] == [2]
    assert candidate(2) == plan[2]
    assert random.getstate() == state


@pytest.mark.parametrize("parent", [-1, 2**64, True, 1.0, "0", None])
def test_bad_parent(parent):
    with pytest.raises(SeedError):
        child_seed(parent, ["x"])


@pytest.mark.parametrize("path", [
    [], ("x",), "x", None, [""], [" \t"], ["\ud800"], [True], [-1], [1.0],
    [2**63], [["x"]], ["x", None],
])
def test_bad_path(path):
    with pytest.raises(SeedError):
        child_seed(1, path)


def test_unsupported_protocols():
    with pytest.raises(VersionError):
        child_seed(1, ["x"], version=2)
    with pytest.raises(VersionError):
        child_seed(1, ["x"], protocol=2)
