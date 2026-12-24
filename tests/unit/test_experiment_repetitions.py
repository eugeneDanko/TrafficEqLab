"""EXP-001.3 seed derivation, immutable input and versioned scientific identity."""

from dataclasses import FrozenInstanceError
import json

import pytest

from transport_equilibrium.core.hashing import canonical_bytes, content_hash
from transport_equilibrium.core.randomness import child_seed
from transport_equilibrium.experiments import Repetitions
from transport_equilibrium.experiments import repetitions
from transport_equilibrium.experiments.identity import run_hash


MAX = 2**64 - 1


@pytest.mark.parametrize("kwargs", [
    {}, dict(count=2), dict(parent_seed=0), dict(count=True, parent_seed=1),
    dict(count=0, parent_seed=1), dict(count=-1, parent_seed=1), dict(count=1.0, parent_seed=1),
    dict(count=2**63, parent_seed=1), dict(pairs=None, count=1, parent_seed=0),
    dict(pairs=[(1, 2)], count=1), dict(pairs=[(1, 2)], parent_seed=None),
    dict(pairs=[(1, 2)], parent_seed=0, count=1),
    dict(pairs=[]), dict(pairs=()), dict(pairs={(1, 2)}), dict(pairs={"a": [1, 2]}),
    dict(pairs=iter([(1, 2)])), dict(pairs="12"), dict(pairs=[1, 2]),
    dict(pairs=[(1,)]), dict(pairs=[(1, 2, 3)]), dict(pairs=[{1, 2}]),
    dict(pairs=[{1: 2, 3: 4}]), dict(pairs=[(1, 0), (1, 1), [1, 0]]),
])
def test_invalid_forms(kwargs):
    with pytest.raises(ValueError):
        Repetitions(**kwargs)


@pytest.mark.parametrize("value", [False, True, None, "1", 1.0, -1, MAX + 1, 10**400])
def test_strict_seeds_in_each_role(value):
    for kwargs in (dict(count=1, parent_seed=value), dict(pairs=[(value, 1)]), dict(pairs=[[0, value]])):
        with pytest.raises(ValueError, match="uint64"):
            Repetitions(**kwargs)


def test_roles_prefix_core_and_canonical_parent():
    first = Repetitions(count=2, parent_seed=42)
    assert first.pairs == ((7967430798415940063, 4381731803825210983),
                           (9997769064774523659, 4844645605137088536))
    assert Repetitions(count=12, parent_seed=42).pairs[:2] == first.pairs
    for parent in (0, 42, MAX):
        spec = Repetitions(count=4, parent_seed=parent)
        assert spec.count == 4 and type(spec.parent_seed) is int
        assert json.loads(canonical_bytes(spec.to_dict())) == dict(count=4, parent_seed=str(parent))
        assert spec.pairs == tuple(
            tuple(child_seed(parent, ["experiments", "repetition", i, role]) for role in ("model", "shuffle"))
            for i in range(4)
        )


def test_repeated_derived_pair_is_not_independent(monkeypatch):
    monkeypatch.setattr(repetitions, "child_seed", lambda parent, path: 0)
    with pytest.raises(ValueError, match="Duplicate.*1"):
        Repetitions(count=2, parent_seed=123)


def test_pairs_freeze_copy_and_share_individual_seeds():
    pairs = [[MAX, 0], (0, 0), [0, MAX], (MAX, MAX)]
    spec = Repetitions(pairs=pairs)
    pairs[0][0] = 9
    pairs.clear()
    spec.to_dict()["pairs"][0].clear()
    assert spec.count == 4 and spec.parent_seed is None
    assert spec.pairs == ((MAX, 0), (0, 0), (0, MAX), (MAX, MAX))
    assert all(type(seed) is int for pair in spec.pairs for seed in pair)
    assert json.loads(canonical_bytes(spec.to_dict()))["pairs"] == [
        [str(MAX), "0"], ["0", "0"], ["0", str(MAX)], [str(MAX), str(MAX)]]
    with pytest.raises(FrozenInstanceError):
        spec.pairs = ()
    with pytest.raises(TypeError):
        spec.pairs[0][1] = MAX


def test_run_hash_version_fields_and_role_order():
    digest = "a" * 64
    expected = content_hash("experiment-run", {
        "condition_hash": digest, "model_seed": str(MAX), "shuffle_seed": "0",
    }, version=1)
    assert run_hash(digest, MAX, 0) == expected
    assert len({expected, run_hash(digest, 0, MAX), run_hash(digest, MAX, 1),
                run_hash(digest, MAX-1, 0), run_hash("b"*64, MAX, 0)}) == 5
