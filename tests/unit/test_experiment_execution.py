"""Execution identities and strict admission, without a numerical backend."""

from copy import deepcopy
from inspect import signature
import subprocess
import sys

import pytest

from transport_equilibrium.experiments import execute_plan
from transport_equilibrium.experiments.identity import evaluation_hash, evaluation_key


def test_no_implicit_authorization_or_import():
    assert tuple(signature(execute_plan).parameters) == ("plan", "project")
    for value in (None, {}, {"version": 1}, object()):
        with pytest.raises(TypeError, match="ExecutionPlan"):
            execute_plan(value, project=None)
    subprocess.run([sys.executable, "-I", "-B", "-c", """
import sys
from transport_equilibrium.experiments import execute_plan, RunResult, OperationResult, ExecutionResult
assert not {'torch', 'numpy', 'h5py'}.intersection(sys.modules)
"""], check=True, timeout=30)


def test_scientific_evaluation_hash_and_key():
    doc = dict(model_hash="a"*64, partition="val", samples=[{"mae": 1.0}], seconds={"total": 1.5})
    original = deepcopy(doc)
    digest = evaluation_hash(doc)
    assert evaluation_hash(dict(doc, seconds={"total": 0.1})) == digest
    assert evaluation_hash(dict(doc, samples=[])) != digest and doc == original
    params = dict(evaluation={"partition": "val"}, procedure="evaluate-v1", metrics=["m"],
                  partition_fingerprint="fp", output_spec=dict(unit="veh/h"))
    key = evaluation_key(params, doc["model_hash"])
    assert key != evaluation_key(params, "b"*64)
    for field in params:
        assert key != evaluation_key(dict(params, **{field: "changed"}), doc["model_hash"])
