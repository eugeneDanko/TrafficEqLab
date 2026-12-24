"""Journal consistency tests without a database or any training backend."""

from dataclasses import replace
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4

import pytest

from transport_equilibrium.analysis import AnalysisDataset, AnalysisError
from transport_equilibrium.analysis.observations import _nodes
from transport_equilibrium.artifacts import PublicationRef
from transport_equilibrium.experiments import Repetitions
from transport_equilibrium.experiments.plan_records import PlanOperation
from transport_equilibrium.registry.repositories.executions import Attempt, Execution, Node, request_key


def test_import():
    subprocess.run([sys.executable, "-I", "-B", "-c",
                    "import sys; import transport_equilibrium.analysis; "
                    "assert {'pandas', 'torch'}.isdisjoint(sys.modules)"], check=True)


def test_wrong_state_and_duplicate_seeds():
    for obj in ({}, None, SimpleNamespace(nodes=(), attempts=())):
        with pytest.raises(TypeError):
            AnalysisDataset.from_execution(obj)
    with pytest.raises(ValueError):
        Repetitions(pairs=[(0, 0), (0, 0)])


@pytest.fixture
def journal():
    uid, eid, aid = (str(uuid4()) for _ in range(3))
    op = PlanOperation("train", "TrainModel", ("prepare",), "TrainingResult", "split", "a"*64, b"{}")
    ref = PublicationRef(1, uid, "MDL-0001", 1, 1, 1, "b"*64, "c"*64)
    a = Attempt(eid, "train", aid, 1, str(uuid4()), request_key(eid, "train", aid),
                "start", "end", "SUCCEEDED", None, None)
    node = Node("train", "SUCCEEDED", None, ref, "d"*64)
    return uid, op, Execution(eid, None, "reuse_if_available", (node,), (a,))


@pytest.mark.parametrize("status", ["PENDING", "READY", "RUNNING", "FAILED", "INTERRUPTED",
                                    "BLOCKED", "CANCELLED", "WAITING_APPROVAL", "SUCCEEDED", "REUSED"])
def test_states(journal, status):
    uid, op, state = journal
    success = status in ("SUCCEEDED", "REUSED")
    node = replace(state.nodes[0], status=status) if success else Node("train", status, None)
    history = ()
    if success or status in ("FAILED", "INTERRUPTED", "RUNNING"):
        history = (replace(state.attempts[0], status=status, ended_at=None if status == "RUNNING" else "end"),)
    result = _nodes(replace(state, nodes=(node,), attempts=history), {"train": op}, uid, {})["train"]
    assert result.status == status and result.last_attempt == (history[-1] if history else None)
    assert result.missing_reason == (None if success else status)
    assert result.reference == node.reference and result.result_hash == node.result_hash


@pytest.mark.parametrize("damage", ["foreign", "mistyped", "missing", "extra", "status", "last", "attempt",
                                    "owner", "sequence", "duplicate", "running", "hash", "pinned", "policy"])
def test_bad_journal(journal, damage):
    uid, op, state = journal
    node, a = state.nodes[0], state.attempts[0]
    ref = node.reference
    pinned = {}
    if damage == "foreign":
        node = replace(node, reference=replace(ref, project_id=str(uuid4())))
    elif damage == "mistyped":
        node = replace(node, reference=replace(ref, object_id="EVL-0001"))
    elif damage == "missing":
        node = replace(node, reference=None)
    elif damage == "extra":
        node = replace(node, status="FAILED")
        a = replace(a, status="FAILED")
    elif damage == "status":
        node = replace(node, status="UNKNOWN")
    elif damage == "last":
        a = replace(a, status="FAILED")
    elif damage == "attempt":
        state = replace(state, attempts=())
    elif damage == "owner":
        a = replace(a, execution_id=str(uuid4()))
    elif damage == "sequence":
        a = replace(a, number=True)
    elif damage == "duplicate":
        state = replace(state, attempts=(a, a))
    elif damage == "running":
        a = replace(a, status="RUNNING", ended_at=None)
    elif damage == "hash":
        node = replace(node, result_hash="wrong")
    elif damage == "policy":
        state = replace(state, policy="reuse_only")
    else:
        pinned["train"] = replace(ref, content_hash="e"*64).to_dict()
        a, node = replace(a, status="REUSED"), replace(node, status="REUSED")
    state = replace(state, nodes=(node,), attempts=(a,)*len(state.attempts))
    with pytest.raises(AnalysisError) as error:
        _nodes(state, {"train": op}, uid, pinned)
    assert error.value.node_id == "train" and error.value.__cause__


def test_reference_conflict(journal):
    uid, op, state = journal
    new_id = str(uuid4())
    a = replace(state.attempts[0], node_id="second", attempt_id=new_id,
                request_key=request_key(state.execution_id, "second", new_id))
    n = replace(state.nodes[0], node_id="second", result_hash="0"*64)
    state = replace(state, nodes=(*state.nodes, n), attempts=(*state.attempts, a))
    with pytest.raises(AnalysisError, match="Conflicting output"):
        _nodes(state, {"train": op, "second": replace(op, node_id="second")}, uid, {})
