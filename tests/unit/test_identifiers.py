from dataclasses import FrozenInstanceError

import pytest

from transport_equilibrium.core.exceptions import IdentifierError
from transport_equilibrium.core.identifiers import ObjectId, ObjectType


EXAMPLES = {
    ObjectType.GRAPH: "G-0001", ObjectType.BPR: "BPR-0001", ObjectType.NETWORK: "NET-0001",
    ObjectType.DEMAND: "DEM-00000001", ObjectType.DEMAND_PAIR: "PAIR-000001",
    ObjectType.SAMPLE: "SMP-00000001", ObjectType.SAMPLE_BLOCK: "BLK-000001",
    ObjectType.DATASET: "DS-0001", ObjectType.SPLIT: "SPL-0001", ObjectType.SCHEME: "SCH-0001",
    ObjectType.MODEL: "MDL-0001", ObjectType.EVALUATION: "EVL-0001", ObjectType.TASK: "TASK-001",
    ObjectType.EXPERIMENT: "EXP-001", ObjectType.RUN: "RUN-000001", ObjectType.SOLVER_JOB: "JOB-00000001",
}


@pytest.mark.parametrize("kind,example", EXAMPLES.items())
def test_format(kind, example):
    prefix, digits = example.split("-")
    assert str(ObjectId(kind, 1)) == example
    limit = 10 ** len(digits)
    for n in (1, limit - 1, limit, 2**63 - 1):
        value = ObjectId(kind, n)
        assert str(value) == prefix + "-" + str(n).zfill(len(digits))
        assert ObjectId.parse(str(value), expected_type=kind) == value


def test_identity():
    objects = {ObjectId(kind, 1): kind for kind in ObjectType}
    assert len(objects) == len(EXAMPLES) == 16
    graph = ObjectId.parse("G-0001")
    assert objects[graph] is ObjectType.GRAPH
    with pytest.raises(FrozenInstanceError):
        graph.number = 2
    with pytest.raises(IdentifierError):
        ObjectId.parse("G-0001", expected_type=ObjectType.MODEL)
    with pytest.raises(IdentifierError):
        ObjectId("G", 1)


@pytest.mark.parametrize("n", [0, -1, True, 1.0, "1", 2**63])
def test_bad_number(n):
    with pytest.raises(IdentifierError):
        ObjectId(ObjectType.GRAPH, n)


@pytest.mark.parametrize("text", [
    "G-1", "G-00001", "G-0000", "G--001", "G-+001", "g-0001", "X-0001", " G-0001",
    "G-0001\n", "G-000１", "G-9223372036854775808", "G-" + "9" * 5000, None,
])
def test_bad_text(text):
    with pytest.raises(IdentifierError):
        ObjectId.parse(text)
