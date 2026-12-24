from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

from transport_equilibrium.core.identifiers import ObjectId, ObjectType
from transport_equilibrium.registry import (
    cancel_reservation, get_reservation, get_reservation_by_key, reserve, reserve_range,
)
from transport_equilibrium.registry.exceptions import ReservationArgumentError
from transport_equilibrium.registry.records import ReservationRecord


@pytest.mark.parametrize("bad", [0, -1, 2**63, True, False, 1.0, "1", None])
def test_bad_positive_integer(bad):
    with pytest.raises(ReservationArgumentError):
        reserve_range(None, ObjectType.GRAPH, count=bad, request_key="x")
    for lookup in (get_reservation, cancel_reservation):
        with pytest.raises(ReservationArgumentError):
            lookup(None, bad)


@pytest.mark.parametrize("bad", ["", " ", " x", "x ", "\ty", "z\n", "\0", "a\0b", "\ud800", None, 1])
def test_bad_key(bad):
    with pytest.raises(ReservationArgumentError):
        reserve(None, ObjectType.GRAPH, request_key=bad)
    with pytest.raises(ReservationArgumentError):
        get_reservation_by_key(None, bad)


@pytest.mark.parametrize("bad", [None, "G", "GRAPH", 1, True])
def test_bad_type(bad):
    with pytest.raises(ReservationArgumentError):
        reserve(None, bad, request_key="x")


def test_index():
    now = datetime.now(UTC)
    record = ReservationRecord(1, ObjectType.SAMPLE, 12, 14, "x", "reserved", now, now)
    assert record.object_id is None and record.count == 3
    assert record.object_id_at(0) == ObjectId(ObjectType.SAMPLE, 12)
    assert record.object_id_at(2) == ObjectId(ObjectType.SAMPLE, 14)
    for index in (-1, 3):
        with pytest.raises(IndexError):
            record.object_id_at(index)
    for index in (True, 1.0, None):
        with pytest.raises(ReservationArgumentError):
            record.object_id_at(index)
    with pytest.raises(FrozenInstanceError):
        record.last_number = 99
