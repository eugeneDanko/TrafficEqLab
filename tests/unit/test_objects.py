from dataclasses import replace
from datetime import UTC, datetime

import pytest

from transport_equilibrium.registry import ObjectRegistration, exists, find, find_by_hash, register, set_status
from transport_equilibrium.registry.exceptions import ObjectArgumentError

ITEM = ObjectRegistration("G-0001", 1, "a" * 64, 1, 1, datetime(2026, 1, 1, tzinfo=UTC))


@pytest.mark.parametrize("oid", [
    "G-1", "g-0001", "G-00001", "G-0000", "G-000１", "G-9223372036854775808", None, True,
    "BPR-0001", "DEM-00000001", "PAIR-000001", "SMP-00000001", "TASK-001", "RUN-000001", "JOB-00000001",
])
def test_bad_id(oid):
    with pytest.raises(ObjectArgumentError):
        exists(None, oid)
    with pytest.raises(ObjectArgumentError):
        register(None, 1, replace(ITEM, object_id=oid))


@pytest.mark.parametrize("field,bad", [
    ("schema_version", 0), ("schema_version", True), ("schema_version", 2**63),
    ("content_version", -1), ("content_version", False), ("content_version", 2**63),
    ("hash_protocol_version", True), ("hash_protocol_version", 2),
    ("content_hash", "A"*64), ("content_hash", "b"*63), ("content_hash", "a"*64 + "\0"),
    ("content_hash", None), ("created_at", "2026-01-01T00:00:00Z"),
    ("created_at", datetime(2026, 1, 1)), ("created_at", ITEM.created_at.replace(microsecond=1)),
])
def test_bad_input(field, bad):
    with pytest.raises(ObjectArgumentError):
        register(None, 1, replace(ITEM, **{field: bad}))


@pytest.mark.parametrize("rid", [True, 0, 2**63, 1.0])
def test_bad_reservation_id(rid):
    with pytest.raises(ObjectArgumentError):
        register(None, rid, ITEM)


@pytest.mark.parametrize("reason", [None, "", "\t ", "broken\0", "\ud800", 1])
def test_reason(reason):
    with pytest.raises(ObjectArgumentError):
        set_status(None, "G-0001", expected_status="available", status="invalid", reason=reason)


@pytest.mark.parametrize("verified", [0, 1, None, "true"])
def test_verified(verified):
    with pytest.raises(ObjectArgumentError):
        set_status(None, "G-0001", expected_status="missing", status="available", verified=verified)


@pytest.mark.parametrize("args", [
    {"limit": 0}, {"limit": 1001}, {"limit": True}, {"limit": 1.5}, {"status": "reserved"},
    {"min_number": 0}, {"max_number": 2**63}, {"min_number": 4, "max_number": 3},
    {"schema_version": True}, {"registered_to": datetime(2026, 1, 1)},
    {"registered_from": ITEM.created_at, "registered_to": ITEM.created_at},
    {"content_hash": ITEM.content_hash}, {"hash_protocol_version": 1}, {"content_version": 1},
])
def test_bad_filter(args):
    with pytest.raises(ObjectArgumentError):
        find(None, **args)


def test_missing_hash_parts():
    from transport_equilibrium.core.identifiers import ObjectType
    with pytest.raises(ObjectArgumentError):
        find_by_hash(None, object_type=ObjectType.GRAPH, content_hash=None,
                     hash_protocol_version=None, content_version=None)
