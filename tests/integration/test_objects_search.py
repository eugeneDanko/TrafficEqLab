from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium.core.identifiers import ObjectType
from transport_equilibrium.registry import (
    ObjectRegistration, exists, find, find_by_hash, get, get_record,
    initialize, register, register_many, reserve, reserve_range, set_status,
)
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import (
    ObjectArgumentError, ObjectNotFoundError,
    ObjectStatusError, ObjectUnavailableError,
)
from transport_equilibrium.registry.repositories import identifiers, objects

G = ObjectType.GRAPH
DATE = datetime(2026, 1, 1, tzinfo=UTC)
HASH = "a" * 64


def item(oid):
    return ObjectRegistration(oid, 1, HASH, 1, 1, DATE)


@pytest.fixture
def path():
    with TemporaryDirectory() as temp:
        path = Path(temp) / "catalog.sqlite"
        initialize(path, project_name="test")
        yield path


@pytest.mark.parametrize("target", ["invalid", "archived", "missing"])
def test_transitions(path, target, monkeypatch):
    r = reserve(path, G, request_key="one")
    oid = r.object_id
    assert not exists(path, oid)
    for read in (get_record, get):
        with pytest.raises(ObjectNotFoundError):
            read(path, oid)
    original = register(path, r.reservation_id, item(oid))
    args = dict(expected_status="available", status=target, reason="вывод")
    inactive = set_status(path, oid, **args)
    assert inactive.status == target and inactive.status_reason == "вывод"
    assert get_record(path, oid) == inactive and not exists(path, oid)
    with pytest.raises(ObjectUnavailableError):
        get(path, oid)
    assert register(path, r.reservation_id, item(oid)) == inactive
    assert find(path).items == ()
    assert find(path, status=None).items == find(path, status=target).items == (inactive,)
    with monkeypatch.context() as patch:
        patch.setattr(objects, "_now", lambda: pytest.fail("повтор изменил время"))
        assert set_status(path, oid, **args) == inactive
    with pytest.raises(ObjectStatusError):
        set_status(path, oid, expected_status=target, status=target, reason="иная")
    for other in {"invalid", "archived", "missing"} - {target}:
        with pytest.raises(ObjectStatusError):
            set_status(path, oid, expected_status=target, status=other, reason="иная")
        with pytest.raises(ObjectStatusError):
            set_status(path, oid, expected_status=other, status="available", verified=True)
    with pytest.raises(ObjectStatusError):
        set_status(path, oid, expected_status=target, status="available")
    with pytest.raises(ObjectArgumentError):
        set_status(path, oid, expected_status=target, status="available", reason="лишняя", verified=True)
    restored = set_status(path, oid, expected_status=target, status="available", verified=True)
    assert restored == replace(original, status_updated_at=restored.status_updated_at)
    assert get(path, oid) == restored and exists(path, oid)


def test_filters(path, monkeypatch):
    r = reserve_range(path, G, count=5, request_key="batch")
    items = [item(r.object_id_at(i)) for i in range(5)]
    items[1] = replace(items[1], schema_version=2)
    items[2] = replace(items[2], content_version=2)
    items[3] = replace(items[3], content_hash="b" * 64)
    monkeypatch.setattr(objects, "_now", lambda: "2026-01-01T00:00:00Z")
    rows = register_many(path, r.reservation_id, items)
    network = reserve(path, ObjectType.NETWORK, request_key="network")
    register(path, network.reservation_id, item(network.object_id))
    hidden = set_status(path, rows[-1].object_id, expected_status="available", status="missing", reason="x")
    criteria = dict(object_type=G, content_hash=HASH, hash_protocol_version=1, content_version=1)
    assert find_by_hash(path, **criteria).items == rows[:2]
    assert find(path, **criteria, schema_version=2).items == (rows[1],)
    assert find_by_hash(path, **criteria, status=None).items == (*rows[:2], hidden)
    criteria["content_version"] = 2
    assert find_by_hash(path, **criteria).items == (rows[2],)
    criteria["hash_protocol_version"] = 2
    with pytest.raises(ObjectArgumentError):
        find_by_hash(path, **criteria)
    assert find(path, object_type=G, min_number=2, max_number=3).items == rows[1:3]
    assert find(path, object_type=G, registered_to=DATE).items == ()
    assert find(path, object_type=G, registered_from=DATE,
                registered_to=DATE + timedelta(seconds=1)).items == rows[:4]
    empty = find(path, min_number=100)
    assert not empty.items and empty.next_cursor is None


def test_pages_and_cursor(path):
    r = reserve_range(path, G, count=6, request_key="batch")
    rows = register_many(path, r.reservation_id, [item(r.object_id_at(i)) for i in range(6)])
    with connection(path, mode="rw") as db:
        db.execute("UPDATE objects SET object_pk=object_pk+100 WHERE object_number>2")
    first = find(path, object_type=G, limit=2)
    second = find(path, object_type=G, cursor=first.next_cursor, limit=2)
    last = find(path, object_type=G, cursor=second.next_cursor, limit=2)
    assert first.items + second.items + last.items == rows
    assert last.next_cursor is None
    token = first.next_cursor
    other = path.with_name("other.sqlite")
    initialize(other, project_name="other")
    with pytest.raises(ObjectArgumentError):
        find(other, object_type=G, cursor=token)
    for changed in ({"object_type": ObjectType.MODEL}, {"status": None}, {"min_number": 2},
                    {"schema_version": 1}, {"registered_from": DATE}):
        with pytest.raises(ObjectArgumentError):
            find(path, cursor=token, **({"object_type": G} | changed))
    for offset in (0, 5, 28, 52, -1):
        chars = list(token)
        chars[offset] = "A" if chars[offset] != "A" else "B"
        with pytest.raises(ObjectArgumentError):
            find(path, object_type=G, cursor="".join(chars))
    for bad in (1, "", token + "=", "!" * len(token)):
        with pytest.raises(ObjectArgumentError):
            find(path, object_type=G, cursor=bad)
    criteria = dict(object_type=G, content_hash=HASH, hash_protocol_version=1, content_version=1)
    page = find_by_hash(path, limit=4, **criteria)
    assert find_by_hash(path, cursor=page.next_cursor, **criteria).items == rows[4:]
    with pytest.raises(ObjectArgumentError):
        find_by_hash(path, cursor=page.next_cursor, **(criteria | {"content_version": 2}))


def test_query_plans(path, monkeypatch):
    for i in range(10):
        r = reserve_range(path, G, count=100, request_key=f"batch/{i}")
        register_many(path, r.reservation_id, [
            replace(item(r.object_id_at(k)), content_hash=f"{k:064x}") for k in range(100)
        ])
    queries = []

    @contextmanager
    def traced(*args, **kwargs):
        with connection(*args, **kwargs) as db:
            db.set_trace_callback(lambda sql: queries.append(sql) if "FROM objects AS o" in sql else None)
            yield db

    monkeypatch.setattr(identifiers, "connection", traced)
    get(path, "G-0555")
    with traced(path, mode="ro") as db:
        assert len(objects._registered(db, 5)) == 100
    assert len(find(path, object_type=G).items) == 100
    matches = find_by_hash(path, object_type=G, content_hash=f"{42:064x}",
                           hash_protocol_version=1, content_version=1)
    assert len(matches.items) == 10
    indexes = ("sqlite_autoindex_objects_1", "objects_by_reservation", "objects_by_status", "objects_by_hash")
    with connection(path, mode="ro") as db:
        for sql, index in zip(queries, indexes, strict=True):
            details = [row[3] for row in db.execute("EXPLAIN QUERY PLAN " + sql)]
            print(details)
            assert index in details[0]
            assert not any("TEMP B-TREE" in detail for detail in details)
    assert find(path, limit=1000).next_cursor is None
