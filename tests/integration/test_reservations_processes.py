"""Два независимых писателя с барьером перед BEGIN IMMEDIATE."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium.core.identifiers import ObjectType
from transport_equilibrium.registry import counters, get_reservation_by_key, initialize
from transport_equilibrium.registry.database import connection

WORKER = """
import json, sys
from contextlib import contextmanager
from transport_equilibrium.core.identifiers import ObjectType
from transport_equilibrium.registry.repositories import identifiers

transaction = identifiers.write_transaction

@contextmanager
def synchronized(db):
    print("ready", flush=True)
    if input() != "go":
        raise RuntimeError("barrier")
    with transaction(db) as active:
        yield active

identifiers.write_transaction = synchronized
r = identifiers.reserve_range(sys.argv[1], ObjectType.SAMPLE, count=int(sys.argv[3]), request_key=sys.argv[2])
print(json.dumps([r.reservation_id, r.first_number, r.last_number]))
"""


def run_workers(path, requests):
    workers = []
    try:
        for key, count in requests:
            workers.append(subprocess.Popen(
                [sys.executable, "-I", "-B", "-c", WORKER, str(path), key, str(count)],
                cwd=path.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            ))
        for proc in workers:
            assert proc.stdout.readline().strip() == "ready"
        for proc in workers:
            proc.stdin.write("go\n")
            proc.stdin.flush()
        outputs = []
        for proc in workers:
            output, _ = proc.communicate(timeout=30)
            assert proc.returncode == 0
            outputs.append(json.loads(output))
        return outputs
    finally:
        for proc in workers:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


@pytest.mark.parametrize("same", [False, True])
def test_processes(same):
    with TemporaryDirectory() as temp:
        path = Path(temp) / "race.sqlite"
        initialize(path, project_name="parallel")
        assert counters(path)[ObjectType.SAMPLE] == 0
        requests = [("a", 100), ("a", 100) if same else ("b", 200)]
        a, b = run_workers(path, requests)
        if same:
            assert a == b and a[1:] == [1, 100]
        else:
            assert a[0] != b[0]
            assert a[2] - a[1] == 99 and b[2] - b[1] == 199
            first, last = sorted((a, b), key=lambda row: row[1])
            assert first[1] == 1 and last[1] == first[2] + 1 and last[2] == 300
        expected = 100 if same else 300
        assert counters(path)[ObjectType.SAMPLE] == expected
        assert run_workers(path, [requests[0]]) == [a]
        assert get_reservation_by_key(path, "a").reservation_id == a[0]
        assert counters(path)[ObjectType.SAMPLE] == expected
        with connection(path, mode="ro") as db:
            total, = db.execute("SELECT COUNT(*) FROM id_reservations").fetchone()
            assert total == (1 if same else 2)
