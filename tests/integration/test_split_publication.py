"""Transactional SPL publication on independent registry copies."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("networkx")

from test_split_package import prepared_split, case, spec
from test_dataset_publication import change
from transport_equilibrium.core.identifiers import ObjectType as T
from transport_equilibrium.publication_service import PublicationBusy
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import ObjectNotFoundError
from transport_equilibrium.registry.repositories import splits as sql
from transport_equilibrium.splitting import publication, snapshot
from transport_equilibrium.storage import CorruptPackage, PublicationConflict


def send(case, key="split"):
    p,v,a = case
    return p.splits.publish(v,audit=a,request_key=key)


def test_publish_repeat_and_sql(case):
    p,v,a = case
    r = send(case)
    assert not r.reused and str(r.split_id) == "SPL-0001"
    assert send(case) == p.splits.recover(request_key="split") == replace(r,reused=True)
    assert r.audit_hash == a.audit_hash and r.preview_hash == v.preview_hash
    with connection(p.registry.path, mode="rw") as db:
        assert db.execute("SELECT seed FROM splits").fetchone() == (str(2**64-1),)
        assert not db.execute("SELECT * FROM split_publication_plans").fetchall()
        assert db.execute("SELECT count(*) FROM split_members").fetchone() == (12,)
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        for bad in ("", "00", "01", "-1", "1.0", "1\x00", "18446744073709551616"):
            with pytest.raises(sqlite3.IntegrityError):
                db.execute("UPDATE splits SET seed=?", (bad,))
        for stmt in ("UPDATE split_members SET partition='x'", "UPDATE split_members SET position=0",
                     "UPDATE split_members SET sample_number=10000", "UPDATE splits SET dataset_pk=10000"):
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(stmt)
    other = p.splits.preview(spec(1))
    with pytest.raises(PublicationConflict):
        p.splits.publish(other,audit=p.splits.audit(other),request_key="split")
    change(p, "UPDATE split_members SET position=100 WHERE source_position=0")
    with pytest.raises(CorruptPackage):
        p.splits.recover(request_key="split")


def test_before_reserve(case,monkeypatch):
    p,v,a = case
    with pytest.raises(ObjectNotFoundError):
        p.splits.recover(request_key="missing")
    with pytest.raises(PublicationConflict):
        p.splits.recover(request_key="ds")
    for bad in (replace(a, status="failed"), replace(a, audit_hash="0"*64)):
        with pytest.raises(ValueError):
            send((p,v,bad))
    other = p.splits.preview(spec(0))
    with pytest.raises(CorruptPackage):
        send((p,other,a))
    with monkeypatch.context() as patch:
        patch.setattr(snapshot, "MAX_BYTES", 512)
        with pytest.raises(CorruptPackage):
            send(case)
    assert p.registry.ids.counters()[T.SPLIT] == 0


def test_registration_race(case,monkeypatch):
    p,v,a = case
    original = publication._Publisher.before_register

    def changed(self, op):
        original(self, op)
        change(p,"UPDATE samples SET sample_hash=printf('%064d',0) WHERE sample_number=1")

    monkeypatch.setattr(publication._Publisher, "before_register", changed)
    with pytest.raises(CorruptPackage):
        send(case)
    assert p.publications.status("split").phase == "Published"
    with connection(p.registry.path,mode="ro") as db:
        for table in ("splits","split_members"):
            assert not db.execute(f"SELECT * FROM {table}").fetchall()
        assert db.execute("SELECT count(*) FROM split_publication_plans").fetchone() == (1,)


def test_parallel(case):
    def worker(_):
        try:
            return send(case)
        except PublicationBusy:
            return None

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(worker, range(2)))
    assert sum(r is not None and not r.reused for r in results) == 1
    assert str(send(case).split_id) == "SPL-0001"


def test_corrupt_plan_and_foreign_target(case,monkeypatch):
    p,v,a = case

    def stop(self, op):
        raise RuntimeError("pause")

    with monkeypatch.context() as patch:
        patch.setattr(publication._Publisher,"before_publish",stop)
        with pytest.raises(RuntimeError):
            send(case)
    op = p.publications.status("split")
    target = p.storage.resolve("data","splits/SPL-0001")
    target.mkdir()
    (target/"foreign").write_bytes(b"keep")
    with pytest.raises((PublicationConflict,CorruptPackage)):
        p.splits.recover(request_key="split")
    assert (target/"foreign").read_bytes() == b"keep"
    assert p.storage.resolve("data",op.prepared.staging).is_dir()
    change(p,"UPDATE split_publication_plans SET plan_hash=printf('%064d',0)")
    with pytest.raises(CorruptPackage,match="checksum"):
        p.splits.recover(request_key="split")


def test_bad_files(case):
    p,v,a = case
    send(case)
    target = p.storage.resolve("data","splits/SPL-0001/train.npy")
    target.write_bytes(target.read_bytes()[:-1])
    with pytest.raises(CorruptPackage):
        p.splits.recover(request_key="split")


@pytest.mark.parametrize("point",["Reserved","Writing","Prepared","moved","Published",
                                  "inserted","deleted","Registered"])
def test_restart_in_clean_process(case,point):
    p, v, a = case
    root = p.context.paths.project_root
    child = Path(__file__).with_name("split_recovery_worker.py").resolve()
    direct = os.name == "nt" and sys.prefix != sys.base_prefix
    cmd = [sys._base_executable if direct else sys.executable, "-I", "-B", str(child)]
    env = dict(os.environ, __PYVENV_LAUNCHER__=sys.executable) if direct else None
    with subprocess.Popen(cmd+[point], cwd=root,env=env,stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,text=True) as proc:
        try:
            pool = ThreadPoolExecutor(1)
            line = pool.submit(proc.stdout.readline).result(timeout=120)
            if not line:
                pytest.fail(proc.communicate(timeout=10)[1])
            assert json.loads(line) == [proc.pid,point]
        finally:
            if proc.poll() is None:
                proc.kill()
                assert proc.wait(timeout=15) != 0
            pool.shutdown()
    # Do not open the registry here, including when a hot journal needs rollback.
    if point == "deleted":
        journal = Path(str(p.registry.path)+"-journal")
        assert journal.stat().st_size > 0
    data = json.loads(subprocess.check_output(cmd+["recover"],cwd=root,env=env,timeout=150))
    assert data["split_id"] == "SPL-0001" and data["sample_count"] == 12
    if point != "deleted":
        assert data["audit_hash"] == a.audit_hash and data["preview_hash"] == v.preview_hash
    op = p.publications.status("split")
    assert op.phase == "Registered" and op.request.content_hash == data["publication_hash"]
    with connection(p.registry.path,mode="ro") as db:
        assert db.execute("SELECT count(*) FROM split_members").fetchone() == (12,)
        assert db.execute("SELECT count(*) FROM split_publication_plans").fetchone() == (0,)
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
