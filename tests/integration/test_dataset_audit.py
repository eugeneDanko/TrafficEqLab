"""Only copies of disposable v7 projects are used here."""

from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import shutil
import stat

import pytest

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("networkx")

from test_dataset_publication import create, generate, change
from test_dataset_access import tree, reseal
from test_dataset_samples import path_for
from transport_equilibrium import Project
from transport_equilibrium.core.exceptions import IdentifierError
from transport_equilibrium.datasets import DatasetAudit, DatasetSpec, files
from transport_equilibrium.datasets import audit as engine
from transport_equilibrium.registry.repositories import datasets as sql
from transport_equilibrium.registry.exceptions import RegistryNotInitializedError
from transport_equilibrium.storage import CorruptPackage, Storage
from transport_equilibrium.storage.manifest import NAME

DS = "DS-0001"


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    root = tmp_path_factory.mktemp("audit")
    p = create(root)
    _, a = generate(p, "a")
    _, b = generate(p, "b")
    preview = p.datasets.preview(DatasetSpec("audit", sample_ids=[a[0], b[0], b[1]], deduplication="sample_id"))
    p.datasets.publish(preview, request_key="one")
    return root


@pytest.fixture
def p(template, tmp_path):
    return Project.open(shutil.copytree(template, tmp_path / "copy"))


def audit(p, level="standard", limit=1000, oid=DS):
    before = tree(p)
    report = p.datasets.audit(oid, level=level, max_issues=limit)
    assert before == tree(p)
    assert isinstance(report, DatasetAudit) and report.level == level
    assert report.duration >= 0 and report.checked_at.endswith("Z")
    datetime.fromisoformat(report.checked_at)
    assert report.checks.graphs == report.checks.networks == report.checks.blocks == report.checks.samples == "skipped"
    c = report.counts
    assert c.checked_samples == c.passed_samples == c.failed_samples == c.blocked_samples == 0
    assert c.checked_graphs == c.checked_networks == c.checked_blocks == 0
    assert c.error_count == len(report.errors) + report.omitted_issues
    assert not report.warnings and not c.warning_count
    obj = json.dumps(report.to_dict(), allow_nan=False)
    assert str(p.context.paths.project_root).replace("\\","\\\\") not in obj
    return report


def codes(a):
    assert not a.ok
    return [i.code for i in a.errors]


def folder(p):
    return p.storage.resolve("data", f"datasets/{DS}")


def test_valid(p):
    ds = p.datasets.load(DS, verify="full")
    q = audit(p, "quick")
    assert q.ok and q.checks.hashes == q.checks.dependencies == q.checks.membership == "skipped"
    assert q.dataset_hash is q.publication_hash is None
    a = audit(p, oid=ds.dataset_id)
    assert a.ok and a.checks.membership == a.checks.statistics == a.checks.dependencies == "passed"
    assert a.dataset_hash == ds.dataset_hash and a.publication_hash == ds.publication_hash
    assert q.counts.expected_samples == a.counts.expected_samples == 3
    assert q.project_id == a.project_id == p.project_id
    assert p.datasets.audit(DS).level == "standard" and "PASSED" in repr(a)


def test_arguments(p, monkeypatch):
    monkeypatch.setattr(sql, "session", lambda *_: pytest.fail("early IO"))
    for v in ("DS-1", "G-0001", None, 2):
        with pytest.raises((IdentifierError, TypeError)):
            p.datasets.audit(v)
    for level in ("bad", 1, None):
        with pytest.raises(ValueError):
            p.datasets.audit(DS, level=level)
    with pytest.raises(ValueError):
        p.datasets.audit(DS, level="full", max_issues=0)
    for v in (0,-1,None,True,False,"1",1.0):
        with pytest.raises(ValueError if type(v) is int else TypeError):
            p.datasets.audit(DS, max_issues=v)


def test_absent(p):
    a = audit(p, oid="DS-0999")
    assert codes(a) == ["DATASET_NOT_FOUND"] and a.counts.expected_samples is None
    assert a.checks.manifest == a.checks.files == "blocked"
    p.registry.path.rename(p.registry.path.with_suffix(".moved"))
    with pytest.raises(RegistryNotInitializedError):
        p.datasets.audit(DS)


@pytest.mark.parametrize("query,code", [
    ("UPDATE objects SET status='missing',status_reason='test' WHERE object_type='DS'", "DATASET_UNAVAILABLE"),
    ("UPDATE publications SET handler='wrong' WHERE object_type='DS'", "REGISTRATION_MISMATCH"),
    ("UPDATE publications SET address='datasets/DS-0999/files.manifest.json' WHERE object_type='DS'", "REGISTRATION_MISMATCH"),
    ("UPDATE id_reservations SET request_key='wrong' WHERE object_type='DS'", "REGISTRATION_MISMATCH"),
    ("INSERT INTO dataset_publication_plans SELECT publication_id,1,1,'{}','{}',zeroblob(8),"
     "zeroblob(32),printf('%064d',0) FROM publications WHERE object_type='DS'", "REGISTRATION_MISMATCH"),
])
def test_registration(p, query, code, monkeypatch):
    change(p, query)
    monkeypatch.setattr(Storage, "resolve", lambda *_: pytest.fail("unsafe path"))
    for level in ("quick", "standard"):
        a = audit(p, level)
        assert codes(a) == [code]
        assert a.checks.registration == "failed" and a.checks.files == "blocked"


@pytest.mark.parametrize("remove", [False, True])
def test_manifest(p, remove):
    path = folder(p) / NAME
    if remove:
        path.unlink()
    else:
        path.write_bytes(b"{}")
    a = audit(p)
    assert codes(a) == ["MANIFEST_INVALID"]
    assert a.checks.files == a.checks.membership == "blocked"


def test_file_errors(p):
    root = folder(p)
    (root/files.IDS).unlink()
    (root/files.STATS).write_bytes(b"{}")
    (root/"extra").touch()
    for level in ("quick", "standard"):
        a = audit(p, level)
        assert sorted(codes(a)) == ["FILE_MISSING","FILE_SIZE_MISMATCH","UNEXPECTED_FILE"]
        assert a.counts.expected_samples == 3
        small = audit(p, level, 1)
        assert small.errors == a.errors[:1] and small.truncated and small.omitted_issues == 2
        assert small.counts == a.counts and not small.ok
        assert audit(p, level, 10**400).errors == a.errors


def test_quick_io(p, monkeypatch):
    root = folder(p)
    original = Path.open
    seen = []
    ends = {files.IDS: (root/files.IDS).stat().st_size - 24, files.HASHES: (root/files.HASHES).stat().st_size - 96}

    @contextmanager
    def bounded(path, *args, **kwargs):
        with original(path, *args, **kwargs) as stream:
            assert kwargs.get("buffering") == 0
            read = stream.read
            def tracked(n=-1):
                assert n >= 0 and stream.tell() + n <= ends[path.name]
                seen.append(path.name)
                return read(n)
            stream.read = tracked
            yield stream

    def guard(path, *args, **kwargs):
        if path.parent == root:
            if path.name in ends:
                return bounded(path, *args, **kwargs)
            assert path.name == NAME
        return original(path, *args, **kwargs)

    def fail(*a, **kw):
        pytest.fail("excess read")

    monkeypatch.setattr(Path, "open", guard)
    for owner, name in ((files, "read_npy"), (files,"file_sha256"), (sql,"member_numbers"),
                        (sql,"audit_stamp"), (sql,"audit_links")):
        monkeypatch.setattr(owner, name, fail)
    assert p.datasets.audit(DS, level="quick").ok and set(seen) == set(ends)


@pytest.mark.parametrize("kind", ["dtype","shape","endian","huge"])
def test_headers(p, kind, monkeypatch):
    path = folder(p)/files.IDS
    data = path.read_bytes()
    if kind == "huge":
        changed = data[:8]+b"\xff\xff"+data[10:]
    elif kind == "shape":
        changed = data.replace(b"(3,)", b"(4,)")
    else:
        changed = data.replace(b"<i8", b">i8" if kind == "endian" else b"<f8")
    assert data != changed and len(data) == len(changed)
    path.write_bytes(changed)
    monkeypatch.setattr(files, "read_npy", lambda *a, **kw: pytest.fail("allocated"))
    assert codes(audit(p,"quick")) == ["INDEX_INVALID"]


@pytest.mark.parametrize("name", [files.IDS, files.HASHES, files.STATS, files.SPEC])
def test_bytes(p, name):
    path = folder(p)/name
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1]^1]))
    assert audit(p, "quick").ok
    a = audit(p)
    assert codes(a) == ["FILE_HASH_MISMATCH"] and a.checks.dependencies == "blocked"
    assert a.checks.files == "blocked" and a.checks.hashes == "failed"
    assert a.counts.expected_samples == 3 and a.dataset_hash is None



@pytest.mark.parametrize("kind,code", [
    ("duplicate", "DUPLICATE_MEMBER"), ("order", "MEMBERSHIP_ORDER_MISMATCH"),
    ("hash", "DATASET_HASH_MISMATCH"), ("json", "DOCUMENT_INVALID"),
    ("report", "SELECTION_MISMATCH"),
])
def test_resealed(p, kind, code):
    from transport_equilibrium.core.hashing import canonical_bytes
    op = p.publications.status("one")
    if kind in ("duplicate", "order"):
        path = folder(p)/files.IDS
        np.save(path, np.array([1,3,3] if kind == "duplicate" else [1,4,3], dtype="<i8"))
    elif kind == "json":
        path = folder(p)/files.SPEC
        path.write_bytes(b'{"a":1,"a":2}')
    else:
        path = folder(p)/(files.SPEC if kind=="hash" else files.STATS)
        doc = json.loads(path.read_bytes())
        if kind == "hash":
            doc["membership_hash"] = "0"*64
        else:
            doc["report"]["selected_count"] = 0
        path.write_bytes(canonical_bytes(doc))
    reseal(p, op, path)
    a = audit(p)
    assert code in codes(a) and a.checks.dependencies == "blocked"
    assert a.counts.expected_samples == 3 and a.dataset_hash is None


def test_equal_size(p):
    change(p, "UPDATE dataset_members SET sample_number=2 WHERE sample_number=1")
    change(p, "UPDATE samples SET sample_hash=printf('%064d',0) WHERE sample_number=4")
    a = audit(p)
    assert codes(a) == ["MISSING_MEMBER", "UNEXPECTED_MEMBER", "SAMPLE_HASH_MISMATCH"]
    assert [i.object_id.number for i in a.errors] == [1, 2, 4]
    b = audit(p, limit=1)
    assert a.counts == b.counts and b.errors == a.errors[:1] and b.omitted_issues == 2
    assert b.checks.dependencies == b.checks.membership == "failed"
    assert b.checks.statistics == "blocked" and b.dataset_hash


@pytest.mark.parametrize("field", ["row_index","job_number","block_pk"])
def test_reference(p, field):
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(p.registry.path)) as db, db:
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute(f"UPDATE samples SET {field}=999 WHERE sample_number=4")
    a = audit(p)
    assert "ROW_REFERENCE_INVALID" in codes(a)
    assert a.errors[0].object_id.number == 4


def test_many(p):
    from test_dataset_batches import recipe
    api = p.generation
    rid = api.start(recipe(12,6), request_key="many").run_id
    ids = api.resume(rid).sample_ids
    preview = p.datasets.preview(DatasetSpec("many", sample_ids=ids, deduplication="sample_id"))
    oid = p.datasets.publish(preview, request_key="many-ds").dataset_id
    rows = sorted(api.iter_samples(run_ids=[rid]), key=lambda r:r.sample_id.number)
    graph, net = rows[0].graph_id, rows[-1].network_id
    for target in (graph, net):
        change(p, "UPDATE objects SET status='missing',status_reason='test' WHERE object_type=? AND object_number=?",
               target.object_type.prefix, target.number)
    a = audit(p, oid=oid)
    assert codes(a) == ["DEPENDENCY_UNAVAILABLE"]*2
    assert [i.affected_count for i in a.errors] == [24,12]
    assert a.errors[0].sample_examples == tuple(r.sample_id for r in rows if r.graph_id == graph)[:20]
    assert audit(p, oid=oid, limit=1).counts == a.counts


def test_wrong_stats(p, monkeypatch):
    from dataclasses import replace
    from transport_equilibrium.datasets import validation
    preview = p.datasets.preview(DatasetSpec("forged", sample_ids=["SMP-00000001","SMP-00000002"]))
    forged = replace(preview, statistics=replace(preview.statistics, q_range=(1.,400.)))
    original = validation.metadata
    with monkeypatch.context() as patch:
        patch.setattr(validation, "metadata", lambda db, _: original(db, preview))
        result = p.datasets.publish(forged, request_key="forged")
    assert codes(audit(p, oid=result.dataset_id)) == ["STATISTICS_MISMATCH"]


@pytest.mark.parametrize("foreign", [True,False])
def test_change(p, monkeypatch, foreign):
    original = engine._package

    def switch(*args):
        if foreign:
            generate(p, "more")
        else:
            change(p, "UPDATE samples SET sample_hash=printf('%064d',0) WHERE sample_number=4")
        return original(*args)

    monkeypatch.setattr(engine, "_package", switch)
    a = p.datasets.audit(DS)
    assert a.ok == foreign
    if not foreign:
        assert "SOURCE_CHANGED_DURING_AUDIT" in codes(a)


def test_no_archive(p, monkeypatch):
    ds = p.datasets.load(DS)
    path_for(p, next(ds.iter_metadata()).block_id).unlink()
    original = Storage.resolve
    def guard(self, root, address, *args, **kw):
        assert root=="data" and str(address).startswith("datasets/")
        return original(self,root,address,*args,**kw)

    with monkeypatch.context() as patch:
        patch.setattr(Storage,"resolve",guard)
        patch.setattr(h5py.h5f, "open", lambda *a, **k: pytest.fail("HDF5"))
        for level in ("quick","standard"):
            assert audit(p,level).ok
    with pytest.raises(CorruptPackage):
        p.datasets.load(DS, verify="full")


def test_readonly(p):
    paths = [p.registry.path,*folder(p).iterdir()]
    try:
        for path in paths:
            path.chmod(stat.S_IREAD)
        assert audit(p).ok
    finally:
        for path in paths:
            path.chmod(stat.S_IREAD|stat.S_IWRITE)


def test_sessions(p, monkeypatch):
    import sqlite3
    sessions = []
    original_package = engine._package
    original = sql.session

    @contextmanager
    def tracked(*args, **kw):
        with original(*args, **kw) as result:
            sessions.append(result[0])
            yield result

    def closed():
        for db in sessions:
            with pytest.raises(sqlite3.ProgrammingError):
                db.execute("SELECT 1")

    monkeypatch.setattr(sql, "session", tracked)
    for problem in (RuntimeError, KeyboardInterrupt):
        def stop(*args):
            closed()
            raise problem()
        def interrupt(*args):
            raise problem()

        with monkeypatch.context() as patch:
            patch.setattr(engine, "_package", stop)
            with pytest.raises(problem):
                p.datasets.audit(DS)
            patch.setattr(engine, "logical", interrupt)
            patch.setattr(engine, "_package", original_package)
            with pytest.raises(problem):
                p.datasets.audit(DS)
        closed()
        assert audit(p).ok
        closed()



@pytest.mark.parametrize("kind", ["filter", "deduplication", "quota"])
def test_selection(p, kind):
    from transport_equilibrium.core.hashing import canonical_bytes
    op = p.publications.status("one")
    path = folder(p)/(files.STATS if kind == "quota" else files.SPEC)
    doc = json.loads(path.read_bytes())
    if kind == "quota":
        doc["report"]["quotas"] = {"grid": dict(requested=1, selected=1, available=3, deficit=0)}
    elif kind == "filter":
        doc["selection_spec"]["filters"]["q_min"] = 211.0
    else:
        doc["selection_spec"]["deduplication"] = "sample_hash"
    path.write_bytes(canonical_bytes(doc))
    reseal(p, op, path)
    assert codes(audit(p)) == ["SELECTION_MISMATCH"]


def test_run_reservation(p):
    change(p, "UPDATE id_reservations SET request_key='wrong' WHERE object_type='RUN' AND first_number=2")
    a = audit(p)
    assert codes(a) == ["DEPENDENCY_MISMATCH"]
    assert a.errors[0].affected_count == 2


def test_two_documents(p):
    for name in (files.SPEC,files.STATS):
        op = p.publications.status("one")
        path = folder(p)/name
        path.write_bytes(b'{"a":1,"a":2}')
        reseal(p, op, path)
    assert codes(audit(p)) == ["DOCUMENT_INVALID"]*2
