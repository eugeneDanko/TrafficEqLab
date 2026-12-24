"""Read-only public access. Every project is disposable."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import fields, replace
from hashlib import sha256
import json
from pathlib import PurePosixPath
import shutil
import sqlite3
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("networkx")

from test_dataset_publication import change, create, generate
from transport_equilibrium import Project
from transport_equilibrium.core.exceptions import IdentifierError
from transport_equilibrium.core.hashing import file_sha256
from transport_equilibrium.datasets import Dataset, DatasetMetadata, DatasetSpec, SampleFilter
from transport_equilibrium.datasets import access, files, publication
from transport_equilibrium.generation.notebook import build_recipe
from transport_equilibrium.generation.series import blocks, verification
from transport_equilibrium.publication_service import PublicationService
from transport_equilibrium.registry import migrations
from transport_equilibrium.registry.exceptions import (
    RegistryCompatibilityError, RegistryError, ObjectNotFoundError, ObjectUnavailableError,
)
from transport_equilibrium.registry.repositories import datasets as sql
from transport_equilibrium.storage import CorruptPackage, PublicationConflict, Storage
from transport_equilibrium.storage.manifest import NAME

DS = "DS-0001"
RUNS = ["RUN-000001", "RUN-000002"]


def tree(p):
    root = p.context.paths.project_root
    return {f.relative_to(root): file_sha256(f) if f.is_file() else None for f in root.rglob("*")}


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    root = tmp_path_factory.mktemp("opened")
    p = create(root)
    for key in ("first", "second"):
        generate(p, key)
    preview = p.datasets.preview(DatasetSpec("both", run_ids=RUNS, deduplication="sample_id"))
    p.datasets.publish(preview, request_key="both")
    return root


@pytest.fixture
def p(published, tmp_path):
    return Project.open(shutil.copytree(published, tmp_path / "copy"))


def compare(ds, preview, result):
    assert isinstance(ds, Dataset)
    assert ds.spec == preview.spec and ds.selection_version == preview.selection_version
    assert ds.sample_ids[:] == preview.sample_ids and ds.sample_hashes[:] == preview.sample_hashes
    assert ds.statistics == preview.statistics and len(ds) == preview.selected_count
    for f in fields(ds.report):
        assert getattr(ds.report, f.name) == getattr(preview, f.name)
    for f in fields(result):
        if f.name not in ("manifest_sha256", "reused"):
            assert getattr(ds, f.name) == getattr(result, f.name)


def test_control(tmp_path, monkeypatch):
    p = create(tmp_path)
    api = p.generation
    rid = api.start(build_recipe("control24", seed=42, block_size=3), request_key="ref").run_id
    assert api.resume(rid).published == 23
    spec = DatasetSpec("all", run_ids=[rid])
    old = p.datasets.preview(spec)
    result = p.datasets.publish(old, request_key="before")
    api.retry_failed(rid, max_iterations=3000)
    assert api.resume(rid).published == 24
    compare(p.datasets.load(DS), old, result)
    preview = p.datasets.preview(spec)
    result = p.datasets.publish(preview, request_key="after")
    oid = result.dataset_id
    code = """
import json, sys
from transport_equilibrium import Project
ds = Project.open(sys.argv[1]).datasets.load(sys.argv[2])
print(json.dumps([str(ds.dataset_id), str(ds.project_id), ds.created_at, ds.name, ds.description,
                  ds.selection_version, list(map(str, ds.sample_ids)), ds.sample_hashes[:], ds.report.to_dict(),
                  ds.statistics.to_dict(), ds.specification_hash, ds.membership_hash, ds.dataset_hash,
                  ds.publication_hash]))
"""
    actual = subprocess.check_output([sys.executable, "-I", "-B", "-c", code, str(tmp_path), str(oid)])
    ref = preview.to_dict()
    assert json.loads(actual) == [str(oid), str(result.project_id), result.created_at, spec.name, spec.description,
                                  preview.selection_version, ref["sample_ids"], ref["sample_hashes"],
                                  {k:ref[k] for k in access.REPORT}, ref["statistics"], result.specification_hash,
                                  result.membership_hash, result.dataset_hash, result.publication_hash]
    catalog = list(api.iter_samples(run_ids=[rid]))
    seen = Counter()
    verify, check, resolve = PublicationService._verify, blocks.checked_sample, Storage.resolve

    def counted(self, op, mode):
        seen[op.object_id] += 1
        return verify(self, op, mode)

    def checked(*args):
        seen["rows"] += 1
        return check(*args)

    def only_ds(self, root, path, *args, **kwargs):
        assert str(path).startswith("datasets/")
        return resolve(self, root, path, *args, **kwargs)

    monkeypatch.setattr(PublicationService, "_verify", counted)
    monkeypatch.setattr(blocks, "checked_sample", checked)
    before = tree(p)
    with monkeypatch.context() as patch:
        patch.setattr(Storage, "resolve", only_ds)
        ds = p.datasets.load(oid)
        compare(ds, preview, result)
        assert sum(1 for _ in ds.iter_metadata(batch_size=7)) == 24
        assert not seen
        session = sql.session

        @contextmanager
        def reduced(project):
            with session(project) as state:
                state[0].setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 3)
                yield state

        patch.setattr(sql, "session", reduced)
        assert tuple(r.sample_id for r in ds.iter_metadata(batch_size=2**31-1)) == preview.sample_ids
    compare(p.datasets.load(oid, verify="full"), preview, result)
    assert seen.pop("rows") == 24
    assert seen == Counter({i:1 for r in catalog for i in (r.graph_id, r.network_id, r.block_id)})
    print("control24", Counter(i.object_type.prefix for i in seen), ds)
    assert tree(p) == before


def test_selection(p, monkeypatch):
    ids = p.datasets.load(DS).sample_ids[:]
    for key, spec in enumerate((
        DatasetSpec("explicit", sample_ids=ids*2, seed=2**64-1, selection="random",
                    size=3, deduplication="sample_id"),
        DatasetSpec("q"*500, run_ids=RUNS, selection="stratified", seed=0, stratify_by="family",
                    quotas={"grid":2}, deduplication="sample_id"),
    )):
        preview = p.datasets.preview(spec)
        result = p.datasets.publish(preview, request_key=f"extra{key}")
        ds = p.datasets.load(result.dataset_id, verify="full")
        compare(ds, preview, result)
    monkeypatch.setattr(sql, "session", lambda *_: pytest.fail("unexpected IO"))
    assert len(repr(ds)) < 200 and len(ds) == 2
    for obj in (ds.report.quotas, ds.statistics.families, ds.spec.quotas, ds.report.excluded):
        with pytest.raises(TypeError):
            obj["grid"] = 0
    with pytest.raises(AttributeError):
        ds.report.quotas["grid"].selected = 0
    ds.report.to_dict()["quotas"].clear()
    assert ds.report.quotas["grid"].selected == 2


def test_arguments(p):
    ds = p.datasets.load(DS)
    assert ds.sample_ids[:] == p.datasets.load(ds.dataset_id).sample_ids[:]
    for v in ("quick", 1, None, True, "FULL"):
        with pytest.raises(ValueError):
            p.datasets.load(DS, verify=v)
    for oid in ("DS-1", "SMP-00000001", ds.sample_ids[0], None):
        with pytest.raises((IdentifierError, TypeError)):
            p.datasets.load(oid)
    with pytest.raises(ObjectNotFoundError):
        p.datasets.load("DS-0099")
    for size in (True, False, 1.5, None, -1, 0, 2**31):
        with pytest.raises((TypeError, ValueError)):
            ds.iter_metadata(batch_size=size)


@pytest.mark.parametrize("size", [1, 3, 4, 9, 2**31-1])
def test_batches(p, size, monkeypatch):
    ds = p.datasets.load(DS)
    catalog = {r.sample_id:r for r in p.generation.iter_samples(run_ids=RUNS)}
    session = sql.session
    queries = []
    active = []

    @contextmanager
    def bounded(project):
        with session(project) as state:
            state[0].setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 3)
            state[0].set_trace_callback(queries.append)
            active.append(1)
            try:
                yield state
            finally:
                active.pop()

    monkeypatch.setattr(sql, "session", bounded)
    monkeypatch.setattr(sql, "verify_index", lambda *_: pytest.fail("full scan"))
    monkeypatch.setattr(sql, "block_members", lambda *_: pytest.fail("siblings"))
    original = access.candidates
    sizes = []

    def reverse(*args):
        sizes.append(len(args[3]))
        yield from reversed(list(original(*args)))

    monkeypatch.setattr(access, "candidates", reverse)
    for i, row in enumerate(ds.iter_metadata(batch_size=size)):
        assert not active and isinstance(row, DatasetMetadata)
        assert row.sample_id == ds.sample_ids[i] and row.record == catalog[row.sample_id]
        assert (row.nodes, row.edges) == (6, 14)
        assert all(getattr(row, f.name) == getattr(row.record, f.name) for f in fields(row.record))
    assert i == 3 and sum(sizes) == 4 and max(sizes) == min(4, size)
    membership = [q for q in queries if "FROM dataset_members" in q]
    assert membership and all("sample_number IN" in q for q in membership)
    assert sum(1 for _ in ds.iter_metadata(batch_size=size)) == len(ds)


def test_loss(p):
    ds = p.datasets.load(DS)
    rows = ds.iter_metadata(batch_size=1)
    assert next(rows).sample_id == ds.sample_ids[0]
    change(p, "DELETE FROM dataset_members WHERE sample_number=2")
    with pytest.raises(CorruptPackage, match="member"):
        next(rows)
    change(p, "INSERT INTO dataset_members SELECT object_pk,2 FROM datasets")
    assert len(tuple(ds.iter_metadata())) == 4


def test_final_change(p, monkeypatch):
    verify = verification.verify

    def race(project, evidence):
        verify(project, evidence)
        change(p, "DELETE FROM dataset_members WHERE sample_number=4")

    monkeypatch.setattr(verification, "verify", race)
    with pytest.raises(CorruptPackage, match="membership"):
        p.datasets.load(DS, verify="full")


def rejected(p, errors=(RegistryError, CorruptPackage, PublicationConflict, ValueError, OSError)):
    before = tree(p)
    for mode in ("standard", "full"):
        with pytest.raises(errors) as exc:
            p.datasets.load(DS, verify=mode)
        assert any(DS in note for note in exc.value.__notes__)
        assert tree(p) == before


def test_v6(tmp_path, monkeypatch):
    scripts = migrations.load_scripts()
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "load_scripts", lambda: scripts[:6])
        project = create(tmp_path)
        generate(project, "a")
    assert project.datasets.preview(DatasetSpec("ok", run_ids=RUNS[:1])).can_publish
    rejected(project, RegistryCompatibilityError)


def test_partial(tmp_path, monkeypatch):
    project = create(tmp_path)
    generate(project, "a")
    preview = project.datasets.preview(DatasetSpec("ok", run_ids=RUNS[:1]))

    def stop(*args):
        raise RuntimeError("stop")

    monkeypatch.setattr(publication._Publisher, "before_register", stop)
    with pytest.raises(RuntimeError, match="stop"):
        project.datasets.publish(preview, request_key="partial")
    rejected(project, ObjectUnavailableError)


def test_unregistered(tmp_path, published):
    project = create(tmp_path)
    shutil.copytree(published / "data" / "datasets", tmp_path / "data" / "datasets")
    rejected(project, ObjectNotFoundError)


@pytest.mark.parametrize("query", [
    "UPDATE objects SET status='missing',status_reason='test' WHERE object_type='DS'",
    "UPDATE objects SET status='invalid',status_reason='test' WHERE object_type='NET'",
    "UPDATE publications SET handler='changed' WHERE object_type='DS'",
    "UPDATE datasets SET name='other'",
    "DELETE FROM dataset_members WHERE sample_number=2",
    "UPDATE samples SET sample_hash=printf('%064d',0) WHERE sample_number=1",
    "UPDATE graphs SET num_nodes=7",
    "UPDATE solver_jobs SET reservation_id=(SELECT reservation_id FROM solver_jobs WHERE job_number=3) WHERE job_number=1",
    "INSERT INTO dataset_publication_plans SELECT publication_id,1,1,'{}','{}',zeroblob(8),"
    "zeroblob(32),printf('%064d',0) FROM publications WHERE object_type='DS'",
])
def test_sql(p, query):
    change(p, query)
    rejected(p)


@pytest.mark.parametrize("kind", ["add", "replace", "drop"])
def test_membership(p, kind):
    generate(p, "more")
    if kind == "add":
        change(p, "INSERT INTO dataset_members SELECT object_pk,5 FROM datasets")
    elif kind == "replace":
        change(p, "UPDATE dataset_members SET sample_number=5 WHERE sample_number=2")
    else:
        change(p, "DELETE FROM dataset_members")
        change(p, "DELETE FROM datasets")
    rejected(p, CorruptPackage)


def reseal(p, op, path):
    entries = tuple(replace(e, size=path.stat().st_size, sha256=file_sha256(path))
                    if e.path == path.name else e for e in op.manifest.files)
    raw = replace(op.manifest, files=entries).bytes()
    path.with_name(PurePosixPath(op.manifest.address).name).write_bytes(raw)
    change(p, "UPDATE publications SET manifest_sha256=?,manifest_json=? WHERE request_key=?",
           sha256(raw).hexdigest(), raw.decode(), op.request.request_key)
    change(p, "UPDATE files SET sha256=?,size=? WHERE path=? AND publication_id="
           "(SELECT publication_id FROM publications WHERE request_key=?)",
           file_sha256(path), path.stat().st_size, path.name, op.request.request_key)


@pytest.mark.parametrize("name", [files.IDS, files.HASHES])
@pytest.mark.parametrize("kind", ["missing", "size", "header", "shape", "dtype", "data"])
def test_arrays(p, name, kind, monkeypatch):
    op = p.publications.status("both")
    path = p.storage.resolve("data", f"datasets/{DS}/{name}")
    if kind == "missing":
        path.unlink()
    elif kind == "size":
        path.write_bytes(b"bad")
    else:
        array = np.load(path, allow_pickle=False)
        if kind == "header":
            path.write_bytes(path.read_bytes()[:8] + b"\xff\xff")
        elif kind == "shape":
            np.save(path, array.reshape((2, -1)))
        elif kind == "dtype":
            np.save(path, array.view("i1" if name == files.HASHES else "<f8"))
        else:
            assert not np.array_equal(array[0], array[1])
            array[[0, 1]] = array[[1, 0]]
            np.save(path, array)
        reseal(p, op, path)
        if kind != "data":
            monkeypatch.setattr(files, "read_npy", lambda *_a, **_kw: pytest.fail("early allocation"))
    rejected(p)


@pytest.mark.parametrize("kind", ["extra", "manifest", "json", "hash", "statistics"])
def test_documents(p, kind):
    op = p.publications.status("both")
    folder = p.storage.resolve("data", f"datasets/{DS}")
    if kind == "extra":
        (folder / "extra").touch()
    elif kind == "manifest":
        (folder / NAME).write_bytes(b"{}")
    else:
        path = folder / (files.SPEC if kind == "hash" else files.STATS)
        data = json.loads(path.read_bytes())
        if kind == "hash":
            data["dataset_hash"] = "0"*64
        elif kind == "statistics":
            data["statistics"]["unique_graphs"] = 4
        path.write_bytes(b"{" if kind == "json" else json.dumps(
            data, sort_keys=True, separators=(",", ":")).encode())
        reseal(p, op, path)
    rejected(p)


@pytest.mark.parametrize("kind", ["G", "NET", "BLK", "row"])
def test_physical(p, kind):
    row = next(p.datasets.load(DS).iter_metadata())
    oid = {"G":row.graph_id, "NET":row.network_id}.get(kind, row.block_id)
    op = p.publications._lookup(oid=oid)
    path = p.storage.resolve("data", str(PurePosixPath(op.manifest.address).parent / op.manifest.files[0].path))
    if kind == "row":
        with h5py.File(path, "r+") as block:
            block["equilibrium_flow"][0,0] += 0.125
        reseal(p, op, path)
    else:
        path.unlink()
    before = tree(p)
    assert sum(1 for _ in p.datasets.load(DS).iter_metadata()) == 4
    with pytest.raises(CorruptPackage, match=str(oid)) as exc:
        p.datasets.load(DS, verify="full")
    if kind == "row":
        assert str(row.sample_id) in str(exc.value) and "row hash" in str(exc.value)
    assert tree(p) == before


def test_read_only(p):
    import stat

    paths = [f for f in p.context.paths.project_root.rglob("*") if f.is_file()]
    before = tree(p)
    try:
        for path in paths:
            path.chmod(stat.S_IREAD)
        for mode in ("standard", "full"):
            ds = p.datasets.load(DS, verify=mode)
            assert next(ds.iter_metadata()).sample_id == ds.sample_ids[0]
        with pytest.raises(ObjectNotFoundError):
            p.datasets.load("DS-0099")
        assert tree(p) == before
    finally:
        for path in paths:
            path.chmod(stat.S_IREAD | stat.S_IWRITE)


def test_foreign(p):
    from contextlib import closing

    # Simulate externally damaged foreign keys on the test copy only.
    with closing(sqlite3.connect(p.registry.path)) as db:
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute("UPDATE publications SET project_id='12345678-1111-4444-8111-000000000000' "
                   "WHERE object_type='DS'")
        db.commit()
    rejected(p, RegistryError)


def test_revalidated_statistics(p, monkeypatch):
    # Construct an internally consistent package with plausible but false q_range.
    preview = p.datasets.preview(DatasetSpec("forged", run_ids=RUNS[:1]))
    forged = replace(preview, statistics=replace(preview.statistics, q_range=(1., 400.)))
    original = access.validation.metadata
    with monkeypatch.context() as patch:
        patch.setattr(access.validation, "metadata", lambda db, _: original(db, preview))
        result = p.datasets.publish(forged, request_key="forged")
    for mode in ("standard", "full"):
        with pytest.raises(CorruptPackage, match="statistics"):
            p.datasets.load(result.dataset_id, verify=mode)


def test_filter(p):
    ds = p.datasets.load(DS)
    spec = DatasetSpec("filtered", run_ids=RUNS[:1], filters=SampleFilter(q_min=200))
    result = p.datasets.publish(p.datasets.preview(spec), request_key="filter")
    op = p.publications.status("filter")
    path = p.storage.resolve("data", f"datasets/{result.dataset_id}/{files.SPEC}")
    doc = json.loads(path.read_bytes())
    doc["selection_spec"]["filters"]["q_min"] = 201.0
    path.write_bytes(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode())
    reseal(p, op, path)
    for mode in ("standard", "full"):
        with pytest.raises(ValueError, match="Invalid dataset q"):
            p.datasets.load(result.dataset_id, verify=mode)
    assert ds.sample_count == 4


