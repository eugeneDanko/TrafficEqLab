"""Dataset v1 reference vector, mutations and portable storage."""

import io
import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from uuid import UUID, uuid4

import pytest

from transport_equilibrium import Project
from transport_equilibrium.core.hashing import canonical_bytes
from transport_equilibrium.core.identifiers import ObjectId, ObjectType as T
from transport_equilibrium.datasets import DatasetPreview, DatasetSpec, DatasetStatistics, SampleFilter
from transport_equilibrium.datasets import files
from transport_equilibrium.datasets.hashes import plan_digest
from transport_equilibrium.datasets.plan import MAX_BYTES, check_size, decode_plan, encode_plan
from transport_equilibrium.datasets.snapshot import HANDLER, make_snapshot
from transport_equilibrium.registry.repositories.publications import Operation, PublicationRequest
from transport_equilibrium.storage.manifest import NAME, build_manifest, parse

UID = UUID("12345678-1234-4234-8234-123456789abc")
DS = ObjectId(T.DATASET, 1)
IDS = (ObjectId(T.SAMPLE, 2), ObjectId(T.SAMPLE, 10))
HASHES = ("ff"*32, "00"*32)
STAMP = "2026-12-22T00:00:00Z"


def preview(ids=IDS, **changes):
    s = DatasetSpec("demo", sample_ids=ids, selection="random", size=2, seed=2**64-1)
    st = DatasetStatistics(2, 1, 1, 1, 2, 2, 2, {"grid": 2}, {"constant": 2},
                           {"uniform": 2}, {"low": 2}, (4,4), (8,8), (1.,1.), (0.,0.), (.5,.5), 0,0,0,2)
    excluded = dict.fromkeys(("network", "bpr", "od", "pairing", "solution"), 0)
    return replace(DatasetPreview(s, UID, 1, s.sample_ids, HASHES, s.repeated_input_count, 2, 2,
                                  excluded, 2, 0, 2, 2, 0, {}, True, (), st), **changes)


def snapshot(p):
    return make_snapshot(p, project_id=p.project_id)


def operation(s):
    request = PublicationRequest(s.preview.project_id, "trial", T.DATASET, s.publication_hash)
    return Operation(request, DS, 99, "Writing", HANDLER, STAMP, None, None, None, None)


def test_reference():
    s = snapshot(preview())
    assert s.specification_hash == "e66f1ec316543841ac75a7c8b1675b55aa58d8605b3b781ac598a4100ad76633"
    assert s.membership_hash == "e6cecaf8d62e2b044452d121e1a0916f3ec26ec0aa4c09c84e35e0fd689d88b1"
    assert s.dataset_hash == "fc08b313d27a20885febb0562a98591ee8ab8f728b4021a482eb98785a5740e3"
    assert s.publication_hash == "2acd08bf82477c1411b68e18685a2186290195f3b37fbcd61bbc814c13a80c8a"
    assert s == snapshot(preview(IDS[::-1]))
    for other in (preview(IDS + IDS), preview(spec=replace(s.preview.spec, name="new")),
                  preview(sample_hashes=HASHES[::-1])):
        x = snapshot(other)
        assert x.publication_hash != s.publication_hash
        assert (x.membership_hash, x.specification_hash, x.dataset_hash) == (
            s.membership_hash, s.specification_hash, s.dataset_hash)
    x = snapshot(preview(project_id=uuid4()))
    assert x.membership_hash != s.membership_hash and x.dataset_hash == s.dataset_hash
    x = snapshot(preview((IDS[0], ObjectId(T.SAMPLE, 11))))
    assert x.dataset_hash == s.dataset_hash and x.membership_hash != s.membership_hash


@pytest.mark.parametrize("seed", [None, 0, 2**63, 2**64-1])
def test_normalization(seed):
    def make(q):
        spec = DatasetSpec("demo", sample_ids=IDS + IDS, seed=seed, filters=SampleFilter(q_min=q),
                           **({} if seed is None else dict(selection="random", size=2)))
        return snapshot(preview(IDS + IDS, spec=spec))
    assert make(1) == make(1.0) and make(-0.) == make(0)
    s = make(1)
    op = operation(s)
    plan = encode_plan(s, op, publication_id=7)
    assert json.loads(plan.specification_json)["selection_spec"]["seed"] == (None if seed is None else str(seed))
    restored = decode_plan(plan, op, publication_id=7)
    assert restored == s and restored.preview.spec.repeated_input_count == 2
    with pytest.raises(ValueError, match="exact real"):
        make(2**53+1)


@pytest.mark.parametrize("changes", [
    dict(selected_count=True), dict(selection_version=True), dict(selection_version=2),
    dict(can_publish=1), dict(can_publish=False), dict(source_count=1), dict(duplicate_count=1),
    dict(sample_ids=()), dict(sample_ids=IDS[::-1]), dict(sample_ids=IDS[:1]*2),
    dict(sample_ids=(DS, IDS[1])), dict(deficit=1), dict(sample_hashes=HASHES[:1]*2),
    dict(excluded={"network": True}), dict(repeated_input_count=2),
])
def test_invalid_preview(changes):
    with pytest.raises(ValueError):
        snapshot(preview(**changes))


@pytest.mark.parametrize("changes", [
    dict(unique_graphs=True), dict(singletons=1), dict(complete_pairs=True),
    dict(overloaded_count=1), dict(nodes_range=(True,4)), dict(max_load_range=(.5, float("inf"))),
    dict(regimes={"other":2}), dict(patterns={"uniform":1}), dict(unique_samples=1),
])
def test_statistics(changes):
    with pytest.raises(ValueError):
        snapshot(preview(statistics=replace(preview().statistics, **changes)))


def test_binding_and_fields():
    s = snapshot(preview())
    op = operation(s)
    p = encode_plan(s, op, publication_id=7)
    assert p.sample_ids == bytes.fromhex("02000000000000000a00000000000000")
    assert p.sample_hashes == bytes.fromhex("".join(HASHES))
    for k, v in dict(publication_id=8, plan_version=True, sample_count=True, specification_json="{}",
                     statistics_json="{}", sample_ids=p.sample_ids[:-1], sample_hashes=p.sample_hashes+b"x",
                     plan_hash="c"*64).items():
        with pytest.raises(ValueError):
            decode_plan(replace(p, **{k:v}), op, publication_id=7)
    for wrong in (replace(op, handler="other"), replace(op, object_id=ObjectId(T.DATASET, 2)),
                  replace(op, created_at="2026-12-23T00:00:00Z"),
                  *(replace(op, request=replace(op.request, **{k:v})) for k,v in dict(
                      request_key="wrong", project_id=uuid4(), schema_version=2, object_type=T.GRAPH,
                      content_hash="c"*64).items())):
        with pytest.raises(ValueError):
            decode_plan(p, wrong, publication_id=7)
    with pytest.raises(ValueError):
        decode_plan(p, op, publication_id=True)


@pytest.mark.parametrize("seed", ["00", "01", "-1", "+1", " 1", "18446744073709551616", 1, True])
def test_invalid_seed(seed):
    s = snapshot(preview())
    op = operation(s)
    plan = encode_plan(s, op, publication_id=7)
    data = json.loads(plan.specification_json)
    data["selection_spec"]["seed"] = seed
    with pytest.raises(ValueError, match="seed"):
        altered(plan, op, canonical_bytes(data))


def altered(p, op, spec):
    h = plan_digest(op, 7, 2, spec, p.statistics_json.encode(), p.sample_ids, p.sample_hashes)
    return decode_plan(replace(p, specification_json=spec.decode(), plan_hash=h), op, publication_id=7)


def test_noncanonical():
    s = snapshot(preview())
    op = operation(s)
    p = encode_plan(s, op, publication_id=7)
    raw = p.specification_json.encode()
    for data in (raw + b"\n", b'{"name":"demo",' + raw[1:], b'{"extra":1,' + raw[1:],
                 raw.replace(b'"name":"demo",', b''), raw.replace(b'"schema_version":1', b'"schema_version":true'),
                 raw.replace(b'"schema_version":1', b'"schema_version":NaN')):
        with pytest.raises(ValueError):
            altered(p, op, data)
    for ids in (IDS[::-1], IDS + IDS):
        d = json.loads(raw)
        d["selection_spec"]["sample_ids"] = list(map(str, ids))
        with pytest.raises(ValueError, match="noncanonical"):
            altered(p, op, canonical_bytes(d))


def test_size():
    count = (MAX_BYTES-4)//40
    spec = "щ".encode()
    stats = b"x"*(MAX_BYTES-40*count-2)
    assert check_size(spec, stats, count) == MAX_BYTES
    with pytest.raises(ValueError, match=f"{MAX_BYTES+1} bytes, limit {MAX_BYTES}"):
        check_size(spec, stats+b"x", count)
    with closing(sqlite3.connect(":memory:")) as db:
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1000)
        s = snapshot(preview())
        with pytest.raises(ValueError, match="limit 872"):
            encode_plan(s, operation(s), publication_id=7, db=db)


@pytest.fixture
def project(tmp_path):
    cfg = tmp_path / "configs/project/default.json"
    cfg.parent.mkdir(parents=True)
    names = ("data", "artifacts", "registry", "logs", "cache")
    cfg.write_bytes(canonical_bytes(dict(schema_version=1, paths={k:k for k in names})))
    return Project.open(tmp_path)


def package(project, s):
    op = operation(s)
    stage = replace(project.storage.prepare("data", "datasets/DS-0001", DS), project_id=str(UID))
    specs = files.write_package(stage, s, op)
    prepared = stage.build_manifest(specs)
    manifest = parse(stage.file(NAME).read_bytes(), prepared.sha256)
    return stage, manifest


def test_files(project):
    pytest.importorskip("numpy")
    s = snapshot(preview(IDS + IDS))
    op = operation(s)
    stage, manifest = package(project, s)
    assert files.read_package(stage, manifest, op) == s
    p = encode_plan(s, op, publication_id=7)
    other, m = package(project, decode_plan(p, op, publication_id=7))
    assert manifest == m
    for name in (NAME, files.SPEC, files.STATS, files.IDS, files.HASHES):
        assert stage.file(name).read_bytes() == other.file(name).read_bytes()
    assert stage.file(files.IDS).read_bytes().endswith(p.sample_ids)
    assert stage.file(files.HASHES).read_bytes().endswith(p.sample_hashes)
    assert stage.file(files.SPEC).read_bytes() == p.specification_json.encode()
    assert stage.file(files.STATS).read_bytes() == p.statistics_json.encode()
    stage.file(NAME).write_bytes(b"{}")
    with pytest.raises(ValueError, match="manifest"):
        files.read_package(stage, manifest, op)


def test_bad_files(project, monkeypatch):
    np = pytest.importorskip("numpy")
    s = snapshot(preview())
    op = operation(s)
    stage, manifest = package(project, s)
    specs = {e.path:e.spec for e in manifest.files}

    def inject(name, data):
        stage.file(name).write_bytes(data)
        m = build_manifest(stage, specs)
        stage.file(NAME).write_bytes(m.bytes())
        return m

    def npy(array):
        stream = io.BytesIO()
        np.save(stream, array)
        return stream.getvalue()

    for name in (files.IDS, files.HASHES):
        raw = stage.file(name).read_bytes()
        original = np.load(stage.file(name), allow_pickle=False)
        with pytest.raises(ValueError):
            files.read_package(stage, inject(name, npy(original[::-1])), op)
        with monkeypatch.context() as patch:
            patch.setattr(files, "read_npy", lambda *a, **k: pytest.fail("premature allocation"))
            huge = b"\x93NUMPY\x02\x00" + b"\xff"*4
            for data in (raw[:-1], raw+b"x", huge, npy(np.zeros((1,), dtype=object)),
                         npy(np.asarray([2,10], dtype=">i8")), npy(np.zeros((2,31), dtype="u1")),
                         npy(np.asfortranarray(np.zeros((2,32), dtype="u1")))):
                with pytest.raises(ValueError):
                    files.read_package(stage, inject(name, data), op)
        inject(name, raw)
