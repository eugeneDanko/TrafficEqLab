"""Subject SCH v1, real migration and recoverable publication on disposable databases."""

from dataclasses import replace
from hashlib import sha256

import pytest

from test_artifact_reference_projects import snapshot, technical
from test_publications import make
from transport_equilibrium.artifacts import PublicationReferenceError, capture_reference, verify_reference
from transport_equilibrium.artifacts.schemes import describe_scheme
from transport_equilibrium.core.identifiers import ObjectType as T
from transport_equilibrium.models import EdgeArchitecture, HetGATArchitecture, MLPArchitecture, MPNNArchitecture
from transport_equilibrium.publication_service import _owner, PublicationBusy
from transport_equilibrium.registry import migrations
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.exceptions import MigrationError, RegistryCompatibilityError
from transport_equilibrium.registry.repositories import publications, schemes as sql
from transport_equilibrium.storage import CorruptPackage, PublicationConflict


@pytest.fixture
def project(tmp_path):
    p = make(tmp_path)
    p.registry.initialize(project_name="test")
    return p


def publish(p, cls=MLPArchitecture):
    return p.schemes.publish(cls(), cls.create_scheme())


@pytest.mark.parametrize("cls", [MLPArchitecture, EdgeArchitecture, MPNNArchitecture, HetGATArchitecture])
def test_repeat(project, cls):
    p = project
    saved = publish(p, cls)
    before = snapshot(p)
    again = publish(p, cls)
    assert again.reused and replace(again, reused=False) == saved
    for key in (saved.scheme_id, str(saved.scheme_id), saved.reference):
        loaded = p.schemes.load(key)
        assert type(loaded.architecture) is cls and loaded.scheme == cls.create_scheme()
        assert loaded.reference == saved.reference and loaded.scheme_hash == saved.scheme_hash
    with pytest.raises(PublicationReferenceError):
        p.schemes.load(replace(saved.reference, manifest_sha256="b"*64))
    assert snapshot(p) == before


def test_v8_real(tmp_path, monkeypatch):
    from test_flat_inspection import example
    from test_registry_read_compatibility import tables, conditions

    scripts = migrations.load_scripts()
    with monkeypatch.context() as local:
        local.setattr(migrations, "load_scripts", lambda: scripts[:8])
        p, split = example(tmp_path)
        obj = technical(p, T.SCHEME)
        ref = capture_reference(p, obj.object_id, expected_type=T.SCHEME)
        condition = conditions(p).require()[0].condition_hash
        uid = p.project_id
    before, state = snapshot(p), tables(p)
    with monkeypatch.context() as local:
        bad = scripts[8].sql+"INSERT INTO absent VALUES(1);\n"
        broken = migrations.Script(replace(scripts[8].step, checksum=sha256(bad.encode()).hexdigest()), bad)
        local.setattr(migrations, "load_scripts", lambda: (*scripts[:8], broken))
        with pytest.raises(MigrationError):
            p.registry.migrations.apply()
    assert tables(p) == state and snapshot(p) == before
    assert p.registry.status().state == "upgrade_required"
    assert verify_reference(p, ref, expected_type=T.SCHEME) == ref
    assert p.splits.load(split.split_id).registration == split.registration
    assert conditions(p).require()[0].condition_hash == condition
    with pytest.raises(RegistryCompatibilityError):
        publish(p)
    assert snapshot(p) == before
    p.registry.migrations.apply()
    assert p.project_id == uid
    now = tables(p)
    assert now.pop("schemes") == []
    assert now.pop("schema_migrations")[:8] == state.pop("schema_migrations")
    assert all(now[name] == rows for name, rows in state.items())
    assert verify_reference(p, ref, expected_type=T.SCHEME) == ref
    with pytest.raises(CorruptPackage):
        p.schemes.load(ref)
    assert str(publish(p).scheme_id) == "SCH-0002"
    assert conditions(p).require()[0].condition_hash == condition


@pytest.mark.parametrize("damage", ["sql", "file", "extra", "deleted", "status"])
def test_damage(project, damage):
    p = project
    saved = publish(p)
    op = p.publications.status("scheme-v1:" + saved.scheme_hash)
    path = p.storage.resolve("artifacts", op.prepared.address).with_name("scheme.json")
    if damage == "sql":
        with connection(p.registry.path, mode="rw") as db:
            db.execute("UPDATE schemes SET parameters_json=parameters_json||' '")
    elif damage == "deleted":
        with connection(p.registry.path, mode="rw") as db:
            db.execute("DELETE FROM schemes")
    elif damage == "file":
        old = path.read_bytes()
        path.write_bytes(old.replace(b"flat", b"flot"))
        assert old != path.read_bytes() and len(old) == path.stat().st_size
    elif damage == "extra":
        path.with_name("other").write_bytes(b"unexpected")
    else:
        p.registry.objects.set_status(saved.scheme_id, expected_status="available", status="invalid", reason="bad")
    before = snapshot(p)
    for check in (lambda: p.schemes.load(saved.reference), lambda: publish(p)):
        with pytest.raises((PublicationReferenceError, CorruptPackage, PublicationConflict)):
            check()
    assert snapshot(p) == before


@pytest.mark.parametrize("phase", ["Reserved", "Writing", "Prepared", "Published", "register", "Registered"])
def test_restart(project, phase, monkeypatch):
    p = project
    arch = MLPArchitecture()
    doc = describe_scheme(arch, arch.create_scheme())
    req = sql.request(p.project_id, doc)
    with _owner(p.registry.path, p.project_id, req.request_key), pytest.raises(PublicationBusy):
        publish(p)

    class Stop(BaseException):
        pass

    original_register = sql.register

    def stop_after(f):
        def wrapped(*args, **kwargs):
            result = f(*args, **kwargs)
            if f is original_register or result.phase == phase:
                raise Stop
            return result
        return wrapped

    with monkeypatch.context() as patch:
        for name in ("begin", "change"):
            patch.setattr(publications, name, stop_after(getattr(publications, name)))
        if phase == "register":
            patch.setattr(sql, "register", stop_after(sql.register))
        with pytest.raises(Stop):
            publish(p)
    op = p.publications.status(req.request_key)
    assert op.phase == ("Published" if phase == "register" else phase)
    if phase == "register":
        with connection(p.registry.path, mode="ro") as db:
            for table in ("objects", "files", "schemes"):
                assert not db.execute("SELECT * FROM " + table).fetchall()
    if phase in ("Reserved", "Writing"):
        with monkeypatch.context() as patch:
            patch.setattr(sql, "request", lambda *_: req)
            with pytest.raises((PublicationConflict, CorruptPackage)):
                publish(p, EdgeArchitecture)
    saved = publish(p)
    assert saved.scheme_id == op.object_id and saved.reused == (phase == "Registered")
