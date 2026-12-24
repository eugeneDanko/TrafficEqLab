"""Cross-decision protections and one-way test report recovery on throwaway SPLs."""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as Record

import pytest

from test_test_decisions import case, decided, published
from transport_equilibrium.artifacts.experiments import reports
from transport_equilibrium.artifacts.experiments.choice import guard
from transport_equilibrium.artifacts.evaluations import service as evl
from transport_equilibrium.registry.database import connection
from transport_equilibrium.registry.repositories import decisions as sql, publications
from transport_equilibrium.splitting import DatasetView
from transport_equilibrium.storage import CorruptPackage


def group(i, strict):
    class View(list):
        @property
        def sample_ids(self):
            return [r.sample_id for r in self]

        def iter_metadata(self):
            return iter(self)

    class Split(Record):
        def __len__(self):
            return sum(map(len, (self.train, self.val, self.test)))

    def row(j):
        return Record(sample_id=j, problem_hash=str(j), sample_hash=str(j), pair_id=None,
                      network_hash=str(j), network_id=j, graph_id=j, bpr_id=j)
    keys = ("network_hash", "network_id", "graph_id+bpr_id") if strict else ()
    return Split(train=View([row(i)]), val=View([row(i+1)]), test=View([row(i+2)]),
                 spec=Record(effective_keys=keys))


@pytest.mark.parametrize("a,b", [(True, False), (False, True), (True, True), (False, False)])
def test_policy_union(a, b):
    left, right = group(0, a), group(3, b)
    left.test[0].network_hash = right.test[0].network_hash
    for this, other in ((left, right), (right, left)):
        guard({"x": this}, "x")
        if a or b:
            with pytest.raises(PermissionError):
                guard({"x": this}, "x", previous=({"x": other}, "x"))
        else:
            guard({"x": this}, "x", previous=({"x": other}, "x"))


def test_transitive_history():
    a, via, b = group(1, False), group(5, False), group(9, True)
    a.test[0].network_id = via.test[0].network_id
    via.test[0].pair_id = b.test[0].pair_id = "P"
    guard({"a": a, "via": via}, "a")
    guard({"b": b}, "b")
    with pytest.raises(PermissionError):
        guard({"a": a, "via": via}, "a", previous=({"b": b}, "b"))


class Stop(BaseException):
    pass


def after(monkeypatch, api, did, phase):
    old_begin = publications.begin
    def wrap(fn):
        def stop(*args, **kwargs):
            if phase == "work" and fn is old_begin:
                raise Stop
            result = fn(*args, **kwargs)
            if result.phase == phase:
                raise Stop
            return result
        return stop

    with monkeypatch.context() as local:
        for name in ("begin", "change"):
            local.setattr(publications, name, wrap(getattr(publications, name)))
        with pytest.raises(Stop):
            api.evaluate_test(did)


def access(p):
    with connection(p.registry.path, mode="ro") as db:
        item, = db.execute("SELECT * FROM test_accesses")
        return item


def worker(p, did, mode):
    program = """
import sys, os, sqlite3
sys.path.insert(0,sys.argv[1])
from transport_equilibrium import Project
from transport_equilibrium.registry.repositories import decisions as sql
from transport_equilibrium.artifacts.evaluations import service as evl
from transport_equilibrium.splitting import DatasetView
def forbid(*args, **kwargs):
    raise AssertionError('physical access')
evl.evaluate = DatasetView.iter_batches = forbid
p = Project.open(sys.argv[2])
if sys.argv[4] == 'kill':
    original = sql.attach
    def stop(db, *args):
        original(db, *args)
        assert db.in_transaction
        assert db.execute('SELECT count(*) FROM test_results').fetchone() == (1,)
        # Force journal and dirty pages to disk inside this disposable transaction.
        db.execute('PRAGMA cache_size=3')
        db.execute("UPDATE selection_decisions SET specification=json_object('spill',hex(zeroblob(524288)))")
        os._exit(25)
    sql.attach = stop
else:
    try:
        with sqlite3.connect(p.registry.path.as_uri()+'?mode=ro', uri=True) as db:
            db.execute('SELECT count(*) FROM sqlite_schema').fetchone()
    except sqlite3.OperationalError as exc:
        assert exc.sqlite_errorcode == sqlite3.SQLITE_READONLY_ROLLBACK
    else:
        raise AssertionError('Expected real rollback journal')
    finally:
        db.close()
result, = p.experiments.evaluate_test(sys.argv[3])
assert result.report.to_dict()['partition'] == 'test'
"""
    result = subprocess.run([sys.executable, "-I", "-B", "-c", program,
                             str(Path(__file__).resolve().parents[2]/"src"),
                             str(p.context.paths.project_root), did, mode])
    assert result.returncode == (25 if mode == "kill" else 0)


def test_durable_test(case, monkeypatch):
    p, decision = case
    api, did = p.experiments, decision.decision_id
    api.approve_test(did)
    after(monkeypatch, api, did, "work")
    def forbid(*args, **kwargs):
        pytest.fail("another physical read or prediction")
    monkeypatch.setattr(evl, "evaluate", forbid)
    monkeypatch.setattr(DatasetView, "iter_batches", forbid)
    row = access(p)
    ref = decision.specification["candidates"][0]["repeats"][0]["model"]
    base = sql.prefix(did, ref["object_id"])
    sql.check_key(row[2], base, row[2].rsplit(":", 1)[1])
    path = reports.path(p, dict(decision_id=did, model=ref))
    data = path.read_bytes()
    path.write_bytes(data.replace(b'"partition":"test"', b'"partition":"fake"'))
    with pytest.raises(CorruptPackage):
        api.evaluate_test(did)
    path.write_bytes(data)
    for phase in ("Reserved", "Writing", "Prepared", "Published"):
        after(monkeypatch, api, did, phase)
        assert access(p) == row
        if phase == "Prepared":
            path.unlink()  # package alone is sufficient from this point on
    worker(p, did, "kill")
    assert Path(str(p.registry.path)+"-journal").stat().st_size > 512
    worker(p, did, "resume")
    assert access(p) == row
    saved, = api.evaluate_test(did)
    assert saved.reference.content_hash == row[2].rsplit(":", 1)[1]
    with connection(p.registry.path, mode="ro") as db:
        assert db.execute("SELECT count(*) FROM test_results").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM evaluations WHERE partition='test'").fetchone() == (1,)


def test_seal_once_and_stale_history(case, monkeypatch):
    from transport_equilibrium.artifacts.experiments import decisions
    from transport_equilibrium.artifacts.references import PublicationRef
    from transport_equilibrium.registry.repositories import executions

    p, item = case
    did = item.decision_id
    approved = p.experiments.approve_test(did)
    state = executions.read(p, item.execution_id, current=True)
    spec = approved.specification
    _, tokens = decisions.comparison(p, state, spec["split"]["object_id"], spec["test"])
    original = decisions.check_history(p, approved)
    changed = ((), {})
    assert sql.commit(p, approved, state, tokens, disclose=True, snapshot=changed) is None
    assert p.experiments.decision(did).status == "APPROVED"
    current = sql.commit(p, approved, state, tokens, disclose=True, snapshot=original)
    ref = PublicationRef.from_dict(spec["candidates"][0]["repeats"][0]["model"])
    base, _, at, fresh = sql.claim(p, current, ref)
    assert fresh
    with pytest.raises(CorruptPackage):
        sql.seal(p, current, ref, at+"!", "1"*64)
    sealed = sql.seal(p, current, ref, at, "2"*64)
    assert sealed == base+":"+"2"*64
    with pytest.raises(CorruptPackage):
        sql.seal(p, current, ref, at, "3"*64)
    monkeypatch.setattr(evl, "evaluate", lambda *_a, **_kw: pytest.fail("unexpected prediction"))
    with pytest.raises(CorruptPackage):
        p.experiments.evaluate_test(did)
    assert access(p)[2:] == (sealed, at)
