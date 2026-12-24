"""Resume a single durable output request. The execution lock spans this whole protocol."""

from hashlib import sha256
import json
import os
import sqlite3

from ...core.exceptions import ProjectError
from ...registry.database import connection
from ...registry.exceptions import RegistryError
from ...registry.repositories import executions as sql
from ...storage.filesystem import ensure_directory
from ...storage.formats.json import decode
from ..documents import ensure
from ..evaluations import service as evl
from ..models import publication as mdl


def current_project(project):
    try:
        with sql.session(project, current=True) as (_, _, info):
            return info.project_id
    except RegistryError as exc:
        if exc.sqlite_errorcode != sqlite3.SQLITE_READONLY_ROLLBACK:
            raise
        # Explicit recovery only. SQLite owns rollback and the journal.
        with connection(project.registry.path, mode="rw") as db:
            db.execute("SELECT COUNT(*) FROM sqlite_schema").fetchone()
        with sql.session(project, current=True) as (_, _, info):
            return info.project_id


def remember(db, a, stamp):
    ensure(db.execute("""UPDATE execution_attempts SET work=? WHERE attempt_id=?
                         AND status='RUNNING' AND work IS NULL""",
                      (sql.encode(stamp), a.attempt_id)).rowcount == 1, "Changed working request")


def model_stamp(doc):
    return dict(training_id=doc["training_id"], content_hash=mdl.request(doc).content_hash)


def path(project, a):
    return project.storage.resolve("data", "work/evaluations/"+sql.identifier(a.attempt_id)+".json")


def save_report(runner, a, bound):
    raw = bound._bytes
    runner.write(remember, a, dict(size=len(raw), sha256=sha256(raw).hexdigest()))
    ensure_directory(runner.p.context.paths, "data", "work/evaluations")
    tmp = path(runner.p, a).with_suffix(".part")
    with tmp.open("xb") as stream:
        stream.write(raw)
    if os.name != "nt":
        raise NotImplementedError("Exclusive rename requires Windows")
    os.rename(tmp, path(runner.p, a))


def discard_report(p, a, raw):
    try:
        f = path(p, a)
        state = f.lstat()
        if (state.st_nlink == 1 and state.st_size == len(raw) and f.read_bytes() == raw
                and os.path.samestat(state, path(p, a).lstat())):
            f.unlink()
    except (OSError, ProjectError):
        pass


def discard_registered(p, a):
    """The commit may have succeeded before the worker could clean up."""
    if a.work:
        stamp = json.loads(a.work)
        try:
            file = path(p, a)
            if file.is_file() and file.stat().st_size == stamp["size"]:
                raw = file.read_bytes()
                if sha256(raw).hexdigest() == stamp["sha256"]:
                    discard_report(p, a, raw)
        except (OSError, ProjectError):
            pass


def pending(p, a):
    """None only when no durable result or publication exists yet."""
    op = mdl._existing(p, a.request_key)
    if not a.work:
        ensure(not op, "Publication without attempt receipt")
        return
    stamp = json.loads(a.work)
    ensure(not op or op.phase in ("Reserved", "Writing", "Prepared", "Published"),
           "Registered output lacks its atomic binding")
    prepared = op and op.phase in ("Prepared", "Published")
    if "training_id" in stamp:
        work = mdl._work(p, stamp["training_id"])
        if not op and not work.exists():
            return
        folder = mdl._folder(p, op) if prepared else work
        doc = mdl.document(folder)
        ensure(model_stamp(doc) == stamp and doc["request_key"] == a.request_key
               and (not op or op.request == mdl.request(doc)), "Changed model work")
        predictor = mdl.bundle(folder, doc, op.manifest if prepared else None)
        mdl.sources(p, doc, predictor)
        return work, doc
    f = path(p, a)
    if not op and not f.exists():
        return
    if prepared:
        store = evl._store(p)
        raw = evl.canonical_bytes(store.package(mdl._folder(p, op), op.manifest))
    else:
        ensure(f.is_file() and f.stat().st_size == stamp["size"], "Missing evaluation work")
        raw = f.read_bytes()
    ensure(stamp == dict(size=len(raw), sha256=sha256(raw).hexdigest()), "Changed evaluation work")
    return evl._bound(decode(raw))


def restore(runner, op, a, parent, scheme):
    from .execution import origin
    saved = pending(runner.p, a)
    if saved is None:
        runner.write(sql.finish, a, "INTERRUPTED", "No complete working result")
        return
    callback = runner.attach(op, a)
    if scheme:
        work, doc = saved
        ensure(doc["origin"] == origin(runner.exp, op, a) and doc["split"] == parent.to_dict()
               and doc["scheme"] == scheme.to_dict() and doc["inputs"] == op.parameters,
               "Wrong model attempt")
        return mdl._publish(runner.p, work, doc, callback).reference
    ensure(saved.specification["model"] == parent.to_dict()
           and saved.specification["parameters"] == op.parameters, "Wrong evaluation attempt")
    result = evl.publish(runner.p, saved, request_key=a.request_key, attach=callback)
    discard_report(runner.p, a, saved._bytes)
    return result.reference
