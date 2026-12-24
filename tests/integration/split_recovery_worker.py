"""Child-process fault injection. Stop only the disposable project's writer."""

import json
import os
from pathlib import Path
import sys

from transport_equilibrium import Project
from transport_equilibrium.splitting import SplitSpec, publication, preview
from transport_equilibrium.registry.repositories import splits as sql, publications
from transport_equilibrium.storage import Storage

point = sys.argv[1]
p = Project.open(Path.cwd())


def pause(stage, op=None):
    if stage == point:
        print(json.dumps([os.getpid(),stage]), flush=True)
        sys.stdin.readline()
        raise RuntimeError("parent closed channel")


def after(cls, method, name):
    original = getattr(cls, method)
    def hook(*args, **kwargs):
        result = original(*args, **kwargs)
        pause(name)
        return result
    setattr(cls,method,hook)


if point == "recover":
    def forbidden(*args,**kwargs):
        raise AssertionError("Unexpected search/reservation")
    preview.find_candidate = forbidden
    publications.begin = forbidden
    old = publication._Publisher.plan

    def observe(self,db,op):
        for table in ("splits","split_members"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
        assert not db.execute("SELECT 1 FROM objects WHERE object_type='SPL'").fetchall()
        return old(self,db,op)

    publication._Publisher.plan = observe
    print(json.dumps(p.splits.recover(request_key="split").to_dict()),flush=True)
else:
    after(publications,"begin","Reserved")
    after(Storage,"publish","moved")
    after(sql,"insert","inserted")
    after(sql,"delete_plan","deleted")
    original_change = publications.change

    def changed(path, op, phase, **kwargs):
        result = original_change(path,op,phase,**kwargs)
        pause(phase)
        return result

    publications.change = changed
    s = SplitSpec("z"*(1024**2) if point == "deleted" else "test", "DS-0001","random_problem",
                  2**64-1,counts=dict(train=6,val=3,test=3),stratify_by=("family",))
    v = p.splits.preview(s)
    p.splits.publish(v,audit=p.splits.audit(v),request_key="split")
