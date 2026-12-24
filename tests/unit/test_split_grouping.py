"""Independent graph and enumeration oracles for the split precheck."""

from decimal import Decimal, localcontext
from itertools import product
import json
from random import Random
from types import SimpleNamespace

import pytest

from transport_equilibrium.core.exceptions import IdentifierError
from transport_equilibrium.core.identifiers import ObjectId, ObjectType as T
from transport_equilibrium.splitting import SplitSpec, SplitGroup, SplitIssue
from transport_equilibrium.splitting.feasibility import check
from transport_equilibrium.splitting.grouping import group
from transport_equilibrium.storage import CorruptPackage


def spec(strategy="random_problem", **kw):
    return SplitSpec("test","DS-0001",strategy,42,**kw)


def row(i, **kw):
    values = dict(sample_id=ObjectId(T.SAMPLE,i), sample_hash=f"s{i}", problem_hash=f"p{i}",
                  solution_hash=f"x{i}", network_hash=f"n{i}", network_id=i, bpr_id=i,
                  topology_hash=f"t{i}", graph_id=i, graph_hash=f"g{i}", demand_id=i,
                  demand_hash=f"d{i}", pair_id=None, side=0, family="grid", scenario="constant",
                  pattern="uniform", regime="low", nodes=12, edges=34, q=10., run_id=1)
    return SimpleNamespace(**(values | kw))


def run(s, rows):
    ids = tuple(r.sample_id for r in rows)
    hashes = tuple(r.sample_hash for r in rows)
    groups, stats = group(s, ids, hashes, iter(rows))
    bounds, issues = check(s, len(rows), groups, stats)
    assert all(isinstance(g, SplitGroup) for g in groups)
    assert all(isinstance(i, SplitIssue) for i in issues)
    return groups, stats, bounds, [i.code for i in issues]


def test_defaults():
    for seed in (0,2**64-1):
        a = SplitSpec("a","DS-0001","unseen_network",seed)
        assert a == SplitSpec("a",ObjectId(T.DATASET,1),"unseen_network",seed)
        assert a.keep_pairs and not a.allow_demand_overlap and not a.allow_pair_overlap
        assert a.size_unit=="fractions" and a.allocation_tolerance_pp==a.size_tolerance_pp==1
        assert a.experiment_purpose and a.policy_version==1
        assert a.to_dict()["fractions"] == dict(train="0.7",val="0.15",test="0.15")
        assert json.loads(json.dumps(a.to_dict(),allow_nan=False))["seed"]==seed


@pytest.mark.parametrize("bad", [
    {"name":" "}, {"dataset_id":"DS-1"}, {"dataset_id":"G-0001"}, {"dataset_id":1},
    {"strategy":"unseen_family"}, {"seed":-1}, {"seed":2**64}, {"seed":True}, {"seed":1.0},
    {"fixed_factors":["max_load"]}, {"varying_factors":["relative_gap"]},
    {"fixed_factors":["q"],"varying_factors":["q"]}, {"fixed_factors":["q","q"]},
    {"stratify_by":["family","family"]}, {"stratify_by":["q"]}, {"stratify_by":"regime"},
    {"size_tolerance_pp":True}, {"size_tolerance_pp":101}, {"allocation_tolerance_pp":float("inf")},
    {"allocation_tolerance_pp":-1}, {"allocation_tolerance_pp":False}, {"min_counts":{}},
    {"experiment_purpose":"  "}, {"keep_pairs":0}, {"allow_pair_overlap":True},
    {"keep_pairs":False}, {"keep_pairs":False,"allow_pair_overlap":True},
    {"allow_demand_overlap":False}, {"strategy":"unseen_network","allow_demand_overlap":1},
    {"counts":{}}, {"counts":dict(train=1,val=2)}, {"counts":dict(train=1,val=2,test=True)},
    {"counts":dict(train=1,val=2,test=0)}, {"counts":dict(train=1,val=2,test=3),"size_tolerance_pp":1},
    {"counts":dict(train=1,val=2,test=3),"fractions":{}},
    {"fractions":dict(train=.7,val=.1,test=.1)}, {"fractions":dict(train=float("nan"),val=.1,test=.1)},
    {"fractions":dict(train=1,val=-.1,test=.1)}, {"fractions":dict(train=.7,val=.3,test=0)},
])
def test_bad(bad):
    args = dict(name="test",dataset_id="DS-0001",strategy="random_problem",seed=0)
    with pytest.raises((ValueError,TypeError,IdentifierError)):
        SplitSpec(**(args | bad))


def test_exact_decimal():
    f = dict(test=Decimal(".15"),train=Decimal(".700000000000000000000001"),
             val=Decimal(".149999999999999999999999"))
    with localcontext() as ctx:
        ctx.prec = 1
        s = spec(fractions=f,size_tolerance_pp=0)
        f["test"] = Decimal(".150000000000000000000001")
        with pytest.raises(ValueError):
            spec(fractions=f)
        assert s.to_dict()["fractions"]["test"]=="0.15"
        assert s.to_dict()["fractions"]["train"]=="0.700000000000000000000001"
        assert run(s,[row(i+1) for i in range(100)])[2]["train"]["lower"]==71
    with pytest.raises(TypeError):
        s.fractions["train"]=1


@pytest.mark.parametrize("strategy,fields", [
    ("random_problem",["sample_hash"]), ("random_problem",["problem_hash"]),
    ("unseen_demand",["demand_hash"]), ("unseen_demand",["graph_id","demand_id"]),
    ("unseen_network",["network_hash"]), ("unseen_network",["network_id"]),
    ("unseen_network",["graph_id","bpr_id"]), ("unseen_topology",["topology_hash"]),
    ("unseen_topology",["graph_hash"]), ("unseen_topology",["graph_id"]),
])
def test_rules(strategy,fields):
    a = row(1)
    b = row(2,**{name:getattr(a,name) for name in fields})
    groups = run(spec(strategy),[a,b,row(3,solution_hash=a.solution_hash)])[0]
    assert [g.size for g in groups]==[2,1]
    assert groups[0].sample_ids==(a.sample_id,b.sample_id)


def test_pairs():
    rows = [row(1,pair_id=1),row(2,pair_id=1),row(3,pair_id=1,side=1),
            row(4,pair_id=2),row(5,pair_id=2),row(6),row(7)]
    a = spec("unseen_network",allow_demand_overlap=True)
    groups, stats, *_ = run(a,rows)
    assert [g.size for g in groups]==[3,2,1,1]
    assert (stats["complete_pairs"],stats["incomplete_pairs"],stats["singletons"])==(1,1,2)
    rows[-1].problem_hash=rows[-2].problem_hash
    relaxed = spec("unseen_network",allow_demand_overlap=True,keep_pairs=False,
                   allow_pair_overlap=True,experiment_purpose="compare profiles")
    assert len(run(relaxed,rows)[0])==6


def test_transitive():
    rows = [row(1),row(2,demand_hash="d1",pair_id=1),row(3,pair_id=1)]
    assert len(run(spec("unseen_demand"),rows)[0])==1
    with pytest.raises(CorruptPackage):
        run(spec(),[rows[0],rows[0]])


def test_product():
    rows = [row(3*i+j+1,demand_hash=str(i),network_hash=str(j)) for i,j in product(range(3),repeat=2)]
    counts = dict(train=3,val=3,test=3)
    for strategy,allowed,n in (("random_problem",{},9),("unseen_demand",{},3),
                               ("unseen_network",dict(allow_demand_overlap=True),3),("unseen_network",{},1)):
        groups,_,_,errors = run(spec(strategy,counts=counts,**allowed),rows)
        assert len(groups)==n and bool(errors)==(n==1)


def test_sizes():
    rows = [row(i+1) for i in range(100)]
    b = run(spec(),rows)[2]
    assert [(x["lower"],x["upper"]) for x in b.values()]==[(69,71),(14,16),(14,16)]
    assert "SIZE_BOUNDS_INFEASIBLE" in run(spec(size_tolerance_pp=0),rows[:7])[3]
    assert run(spec(counts=dict(train=1,val=1,test=1)),rows)[3]==["COUNT_TOTAL_MISMATCH"]
    for size,targets,possible in ((4,(4,1,1),True),(8,(6,2,2),False)):
        items = [row(i+1,problem_hash="x" if i<size else str(i)) for i in range(size+2)]
        s = spec(counts=dict(zip(("train","val","test"),targets)))
        assert s.size_tolerance_pp==0
        assert run(s,items)[3]==([] if possible else ["GROUP_TOO_LARGE"])
    s = spec("unseen_topology",size_tolerance_pp=100)
    items = [row(i+1,topology_hash=str(i%2)) for i in range(10)]
    assert run(s,items)[3]==["INSUFFICIENT_GROUPS"]
    assert run(s,items)[2]["train"]["effective_upper"]==8


def test_strata_boundary():
    rows = [row(i+1,regime="high" if i==0 else "low") for i in range(10)]
    for tol, expected in ((Decimal("9.999999999999999999999"),True),(10,False),(11,False)):
        s = spec(stratify_by=("regime",),allocation_tolerance_pp=tol,size_tolerance_pp=100)
        assert ("INSUFFICIENT_STRATUM_GROUPS" in run(s,rows)[3]) == expected


def test_oracles():
    rng = Random(23)
    feasible = 0
    for _ in range(150):
        n = rng.randrange(3,9)
        rows = [row(i+1,demand_hash=str(rng.randrange(n)),pair_id=rng.choice([None,None,None,1,2]),
                    regime=rng.choice(["high","low"])) for i in range(n)]
        s = spec("unseen_demand",size_tolerance_pp=40,stratify_by=["regime"],allocation_tolerance_pp=40)
        groups,stats,bounds,errors = run(s,rows)
        components = []
        unseen = set(range(n))
        while unseen:
            stack = [min(unseen)]
            unseen.remove(stack[0])
            component = []
            while stack:
                a = rows[stack.pop()]
                component.append(a.sample_id.number)
                for j in list(unseen):
                    b = rows[j]
                    if a.demand_hash==b.demand_hash or a.pair_id is not None and a.pair_id==b.pair_id:
                        unseen.remove(j)
                        stack.append(j)
            components.append(sorted(component))
        assert components == [[sid.number for sid in g.sample_ids] for g in groups]
        for assignment in product(range(3),repeat=len(components)):
            parts = [[i for g,p in zip(components,assignment) if p==part for i in g] for part in range(3)]
            if not all(parts) or not all(abs(100*len(part)-target*n)<=40*n
                                        for part,target in zip(parts,(70,15,15))):
                continue
            high = sum(r.regime=="high" for r in rows)
            if all(100*abs(n*sum(rows[i-1].regime=="high" for i in part)-high*len(part))
                   <=40*n*len(part) for part in parts):
                assert not errors
                feasible += 1
                break
    assert feasible>0
