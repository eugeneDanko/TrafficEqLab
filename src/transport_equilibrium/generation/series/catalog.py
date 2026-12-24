"""Streaming registry metadata for published samples, without array access."""

import json
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from math import isfinite

from ...core.hashing import content_hash
from ...core.identifiers import ObjectId, ObjectType as T
from ...registry.repositories import runs as sql
from ...storage import CorruptPackage
from .recipe import dump
from ...equilibrium.model import METHOD, VERSION
from .work import checked_run, require


@dataclass(frozen=True, slots=True)
class SampleRecord:
    sample_id: ObjectId
    run_id: ObjectId
    job_id: ObjectId
    graph_id: ObjectId
    network_id: ObjectId
    bpr_id: ObjectId
    demand_id: ObjectId
    pair_id: ObjectId | None
    block_id: ObjectId
    row_index: int
    topology_hash: str
    graph_hash: str
    network_hash: str
    demand_hash: str
    problem_hash: str
    solution_hash: str
    sample_hash: str
    family: str
    scenario: str
    pattern: str
    q: float
    regime: str
    side: int
    relative_gap: float
    max_load: float


def _record(rid, groups, settings, row):
    # seed_queue reserves consecutive JOBs per group, demand-major, NET-minor.
    prefix, group = groups[row["job_key"]]
    offset, net_index = divmod(row["ordinal"], len(group["nets"]))
    demand, net = group["demands"][offset], group["nets"][net_index]
    factors = dict(**demand, family=group["family"], graph_hash=group["graph_hash"])
    pair = row["pair_number"]
    key = f"series:block:{rid}:{row['plan_id']}"
    attempt = json.loads(row["diagnostics"])
    diag = attempt["result"]
    problem = content_hash("problem", {"network": net["network_hash"], "demand": demand["demand_hash"]})
    require(
        row["gid"] and row["nid"] and row["bid"] and row["bpr_number"]
        and row["graph_hash"] == group["graph_hash"]
        and row["graph_hash"] == content_hash(
            "graph", {"topology": row["topology_hash"], "geometry": row["geometry_hash"]}
        )
        and row["network_hash"] == net["network_hash"] and row["bpr_hash"] == net["bpr_hash"]
        and row["dem_key"] == prefix + "dem" and row["dem_offset"] == offset
        and row["demand_hash"] == demand["demand_hash"] and row["factors"] == dump(factors)
        and row["side"] == demand["side"] and bool(pair) == demand["paired"]
        and (not pair or row["pair_key"] == prefix + f"pair:{offset - demand['side']}")
        and row["block_run"] == str(rid) and row["block_key"] == key
        and row["sample_key"] == key + ":samples"
        and problem == diag["problem_hash"]
        and row["sample_hash"] == diag["sample_hash"] == content_hash(
            "sample", {"problem": problem, "solution": diag["solution_hash"]}
        )
        and not attempt["validation"]["issues"]
        and diag["method"] == METHOD and diag["version"] == VERSION
        and diag["reason"] in ("converged", "zero_demand")
        and json.loads(row["settings"]) == asdict(replace(settings, max_iterations=row["max_iterations"]))
        and isfinite(diag["relative_gap"]) and isfinite(diag["max_load"]),
        f"Invalid published references for {rid}, JOB {row['job_number']}",
    )
    return SampleRecord(
        ObjectId(T.SAMPLE, row["sample_number"]), rid, ObjectId(T.SOLVER_JOB, row["job_number"]),
        ObjectId(T.GRAPH, row["gid"]), ObjectId(T.NETWORK, row["nid"]), ObjectId(T.BPR, row["bpr_number"]),
        ObjectId(T.DEMAND, row["dem_number"]), ObjectId(T.DEMAND_PAIR, pair) if pair else None,
        ObjectId(T.SAMPLE_BLOCK, row["bid"]), row["row_index"], row["topology_hash"], row["graph_hash"],
        row["network_hash"], row["demand_hash"], diag["problem_hash"], diag["solution_hash"],
        row["sample_hash"], group["family"], net["scenario"], demand["pattern"], demand["q"],
        demand["regime"], demand["side"], diag["relative_gap"], diag["max_load"],
    )


def run_context(db, uid, rid):
    row = sql.one(db, "SELECT * FROM generation_runs WHERE run_number=?", rid.number)
    try:
        recipe, plan, ready, _ = checked_run(row, uid)
    except (KeyError, IndexError, ValueError, TypeError, ArithmeticError) as exc:
        raise CorruptPackage(f"Invalid plan for {rid}") from exc
    groups = {}
    for i, group in enumerate(plan["groups"]):
        prefix = f"generation:{rid.number}:{i}:"
        groups[prefix + "job"] = prefix, group
    return groups, recipe.settings, ready


def checked_record(rid, context, record):
    groups, settings, ready = context
    require(ready, f"Published JOB in unprepared {rid}")
    try:
        item = _record(rid, groups, settings, record)
    except (KeyError, IndexError, ValueError, TypeError, ArithmeticError) as exc:
        raise CorruptPackage(f"Invalid {rid}, JOB {record['job_number']}") from exc
    n, e = record["num_nodes"], record["num_edges"]
    require(
        type(n) is int and n >= 2 and type(e) is int and e % 2 == 0
        and 2 * (n - 1) <= e <= n * (n - 1)
        and all(type(record[k]) is int and record[k] == value for k, value in (
            ("metric_nodes", n), ("metric_edges", e), ("metric_pairs", e // 2)
        )), f"Invalid graph dimensions for {item.graph_id}",
    )
    return item, n, e


def _one_run(db, uid, rid, size, jobs=None):
    context = run_context(db, uid, rid)
    count = 0
    with closing(sql.catalog_rows(db, rid.number, size, jobs)) as rows:
        for record in rows:
            item, n, e = checked_record(rid, context, record)
            if jobs is not None:
                require(jobs.get(item.job_id.number) == item.sample_id.number,
                        f"Unexpected SMP for {item.job_id}")
            count += 1
            yield item, n, e
    if jobs is not None:
        require(count == len(jobs), f"Incomplete published sample set for {rid}")


def candidates(db, uid, run_ids, sample_ids, batch_size):
    by_run = sql.sample_jobs(db, sample_ids) if sample_ids is not None else {}
    ids = run_ids if run_ids is not None else sorted(by_run, key=lambda rid: rid.number)
    for rid in ids:
        sql.require_run(db, uid, rid)
    for rid in ids:
        yield from _one_run(db, uid, rid, batch_size, by_run.get(rid))


def catalog(project, ids, batch_size):
    if not ids:
        return
    with sql.catalog_session(project) as (db, uid):
        with closing(candidates(db, uid, ids, None, batch_size)) as rows:
            for item, _, _ in rows:
                yield item
