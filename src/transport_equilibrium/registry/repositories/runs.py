"""Short registry transactions for generation. No scientific imports."""

import json
import sqlite3
from contextlib import contextmanager
from hashlib import sha256

from ...core.identifiers import ObjectId, ObjectType as T
from ...storage import CorruptPackage, PublicationConflict
from . import identifiers


@contextmanager
def session(project, write=False):
    with identifiers._session(project.registry.path, write=write, phase="series", minimum_version=6) as (
        db,
        _,
        info,
    ):
        yield db, str(info.project_id)


@contextmanager
def catalog_session(project):
    with identifiers._session(project.registry.path, phase="sample_catalog", minimum_version=6) as (
        db, _, info,
    ):
        yield db, str(info.project_id)


def rows(db, sql, *args):
    cur = db.cursor()
    cur.row_factory = sqlite3.Row
    return [dict(row) for row in cur.execute(sql, args)]


def one(db, sql, *args):
    result = rows(db, sql, *args)
    if len(result) != 1:
        raise CorruptPackage(f"Expected one series record for {args}")
    return result[0]


def reserve(db, kind, key, count=1):
    if identifiers._by_key(db, key):
        raise PublicationConflict("Foreign generation reservation")
    (current,) = db.execute(
        "SELECT last_number FROM id_counters WHERE object_type=?", (kind.prefix,)
    ).fetchone()
    res = identifiers._allocate(db, kind, current, count, key)
    if kind != T.SAMPLE:
        identifiers._commit_reservation(db, res.reservation_id)
    return res


def start(project, key, recipe, plan, digest):
    identifiers._check_key(key)
    with session(project, True) as (db, uid):
        data = db.execute(
            "SELECT run_number,project_id,recipe,plan,plan_hash FROM generation_runs WHERE request_key=?",
            (key,),
        ).fetchone()
        if data:
            if data[1:] != (uid, recipe, plan, digest):
                raise PublicationConflict("This RUN key already has another plan")
            return ObjectId(T.RUN, data[0])
        res = reserve(db, T.RUN, "generation:run:" + key)
        db.execute(
            "INSERT INTO generation_runs VALUES (?,?,?,?,?,?,?,0)",
            (res.first_number, uid, res.reservation_id, key, recipe, plan, digest),
        )
        return ObjectId(T.RUN, res.first_number)


def seed_queue(db, run, groups, iterations):
    for index, (gid, nets, demands) in enumerate(groups):
        prefix = f"generation:{run}:{index}:"
        pk = one(db, "SELECT object_pk FROM objects WHERE object_type='G' AND object_number=?", gid.number)[
            "object_pk"
        ]
        networks = [
            one(
                db,
                """SELECT n.object_pk FROM networks n JOIN objects o USING(object_pk)
                          WHERE graph_pk=? AND object_type='NET' AND object_number=? AND status='available'""",
                pk,
                nid.number,
            )["object_pk"]
            for nid in nets
        ]
        dem = reserve(db, T.DEMAND, prefix + "dem", len(demands))
        job = reserve(db, T.SOLVER_JOB, prefix + "job", len(demands) * len(nets))
        number = job.first_number
        for offset, (d, address, factors) in enumerate(demands):
            if not d["side"]:
                pair = None
                if d["paired"]:
                    res = reserve(db, T.DEMAND_PAIR, prefix + f"pair:{offset}")
                    pair = res.first_number
                    db.execute(
                        "INSERT INTO demand_pairs VALUES (?,?,?,?)", (pair, run, pk, res.reservation_id)
                    )
            ident = dem.first_number + offset
            db.execute(
                "INSERT INTO demands VALUES (?,?,?,?,?,?,?,?,?)",
                (ident, run, pk, dem.reservation_id, pair, d["side"], d["demand_hash"], address, factors),
            )
            for net in networks:
                db.execute(
                    """INSERT INTO solver_jobs(job_number,run_number,reservation_id,graph_pk,net_pk,
                            dem_number,max_iterations) VALUES (?,?,?,?,?,?,?)""",
                    (number, run, job.reservation_id, pk, net, ident, iterations),
                )
                number += 1
    db.execute("UPDATE generation_runs SET ready=1 WHERE run_number=?", (run,))


def require_run(db, uid, rid):
    if not db.execute(
        "SELECT 1 FROM generation_runs WHERE run_number=? AND project_id=?", (rid.number, uid)
    ).fetchone():
        raise LookupError(f"Unknown RUN: {rid}")


def _chunks(db, values):
    from itertools import batched

    limit = min(900, db.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER) - 1)
    for chunk in batched(values, limit):
        yield chunk, ",".join("?" for _ in chunk)


def sample_jobs(db, ids):
    """Resolve all explicit samples before filtering, in bounded primary-key queries."""
    by_run = {}
    for chunk, placeholders in _chunks(db, (oid.number for oid in ids)):
        missing = set(chunk)
        cur = db.execute(f"""
            SELECT s.sample_number, j.job_number, j.run_number, j.status
            FROM samples s LEFT JOIN solver_jobs j ON j.job_number=s.job_number
            WHERE s.sample_number IN ({placeholders})
        """, chunk)
        try:
            for number, job, run, status in cur:
                if status != "published":
                    raise CorruptPackage(f"Invalid JOB for {ObjectId(T.SAMPLE, number)}")
                missing.remove(number)
                by_run.setdefault(ObjectId(T.RUN, run), {})[job] = number
        finally:
            cur.close()
        if missing:
            raise LookupError(f"Unknown SMP: {ObjectId(T.SAMPLE, min(missing))}")
    return by_run


def catalog_rows(db, run_number, batch_size, jobs=None):
    """Walk the published range of jobs_by_run without dropping broken links."""
    # For explicit jobs use rowid probes even when a RUN has many unrelated jobs.
    source = "solver_jobs j" if jobs is None else "solver_jobs j NOT INDEXED"
    query = f"""
    SELECT j.job_number, j.dem_number, j.row_index, j.plan_id, j.max_iterations,
           jr.request_key AS job_key, j.job_number-jr.first_number AS ordinal,
           d.pair_number, d.side, d.demand_hash, d.factors, dr.request_key AS dem_key,
           d.dem_number-dr.first_number AS dem_offset, pr.request_key AS pair_key,
           g.topology_hash, g.geometry_hash, g.graph_hash, gp.object_number AS gid,
           g.num_nodes, g.num_edges,
           json_extract(g.metrics_json, '$.num_nodes') AS metric_nodes,
           json_extract(g.metrics_json, '$.num_directed_edges') AS metric_edges,
           json_extract(g.metrics_json, '$.num_undirected_pairs') AS metric_pairs,
           n.network_hash, netobj.object_number AS nid, br.first_number AS bpr_number, bp.bpr_hash,
           a.settings, a.diagnostics, s.sample_number, s.sample_hash,
           bo.object_number AS bid, pub.run_id AS block_run, pub.request_key AS block_key,
           sr.request_key AS sample_key
    FROM {source}
    LEFT JOIN id_reservations jr ON jr.reservation_id=j.reservation_id
        AND jr.object_type='JOB' AND jr.status='committed'
        AND j.job_number BETWEEN jr.first_number AND jr.last_number
    LEFT JOIN demands d ON d.dem_number=j.dem_number AND d.run_number=j.run_number
        AND d.graph_pk=j.graph_pk
    LEFT JOIN id_reservations dr ON dr.reservation_id=d.reservation_id
        AND dr.object_type='DEM' AND dr.status='committed'
        AND d.dem_number BETWEEN dr.first_number AND dr.last_number
    LEFT JOIN demand_pairs dp ON dp.pair_number=d.pair_number AND dp.run_number=j.run_number
        AND dp.graph_pk=j.graph_pk
    LEFT JOIN id_reservations pr ON pr.reservation_id=dp.reservation_id
        AND pr.object_type='PAIR' AND pr.status='committed' AND pr.first_number=d.pair_number
    LEFT JOIN graphs g ON g.object_pk=j.graph_pk
    LEFT JOIN objects go ON go.object_pk=g.object_pk AND go.object_type='G'
        AND go.status='available' AND go.content_hash=g.graph_hash
    LEFT JOIN publications gp ON gp.object_pk=go.object_pk AND gp.object_type='G'
        AND gp.object_number=go.object_number AND gp.reservation_id=go.reservation_id
        AND gp.content_hash=go.content_hash AND gp.phase='Registered'
    LEFT JOIN networks n ON n.object_pk=j.net_pk AND n.graph_pk=j.graph_pk
    LEFT JOIN objects netobj ON netobj.object_pk=n.object_pk AND netobj.object_type='NET'
        AND netobj.status='available' AND netobj.content_hash=n.network_hash
    LEFT JOIN publications np ON np.object_pk=netobj.object_pk AND np.phase='Registered'
        AND np.object_number=netobj.object_number AND np.reservation_id=netobj.reservation_id
        AND np.content_hash=netobj.content_hash AND np.object_type='NET'
    LEFT JOIN bpr_profiles bp ON bp.bpr_number=n.bpr_number AND bp.graph_pk=g.object_pk
        AND bp.publication_id=np.publication_id
    LEFT JOIN id_reservations br ON br.reservation_id=bp.reservation_id
        AND br.status='committed' AND br.object_type='BPR' AND br.first_number=bp.bpr_number
        AND br.last_number=bp.bpr_number AND br.request_key='generation/bpr/' || bp.publication_id
    LEFT JOIN solver_attempts a ON a.job_number=j.job_number AND a.attempt=j.attempt
        AND a.state='validated'
    LEFT JOIN block_plans p ON p.plan_id=j.plan_id AND p.run_number=j.run_number
        AND p.net_pk=j.net_pk AND j.row_index BETWEEN 0 AND p.size-1
    LEFT JOIN samples s ON s.job_number=j.job_number AND s.plan_id=p.plan_id
        AND s.row_index=j.row_index
    LEFT JOIN id_reservations sr ON sr.reservation_id=p.reservation_id
        AND sr.object_type='SMP' AND sr.status='committed'
        AND sr.first_number+j.row_index=s.sample_number AND sr.last_number-sr.first_number+1=p.size
    LEFT JOIN sample_blocks b ON b.block_pk=s.block_pk AND b.plan_id=p.plan_id
    LEFT JOIN objects bo ON bo.object_pk=b.block_pk AND bo.object_type='BLK' AND bo.status='available'
    LEFT JOIN publications pub ON pub.publication_id=p.publication_id AND pub.object_pk=bo.object_pk
        AND pub.object_number=bo.object_number AND pub.reservation_id=bo.reservation_id
        AND pub.content_hash=bo.content_hash AND pub.object_type='BLK' AND pub.phase='Registered'
    WHERE j.run_number=? AND j.status='published'
    """
    cur = db.cursor()
    try:
        cur.row_factory = sqlite3.Row
        chunks = [((), "")] if jobs is None else _chunks(db, jobs)
        for chunk, placeholders in chunks:
            condition = f" AND j.job_number IN ({placeholders})" if chunk else ""
            cur.execute(query + condition + " ORDER BY j.job_number", (run_number, *chunk))
            while batch := cur.fetchmany(batch_size):
                yield from batch
    finally:
        cur.close()

JOBS = """
SELECT j.*,d.demand_hash,d.address AS matrix,d.pair_number,d.side,d.factors,
       g.object_number AS gid,o.object_number AS nid,n.bpr_number,n.network_hash,
       a.settings,a.state,a.diagnostics,a.address,a.sha256,s.sample_number,s.sample_hash,s.row_hash,
       b.object_number AS bid,p.local_number,p.size,r.first_number
FROM solver_jobs j JOIN demands d USING(dem_number)
JOIN objects g ON g.object_pk=j.graph_pk
JOIN networks n ON n.object_pk=j.net_pk AND n.graph_pk=j.graph_pk
JOIN objects o ON o.object_pk=n.object_pk
LEFT JOIN solver_attempts a ON a.job_number=j.job_number AND a.attempt=j.attempt
LEFT JOIN block_plans p ON p.plan_id=j.plan_id
LEFT JOIN id_reservations r ON r.reservation_id=p.reservation_id
LEFT JOIN samples s ON s.job_number=j.job_number
LEFT JOIN objects b ON b.object_pk=s.block_pk
"""


def plan_block(db, run, net, size):
    plan = db.execute(
        """SELECT p.plan_id FROM block_plans p LEFT JOIN sample_blocks b USING(plan_id)
                       WHERE run_number=? AND net_pk=? AND b.block_pk IS NULL""",
        (run, net),
    ).fetchone()
    if plan:
        return plan[0]
    jobs = db.execute(
        """SELECT job_number FROM solver_jobs WHERE run_number=? AND net_pk=?
                       AND status='validated' AND plan_id IS NULL ORDER BY job_number LIMIT ?""",
        (run, net, size),
    ).fetchall()
    if not jobs or (
        len(jobs) < size
        and db.execute(
            """SELECT 1 FROM solver_jobs
            WHERE run_number=? AND net_pk=? AND status IN ('pending','running','solved') LIMIT 1""",
            (run, net),
        ).fetchone()
    ):
        return None
    nid = ObjectId(
        T.NETWORK, one(db, "SELECT object_number FROM objects WHERE object_pk=?", net)["object_number"]
    )
    (previous,) = db.execute(
        "SELECT coalesce(max(local_number),0) FROM block_plans WHERE net_pk=?", (net,)
    ).fetchone()
    (existing,) = db.execute(
        """SELECT coalesce(max(CAST(substr(address,?) AS INTEGER)),0)
                            FROM publications WHERE object_type='BLK' AND address GLOB ?""",
        (len(f"networks/{nid}/samples/block_") + 1, f"networks/{nid}/samples/block_*"),
    ).fetchone()
    pid = db.execute(
        "INSERT INTO block_plans(run_number,net_pk,local_number,size) VALUES(?,?,?,?)",
        (run, net, max(previous, existing) + 1, len(jobs)),
    ).lastrowid
    db.executemany(
        "UPDATE solver_jobs SET plan_id=?,row_index=? WHERE job_number=?",
        [(pid, i, j) for i, (j,) in enumerate(jobs)],
    )
    return pid


def check_rows(db):
    for table, field, kind in (
        ("generation_runs", "run", "RUN"),
        ("demands", "dem", "DEM"),
        ("demand_pairs", "pair", "PAIR"),
        ("solver_jobs", "job", "JOB"),
    ):
        if db.execute(
            f"""SELECT 1 FROM {table} JOIN id_reservations USING(reservation_id)
                    WHERE object_type<>? OR id_reservations.status<>'committed' OR {field}_number NOT BETWEEN first_number AND last_number
                    LIMIT 1""",
            (kind,),
        ).fetchone():
            raise CorruptPackage(f"Invalid reservation for {table}")
    for recipe, plan, digest in db.execute("SELECT recipe,plan,plan_hash FROM generation_runs"):
        if (
            sha256(plan.encode()).hexdigest() != digest
            or json.loads(plan)["recipe_hash"] != sha256(recipe.encode()).hexdigest()
        ):
            raise CorruptPackage("RUN plan mismatch")
    for sql in (
        """SELECT 1 FROM solver_jobs j JOIN networks n ON n.object_pk=j.net_pk
           LEFT JOIN samples s USING(job_number) LEFT JOIN solver_attempts a USING(job_number,attempt)
           WHERE j.graph_pk<>n.graph_pk OR (j.status='published')<>(s.sample_number IS NOT NULL)
           OR (j.attempt>0 AND a.state IS NULL) OR (j.status='published' AND a.state<>'validated')""",
        """SELECT 1 FROM block_plans p JOIN id_reservations r USING(reservation_id)
           LEFT JOIN sample_blocks b USING(plan_id) JOIN publications u USING(publication_id)
           WHERE r.object_type<>'SMP' OR r.last_number-r.first_number+1<>p.size
           OR u.object_type<>'BLK' OR (b.block_pk IS NULL)<>(r.status='reserved')
           OR (b.block_pk IS NOT NULL AND (b.block_pk<>u.object_pk OR r.status<>'committed'
           OR p.size<>(SELECT count(*) FROM samples s WHERE s.plan_id=p.plan_id)))""",
        """SELECT 1 FROM samples s JOIN block_plans p USING(plan_id) JOIN id_reservations r USING(reservation_id)
           WHERE s.sample_number<>r.first_number+s.row_index OR s.row_index>=p.size""",
        """SELECT 1 FROM demand_pairs p WHERE 2<>(SELECT count(*) FROM demands d WHERE d.pair_number=p.pair_number)""",
    ):
        if db.execute(sql + " LIMIT 1").fetchone():
            raise CorruptPackage("Inconsistent generation queue or block")
