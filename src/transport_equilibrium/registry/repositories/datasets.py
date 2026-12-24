"""Dataset SQL. Every write uses the transaction supplied by the coordinator."""

import sqlite3
from contextlib import ExitStack, contextmanager
from itertools import batched

from ..database import connection
from ..exceptions import RegistryError

from ...core.identifiers import ObjectId, ObjectType as T
from ...storage import CorruptPackage, PublicationConflict
from . import generation, identifiers, publications, runs

BATCH = 5000


def session(project):
    return identifiers._session(project.registry.path, minimum_version=7, phase="dataset")


def publication_session(project):
    """Publication preflight and recovery require the current schema, even for lookups."""
    return identifiers._session(project.registry.path, minimum_version=7, phase="dataset_publication")


@contextmanager
def recovery_session(project):
    """Allow SQLite to roll back a hot journal only when read-only opening requires it."""
    with ExitStack() as stack:
        try:
            current = stack.enter_context(publication_session(project))
        except RegistryError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_READONLY_ROLLBACK:
                raise
            # Existing file only. SQLite performs recovery before the first read.
            with connection(project.registry.path, mode="rw") as db:
                db.execute("SELECT count(*) FROM sqlite_schema").fetchone()
            current = stack.enter_context(publication_session(project))
        yield current


def lookup(db, uid, key):
    op = publications.load(db, uid, key=key)
    if op is None and identifiers._by_key(db, key) is not None:
        raise PublicationConflict(f"{key}: standalone reservation")
    return op


def identity(db, op):
    row = db.execute(
        """SELECT publication_id,object_pk,reservation_id,object_number,project_id,
                  content_hash,created_at,handler,phase FROM publications
           WHERE request_key=? AND object_type='DS'""", (op.request.request_key,),
    ).fetchone()
    if row is None or row[2:] != (op.reservation_id, op.object_id.number, str(op.request.project_id),
                                  op.request.content_hash, op.created_at, op.handler, op.phase):
        raise CorruptPackage(f"Dataset operation mismatch: {op.object_id}")
    return row[:2]


def save_plan(db, values):
    db.execute("""INSERT INTO dataset_publication_plans
        (publication_id,plan_version,sample_count,specification_json,statistics_json,
         sample_ids,sample_hashes,plan_hash) VALUES (?,?,?,?,?,?,?,?)""", values)


def read_plan(db, pid):
    row = db.execute("""SELECT publication_id,plan_version,sample_count,specification_json,
                        statistics_json,sample_ids,sample_hashes,plan_hash
                        FROM dataset_publication_plans WHERE publication_id=?""", (pid,)).fetchone()
    if row is None:
        raise CorruptPackage(f"Missing dataset plan for publication {pid}")
    return row


def delete_plan(db, pid, digest):
    if db.execute("DELETE FROM dataset_publication_plans WHERE publication_id=? AND plan_hash=?",
                  (pid, digest)).rowcount != 1:
        raise CorruptPackage(f"Failed to remove plan {pid}")


def insert_batch(db, batch):
    db.executemany("INSERT INTO dataset_members(dataset_pk,sample_number) VALUES (?,?)", batch)


def insert(db, pk, values, ids):
    db.execute("""INSERT INTO datasets
        (object_pk,name,description,specification_hash,membership_hash,dataset_hash,selection_version,
         sample_count,unique_graphs,unique_topologies,unique_networks,unique_demands,unique_problems,unique_samples)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (pk, *values))
    for batch in batched(((pk, oid.number) for oid in ids), BATCH):
        insert_batch(db, batch)


def check_registration(db, pid, pk):
    if read_plan_exists(db, pid):
        raise CorruptPackage("Leftover dataset plan")
    if db.execute("""SELECT 1 FROM files WHERE (publication_id=?1 AND object_pk<>?2)
                     OR (object_pk=?2 AND publication_id<>?1) LIMIT 1""", (pid, pk)).fetchone():
        raise CorruptPackage("Invalid file ownership")


def read_plan_exists(db, pid):
    return db.execute("SELECT 1 FROM dataset_publication_plans WHERE publication_id=?", (pid,)).fetchone() is not None


def member_numbers(db, pk):
    cur = db.execute("SELECT sample_number FROM dataset_members WHERE dataset_pk=? ORDER BY sample_number", (pk,))
    try:
        for number, in cur:
            yield number
    finally:
        cur.close()


def audit_stamp(db, pk):
    """Compare only this registration's links. Keep no SQL rows after the snapshot."""
    from hashlib import sha256

    digest = sha256()
    run_ids, objects = set(), set()
    for row in db.execute("""
        SELECT j.run_number,j.graph_pk,j.net_pk,s.block_pk,m.sample_number,
               s.*,j.*,d.*,dp.*,a.*,b.*,bp.*,jr.*,dr.*,pr.*,sr.*
        FROM dataset_members m
        LEFT JOIN samples s USING(sample_number)
        LEFT JOIN solver_jobs j ON j.job_number=s.job_number
        LEFT JOIN demands d ON d.dem_number=j.dem_number
        LEFT JOIN demand_pairs dp ON dp.pair_number=d.pair_number
        LEFT JOIN solver_attempts a ON a.job_number=j.job_number AND a.attempt=j.attempt
        LEFT JOIN sample_blocks b ON b.block_pk=s.block_pk
        LEFT JOIN block_plans bp ON bp.plan_id=s.plan_id
        LEFT JOIN id_reservations jr ON jr.reservation_id=j.reservation_id
        LEFT JOIN id_reservations dr ON dr.reservation_id=d.reservation_id
        LEFT JOIN id_reservations pr ON pr.reservation_id=dp.reservation_id
        LEFT JOIN id_reservations sr ON sr.reservation_id=bp.reservation_id
        WHERE m.dataset_pk=? ORDER BY m.sample_number""", (pk,)):
        run_ids.add(row[0])
        objects.update(row[1:4])
        digest.update(repr(row).encode())
    for keys, query in (
        (run_ids, "SELECT g.*,r.* FROM generation_runs g LEFT JOIN id_reservations r USING(reservation_id) "
                  "WHERE g.run_number IN ({}) ORDER BY g.run_number"),
        (objects, """SELECT o.*,u.*,g.*,n.*,b.*,s.*,r.*,br.*
                     FROM objects o LEFT JOIN publications u USING(object_pk)
                     LEFT JOIN graphs g USING(object_pk) LEFT JOIN networks n USING(object_pk)
                     LEFT JOIN bpr_profiles b ON b.bpr_number=n.bpr_number
                     LEFT JOIN sample_blocks s ON s.block_pk=o.object_pk
                     LEFT JOIN id_reservations r ON r.reservation_id=o.reservation_id
                     LEFT JOIN id_reservations br ON br.reservation_id=b.reservation_id
                     WHERE o.object_pk IN ({}) ORDER BY o.object_pk"""),
        (objects, "SELECT * FROM files WHERE object_pk IN ({}) ORDER BY object_pk,file_id"),
    ):
        for chunk, placeholders in runs._chunks(db, sorted(keys - {None})):
            for row in db.execute(query.format(placeholders), chunk):
                digest.update(repr(row).encode())
    return digest.digest()


def audit_links(db, ids):
    """Preserve broken references, including missing domain rows and unavailable objects."""
    links = {}
    for chunk, placeholders in runs._chunks(db, (sid.number for sid in ids)):
        for row in runs.rows(db, f"""
            SELECT s.*,j.run_number,j.row_index AS position,j.status,j.plan_id AS job_plan,
                   j.graph_pk,j.net_pk,j.dem_number,j.job_number AS job,
                   d.dem_number AS demand,d.pair_number,dp.pair_number AS pair,
                   r.run_number AS run,rr.reservation_id AS run_reservation,g.object_pk AS graph,n.object_pk AS network,
                   n.bpr_number,bp.bpr_number AS bpr,b.block_pk AS block,b.plan_id AS block_plan,
                   COALESCE(go.object_number,gp.object_number) AS gid,go.status AS gs,
                   COALESCE(no.object_number,np.object_number) AS nid,no.status AS ns,
                   COALESCE(bo.object_number,bu.object_number) AS bid,bo.status AS bs,
                   gp.phase AS gphase,np.phase AS nphase,bu.phase AS bphase
            FROM samples s LEFT JOIN solver_jobs j ON j.job_number=s.job_number
            LEFT JOIN generation_runs r ON r.run_number=j.run_number
            LEFT JOIN id_reservations rr ON rr.reservation_id=r.reservation_id
                AND rr.status='committed' AND rr.object_type='RUN'
                AND rr.first_number=r.run_number AND rr.last_number=r.run_number
                AND rr.request_key='generation:run:'||r.request_key
            LEFT JOIN demands d ON d.dem_number=j.dem_number
            LEFT JOIN demand_pairs dp ON dp.pair_number=d.pair_number
            LEFT JOIN graphs g ON g.object_pk=j.graph_pk
            LEFT JOIN networks n ON n.object_pk=j.net_pk
            LEFT JOIN bpr_profiles bp ON bp.bpr_number=n.bpr_number
            LEFT JOIN sample_blocks b ON b.block_pk=s.block_pk
            LEFT JOIN objects go ON go.object_pk=j.graph_pk AND go.object_type='G'
            LEFT JOIN objects no ON no.object_pk=j.net_pk AND no.object_type='NET'
            LEFT JOIN objects bo ON bo.object_pk=s.block_pk AND bo.object_type='BLK'
            LEFT JOIN publications gp ON gp.object_pk=j.graph_pk AND gp.object_type='G'
            LEFT JOIN publications np ON np.object_pk=j.net_pk AND np.object_type='NET'
            LEFT JOIN publications bu ON bu.object_pk=s.block_pk AND bu.object_type='BLK'
            WHERE s.sample_number IN ({placeholders})""", *chunk):
            links[row["sample_number"]] = row
    return links


def dataset_header(db, pk):
    return db.execute("""SELECT name,description,specification_hash,membership_hash,dataset_hash,
                        selection_version,sample_count,unique_graphs,unique_topologies,unique_networks,
                        unique_demands,unique_problems,unique_samples FROM datasets WHERE object_pk=?""",
                     (pk,)).fetchone()


def verify_header(db, op, values, *, pending=False):
    pid, pk = identity(db, op)
    row = dataset_header(db, pk)
    if row != values or (not pending and read_plan_exists(db, pid)):
        raise CorruptPackage(f"{op.object_id}: invalid dataset index or leftover plan")
    return pk


def verify_members(db, pk, ids):
    for chunk, placeholders in runs._chunks(db, (oid.number for oid in ids)):
        rows = db.execute(f"""SELECT sample_number FROM dataset_members
                              WHERE dataset_pk=? AND sample_number IN ({placeholders})""",
                          (pk, *chunk)).fetchall()
        missing = set(chunk).difference(n for n, in rows)
        if missing:
            raise CorruptPackage(f"Missing dataset member {ObjectId(T.SAMPLE, min(missing))}")


def verify_index(db, op, values, ids, *, pending=False):
    pk = verify_header(db, op, values, pending=pending)
    cur = db.execute("SELECT sample_number FROM dataset_members WHERE dataset_pk=? ORDER BY sample_number", (pk,))
    try:
        for oid in ids:
            if cur.fetchone() != (oid.number,):
                raise CorruptPackage(f"{op.object_id}: membership mismatch at {oid}")
        if cur.fetchone() is not None:
            raise CorruptPackage(f"{op.object_id}: unexpected members")
    finally:
        cur.close()


def selected_jobs(db, records):
    result = {}
    for chunk, placeholders in runs._chunks(db, (r.job_id.number for r in records)):
        for row in runs.rows(db, runs.JOBS + f" WHERE j.job_number IN ({placeholders})", *chunk):
            result[row["sample_number"]] = row
    return result


def block_members(db, job):
    """Check physical row mapping, including unselected siblings, in row order."""
    rows = runs.rows(db, """
        SELECT j.job_number,j.row_index,s.sample_number,s.sample_hash,
               json_extract(a.diagnostics,'$.result.sample_hash') AS saved_hash
        FROM solver_jobs j
        JOIN solver_attempts a USING(job_number,attempt)
        JOIN samples s ON s.job_number=j.job_number AND s.row_index=j.row_index AND s.plan_id=j.plan_id
        JOIN sample_blocks b ON b.block_pk=s.block_pk AND b.plan_id=j.plan_id AND b.schema_version=1
        JOIN objects o ON o.object_pk=b.block_pk AND o.object_type='BLK' AND o.object_number=?
        WHERE j.plan_id=? AND j.run_number=? AND j.net_pk=? AND j.graph_pk=?
          AND j.status='published' AND a.state='validated' ORDER BY j.row_index""",
        job["bid"], job["plan_id"], job["run_number"], job["net_pk"], job["graph_pk"])
    if len(rows) != job["size"] or any(
        r["row_index"] != i or r["sample_number"] != job["first_number"] + i
        or r["sample_hash"] != r["saved_hash"] for i, r in enumerate(rows)
    ):
        raise CorruptPackage(f"Invalid membership for BLK {job['bid']}")
    return [[r["job_number"], r["sample_hash"]] for r in rows]


def run_metadata(db, rid):
    return runs.one(db, """SELECT recipe,plan_hash,reservation_id,request_key
                           FROM generation_runs WHERE run_number=?""", rid.number)


def dependency(db, uid, oid):
    op = publications.load(db, uid, oid=oid)
    if op is None or op.phase != "Registered" or op.status != "available":
        raise CorruptPackage(f"Unavailable dependency {oid}")
    if oid.object_type is T.GRAPH:
        data = generation.graph_row(db, oid)
    elif oid.object_type is T.NETWORK:
        data = generation.profile_row(db, oid)
    else:
        data = runs.one(db, """
            SELECT p.plan_id,p.publication_id,p.reservation_id,b.block_pk,r.first_number,r.last_number
            FROM sample_blocks b JOIN block_plans p USING(plan_id)
            JOIN publications u ON u.publication_id=p.publication_id AND u.object_pk=b.block_pk
            JOIN id_reservations r ON r.reservation_id=p.reservation_id
            WHERE u.request_key=? AND r.status='committed' AND r.object_type='SMP'
                AND r.last_number-r.first_number+1=p.size""", op.request.request_key)
    return op, data
