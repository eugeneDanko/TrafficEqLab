"""Generation rows and integrity checks. No optional scientific imports."""

from ...core.hashing import content_hash
from ...core.identifiers import ObjectId, ObjectType
from ...storage import CorruptPackage, PublicationConflict
from ...storage.formats.json import decode, encode
from . import identifiers


def _json(value):
    return encode(value).decode()


def graph_row(db, oid):
    row = db.execute("""
        SELECT g.object_pk,g.graph_hash,g.topology_hash,g.geometry_hash,g.num_nodes,g.num_edges,
               g.metrics_json,g.generator_json,o.content_hash,o.status
        FROM graphs g JOIN objects o USING(object_pk)
        WHERE o.object_type='G' AND o.object_number=?
    """, (oid.number,)).fetchone()
    if row is None:
        raise CorruptPackage(f"Missing generated graph {oid}")
    pk, gh, th, xy, n, e, metrics, generator, digest, status = row
    if gh != digest or gh != content_hash("graph", {"topology": th, "geometry": xy}):
        raise CorruptPackage("Graph hashes disagree")
    return pk, gh, th, xy, n, e, metrics, generator, status


def reserve_graph(db, op):
    if db.execute("""
        SELECT 1 FROM publications WHERE object_type='G' AND content_hash=? AND request_key<>?
        AND handler LIKE 'register:gen-graph-v1:%'
    """, (op.request.content_hash, op.request.request_key)).fetchone():
        raise PublicationConflict("Graph already reserved with another key")


def graph_data(graph, meta):
    import json
    from dataclasses import asdict

    return (graph.graph_hash, graph.topology_hash, graph.geometry_hash, len(graph.node_id),
            len(graph.edge_id), _json(json.loads(json.dumps(asdict(graph.metrics)))), _json(meta["generator"]))


def insert_graph(db, record, data):
    pk, = db.execute("SELECT object_pk FROM objects WHERE reservation_id=?", (record.reservation_id,)).fetchone()
    db.execute("INSERT INTO graphs VALUES (?,?,?,?,?,?,?,?)", (pk, *data))


def reserve_profile(db, op, graph_id, topology_hash, bpr_hash, origin):
    pk, _, th, *rest = graph_row(db, graph_id)
    status = rest[-1]
    if status != "available" or topology_hash != th:
        raise PublicationConflict("Graph changed or unavailable")
    if db.execute("SELECT 1 FROM bpr_profiles WHERE graph_pk=? AND bpr_hash=?", (pk, bpr_hash)).fetchone():
        raise PublicationConflict("Profile already reserved for this graph")
    pid, = db.execute("SELECT publication_id FROM publications WHERE reservation_id=?", (op.reservation_id,)).fetchone()
    key = f"generation/bpr/{pid}"
    if identifiers._by_key(db, key) is not None:
        raise PublicationConflict("BPR reservation key occupied")
    current, = db.execute("SELECT last_number FROM id_counters WHERE object_type='BPR'").fetchone()
    res = identifiers._allocate(db, ObjectType.BPR, current, 1, key)
    db.execute("INSERT INTO bpr_profiles VALUES (?,?,?,?,?,?)",
               (res.first_number, res.reservation_id, pid, pk, bpr_hash, _json(origin)))


def profile_row(db, oid):
    row = db.execute("""
        SELECT p.publication_id,p.phase,p.content_hash,p.object_pk,b.graph_pk,b.reservation_id,
               b.bpr_number,b.bpr_hash,b.generator_json,g.object_number,g.object_type,
               n.object_pk,n.graph_pk,n.network_hash
        FROM publications p JOIN bpr_profiles b USING(publication_id)
        JOIN objects g ON g.object_pk=b.graph_pk
        LEFT JOIN networks n ON n.bpr_number=b.bpr_number
        WHERE p.object_type='NET' AND p.object_number=?
    """, (oid.number,)).fetchone()
    if row is None:
        raise CorruptPackage(f"Missing generated network {oid}")
    pid, phase, digest, pk, graph_pk, rid, number, bh, origin, graph_number, kind, net_pk, ref, nh = row
    graph_id = ObjectId(ObjectType.GRAPH, graph_number)
    bpr_id = ObjectId(ObjectType.BPR, number)
    res = identifiers._by_id(db, rid)
    registered = phase == "Registered"
    graph = graph_row(db, graph_id)
    if (kind != "G" or graph[0] != graph_pk or res.object_id != bpr_id
            or res.request_key != f"generation/bpr/{pid}"
            or res.status != ("committed" if registered else "reserved")
            or digest != content_hash("network", {"topology": graph[2], "bpr": bh})
            or (registered and (net_pk, ref, nh) != (pk, graph_pk, digest))
            or (not registered and net_pk is not None)):
        raise CorruptPackage("Inconsistent BPR or network link")
    return graph_id, bpr_id, bh, decode(origin.encode()), rid, graph_pk


def insert_network(db, record, expected):
    oid = record.object_id
    graph_id, bpr_id, bh, origin, rid, graph_pk = expected
    # The coordinator already switched phase in this uncommitted transaction.
    row = db.execute("""
        SELECT p.object_pk,b.bpr_number,b.bpr_hash,b.graph_pk,b.reservation_id,b.generator_json
        FROM publications p JOIN bpr_profiles b USING(publication_id) WHERE p.reservation_id=?
    """, (record.reservation_id,)).fetchone()
    if (not row or row[1:] != (bpr_id.number, bh, graph_pk, rid, _json(origin))
            or graph_row(db, graph_id)[-1] != "available"):
        raise PublicationConflict("Profile or graph changed")
    db.execute("INSERT INTO networks VALUES (?,?,?,?)", (row[0], graph_pk, bpr_id.number, record.content_hash))
    identifiers._commit_reservation(db, rid)
    profile_row(db, oid)


def check_rows(db):
    for kind, number, phase, handler, pk in db.execute("""
        SELECT object_type,object_number,phase,handler,object_pk FROM publications
        WHERE handler LIKE 'register:gen-graph-v1:%' OR handler LIKE 'register:gen-network-v1:%'
    """):
        if handler.startswith("register:gen-graph-v1:"):
            if kind != "G":
                raise CorruptPackage("Unexpected graph publication type")
            if phase == "Registered":
                row = graph_row(db, ObjectId(ObjectType.GRAPH, number))
                metrics = decode(row[6].encode())
                if (row[0] != pk or metrics["num_nodes"] != row[4] or metrics["num_directed_edges"] != row[5]
                        or not isinstance(decode(row[7].encode()), dict)):
                    raise CorruptPackage(f"Graph {number}: inconsistent metrics")
        else:
            if kind != "NET":
                raise CorruptPackage("Unexpected network publication type")
            profile_row(db, ObjectId(ObjectType.NETWORK, number))
    for table, field, prefix in (("graphs", "object_pk", "graph"), ("bpr_profiles", "publication_id", "network"),
                                 ("networks", "object_pk", "network")):
        if db.execute(f"""
            SELECT 1 FROM {table} t LEFT JOIN publications p ON t.{field}=p.{field}
            WHERE p.handler IS NULL OR p.handler NOT LIKE ? LIMIT 1
        """, (f"register:gen-{prefix}-v1:%",)).fetchone():
            raise CorruptPackage(f"Unexpected {table} row")
