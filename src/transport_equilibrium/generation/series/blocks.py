"""Bounded numeric blocks and verified random row access."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import PurePosixPath

import numpy as np

from ...core.identifiers import ObjectId, ObjectType as T
from ...equilibrium.model import SolverSettings, hashes, METHOD, VERSION
from ...publication_service import PublicationHandler, PublicationRequest
from ...registry.repositories import identifiers, runs as sql
from ...storage import ArraySpec, CorruptPackage, FileSpec, formats
from ..demand import demand_from_matrix, PATTERNS
from .recipe import dump, digest
from .work import require, snapshot

REGIMES = ("low", "medium", "high", "stress")


@dataclass(frozen=True, slots=True)
class Sample:
    sample_id: ObjectId
    run_id: ObjectId
    block_id: ObjectId
    network_id: ObjectId
    demand_id: ObjectId
    row_index: int
    sample_hash: str
    demand: np.ndarray
    equilibrium_flow: np.ndarray
    diagnostics: dict
    metadata: dict


def _row_hash(row):
    h = sha256(b"series-row-v1")
    for key, value in sorted(row.items()):
        h.update(dump([key, value.dtype.str, value.shape]).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def _attrs(net, bid, size):
    return dict(
        schema_version=1,
        network_id=str(net.network_id),
        block_id=str(bid),
        graph_id=str(net.graph_id),
        bpr_id=str(net.bpr_id),
        size=size,
        graph_topology_hash=net.graph.topology_hash,
        bpr_hash=net.profile.bpr_hash,
        network_hash=net.network_hash,
        solver_name=METHOD,
        solver_version=VERSION,
    )


def _row(j, bid, seed, demand, flow):
    f = json.loads(j["factors"])
    d = json.loads(j["diagnostics"])["result"]
    cfg = json.loads(j["settings"])
    require(
        d["method"] == METHOD and d["version"] == VERSION and d["reason"] in ("converged", "zero_demand"),
        "Unsupported solution",
    )
    meta = dict(
        graph_id=j["gid"],
        bpr_id=j["bpr_number"],
        network_id=j["nid"],
        block_id=bid.number,
        demand_id=j["dem_number"],
        demand_pair_id=j["pair_number"] or 0,
        side=j["side"],
        run_id=j["run_number"],
        job_id=j["job_number"],
        row_index=j["row_index"],
        sample_id=j["first_number"] + j["row_index"],
        sample_seed=np.uint64(seed),
        demand_regime=REGIMES.index(f["regime"]),
        demand_pattern=PATTERNS.index(f["pattern"]),
        candidate=f["candidate"],
        total_demand=float(demand.q),
        active_od_pairs=demand.metrics.active_pairs,
        max_flow_capacity_ratio=float(d["max_load"]),
    )
    for key in (
        "problem_hash",
        "solution_hash",
        "sample_hash",
        "computation_key",
        "demand_hash",
        "network_hash",
    ):
        meta[key] = np.frombuffer(bytes.fromhex(d[key] if key in d else j[key]), dtype="u1")
    solver = dict(
        solver_name=1,
        solver_version=1,
        solver_tolerance=float(cfg["relative_gap"]),
        solver_iterations=d["iterations"],
        solver_converged=1,
        solver_relative_gap=float(d["relative_gap"]),
        max_balance_residual=float(d["balance_residual"]),
        source_residual=float(d["source_residual"]),
        elapsed_seconds=d["elapsed_seconds"],
        max_iterations=cfg["max_iterations"],
    )
    row = {"demand": demand.matrix, "equilibrium_flow": flow}
    for group, values in (("metadata", meta), ("solver", solver)):
        for key, value in values.items():
            row[group + "/" + key] = np.asarray(value)
    return row


def check_attributes(actual, expected):
    require(dict(actual) == expected, "Wrong HDF5 attributes")


def _check_attrs(path, expected):
    import h5py

    with h5py.File(path, "r") as file:
        check_attributes(file.attrs, expected)


def _block_hash(jobs):
    return digest(
        [
            "generation-block",
            1,
            [[j["job_number"], json.loads(j["diagnostics"])["result"]["sample_hash"]] for j in jobs],
        ]
    )


def _register(db, record, jobs, checks):
    pk = sql.one(db, "SELECT object_pk FROM objects WHERE reservation_id=?", record.reservation_id)[
        "object_pk"
    ]
    pid = jobs[0]["plan_id"]
    plan = sql.one(db, "SELECT * FROM block_plans WHERE plan_id=?", pid)
    res = identifiers._by_id(db, plan["reservation_id"])
    require(
        res.object_type == T.SAMPLE
        and res.count == len(jobs) == plan["size"]
        and res.status == "reserved"
        and res.first_number == jobs[0]["first_number"],
        "Bad SMP reservation",
    )
    db.execute("INSERT INTO sample_blocks VALUES (?,?,1)", (pk, pid))
    for i, j in enumerate(jobs):
        sample = json.loads(j["diagnostics"])["result"]["sample_hash"]
        db.execute(
            "INSERT INTO samples VALUES (?,?,?,?,?,?,?)",
            (res.first_number + i, pk, pid, i, j["job_number"], sample, checks[i]),
        )
    changed = db.execute(
        "UPDATE solver_jobs SET status='published' WHERE plan_id=? AND status='validated'", (pid,)
    )
    require(changed.rowcount == len(jobs), "Block changed")
    identifiers._commit_reservation(db, res.reservation_id)


def _publish(work, pid):
    project = work.project
    with sql.session(project) as (db, _):
        jobs = sql.rows(db, sql.JOBS + " WHERE j.plan_id=? ORDER BY j.row_index", pid)
    first = jobs[0]
    net = work.network(first["nid"])
    local = first["local_number"]
    name = f"block_{local:04d}.h5"
    key = f"series:block:{work.rid}:{pid}"
    request = PublicationRequest(
        project.project_id,
        key,
        T.SAMPLE_BLOCK,
        _block_hash(jobs),
        network_id=str(net.network_id),
        block_number=local,
        run_id=str(work.rid),
    )
    arrays, attrs, checks = {}, {}, []

    def reserve(db, op):
        res = sql.reserve(db, T.SAMPLE, key + ":samples", len(jobs))
        pub = sql.one(db, "SELECT publication_id FROM publications WHERE reservation_id=?", op.reservation_id)
        changed = db.execute(
            """UPDATE block_plans SET reservation_id=?,publication_id=?
                             WHERE plan_id=? AND reservation_id IS NULL""",
            (res.reservation_id, pub["publication_id"], pid),
        )
        require(changed.rowcount == 1, "Already reserved")

    def build(bid):
        if arrays:
            return
        with sql.session(project) as (db, _):
            plan = sql.one(
                db,
                "SELECT * FROM block_plans JOIN id_reservations USING(reservation_id) WHERE plan_id=?",
                pid,
            )
        require(plan["size"] == len(jobs) and plan["status"] == "reserved", "Block size or status")
        attrs.update(_attrs(net, bid, len(jobs)))
        for i, j in enumerate(jobs):
            require(
                j["row_index"] == i and j["status"] == "validated" and j["nid"] == first["nid"],
                "Block membership",
            )
            j["first_number"] = plan["first_number"]
            _, demand = work.inputs(j)
            result, _ = work.result(j, net, demand)
            row = _row(j, bid, work.recipe.seed, demand, result.flow)
            checks.append(_row_hash(row))
            for field, value in row.items():
                if i == 0:
                    arrays[field] = np.empty((len(jobs), *value.shape), dtype=value.dtype)
                arrays[field][i] = value

    def spec():
        return FileSpec(
            "samples", tuple(attrs), {k: ArraySpec(v.dtype.str, v.shape) for k, v in arrays.items()}
        )

    def writer(stage):
        build(ObjectId.parse(stage.object_id, expected_type=T.SAMPLE_BLOCK))
        stage.write(name, arrays, attrs=attrs)
        return {name: spec()}

    def check(path, manifest):
        require(manifest.files[0].spec == spec() and manifest.files[0].path == name, "Wrong block schema")
        _check_attrs(path, attrs)
        actual = formats.read_hdf5(path, specs=dict(spec().arrays), required=tuple(attrs))
        require(
            actual.keys() == arrays.keys()
            and all(_row_hash({k: v[i] for k, v in actual.items()}) == h for i, h in enumerate(checks)),
            "Wrong block data",
        )

    def before(op):
        build(op.object_id)
        check(work.api._file(op)(name), op.manifest)

    def register(db, record, manifest):
        _register(db, record, jobs, checks)

    handler = PublicationHandler(
        "series-block-v1", lambda stage, m: check(stage.file(name), m), register, reserve, before
    )
    project.publications.publish(request, writer=writer, validator=handler)


def flush(work, net_pk):
    while True:
        with sql.session(work.project, True) as (db, _):
            pid = sql.plan_block(db, work.rid.number, net_pk, work.recipe.block_size)
        if pid is None:
            return
        _publish(work, pid)


def load(api, sid):
    project = api.project
    with sql.session(project) as (db, _):
        j = sql.one(db, sql.JOBS + " WHERE s.sample_number=?", sid.number)
        siblings = sql.rows(
            db,
            """SELECT j.job_number,a.diagnostics FROM solver_jobs j
                            JOIN solver_attempts a USING(job_number,attempt) WHERE plan_id=? ORDER BY row_index""",
            j["plan_id"],
        )
        plan = sql.one(
            db,
            """SELECT r.status,r.object_type,r.last_number,u.object_number,u.run_id
                        FROM block_plans p JOIN id_reservations r USING(reservation_id)
                        JOIN publications u USING(publication_id) WHERE p.plan_id=?""",
            j["plan_id"],
        )
    rid = ObjectId(T.RUN, j["run_number"])
    recipe, _, _, _ = snapshot(project, rid)
    bid = ObjectId(T.SAMPLE_BLOCK, j["bid"])
    net = api.load_network(ObjectId(T.NETWORK, j["nid"]))
    index = j["row_index"]
    require(
        j["status"] == "published"
        and j["state"] == "validated"
        and plan["status"] == "committed"
        and plan["object_type"] == "SMP"
        and plan["object_number"] == bid.number
        and plan["run_id"] == str(rid)
        and j["first_number"] + index == sid.number <= plan["last_number"]
        and len(siblings) == j["size"]
        and net.graph_id.number == j["gid"]
        and net.bpr_id.number == j["bpr_number"]
        and net.network_hash == j["network_hash"],
        "Invalid SMP references",
    )
    obj = project.publications.get(bid, verify="quick")
    require(obj.content_hash == _block_hash(siblings), "Incorrect block membership")
    manifest = project.storage.read_manifest(obj.root, obj.address, expected_sha256=obj.manifest_sha256)
    (entry,) = manifest.files
    require(
        manifest.schema_version == 1
        and entry.path == f"block_{j['local_number']:04d}.h5"
        and entry.spec.role == "samples",
        "Invalid block version or address",
    )
    path = project.storage.resolve(obj.root, str(PurePosixPath(obj.address).parent / entry.path))
    _check_attrs(path, _attrs(net, bid, j["size"]))
    row = formats.read_hdf5_row(path, index, specs=dict(entry.spec.arrays), required=entry.spec.required)
    return checked_sample(j, sid, rid, bid, net, recipe, row)


class InvalidSample(CorruptPackage):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def checked_sample(j, sid, rid, bid, net, recipe, row):
    index = j["row_index"]
    if _row_hash(row) != j["row_hash"]:
        raise InvalidSample("ROW_HASH_MISMATCH", "Invalid row hash")
    try:
        demand = demand_from_matrix(net.graph, row["demand"])
    except ValueError as exc:
        raise InvalidSample("DEMAND_INVALID", "Invalid demand matrix") from exc
    flow = row["equilibrium_flow"]
    settings = SolverSettings(**json.loads(j["settings"]))
    d = json.loads(j["diagnostics"])["result"]
    if (settings.max_iterations != j["max_iterations"]
            or settings != replace(recipe.settings, max_iterations=j["max_iterations"])):
        raise InvalidSample("SOLVER_METADATA_INVALID", "Inconsistent solver settings")
    if flow.shape != (len(net.graph.edge_id),) or not np.isfinite(flow).all() or not (flow >= 0).all():
        raise InvalidSample("FLOW_INVALID", "Invalid sample content")
    if demand.demand_hash != j["demand_hash"]:
        raise InvalidSample("DEMAND_INVALID", "Invalid sample content")
    if d["sample_hash"] != j["sample_hash"]:
        raise InvalidSample("SAMPLE_HASH_MISMATCH", "Invalid sample content")
    calculated = hashes(net.profile, demand, flow, settings)
    keys = ("problem_hash", "solution_hash", "sample_hash", "computation_key")
    for key, actual in zip(keys, calculated, strict=True):
        if actual != d[key]:
            code = key.upper() + "_MISMATCH" if key != "computation_key" else "SAMPLE_INVALID"
            raise InvalidSample(code, "Invalid sample content")
    expected = _row(j, bid, recipe.seed, demand, flow)
    if _row_hash(expected) != j["row_hash"]:
        solver = any(not np.array_equal(expected[k], row[k]) for k in expected if k.startswith("solver/"))
        raise InvalidSample("SOLVER_METADATA_INVALID" if solver else "SAMPLE_INVALID", "Invalid sample content")
    return Sample(
        sid,
        rid,
        bid,
        net.network_id,
        ObjectId(T.DEMAND, j["dem_number"]),
        index,
        j["sample_hash"],
        demand.matrix,
        flow,
        d,
        json.loads(j["factors"]),
    )
