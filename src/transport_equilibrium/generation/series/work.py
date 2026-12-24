"""Reproducible inputs and solver checkpoints outside registry transactions."""

import io
import json
from dataclasses import asdict, fields, replace
from functools import lru_cache
from hashlib import sha256

import numpy as np

from ...core.hashing import file_sha256
from ...core.identifiers import ObjectId, ObjectType as T
from ...equilibrium import solve, validate_solution
from ...equilibrium.model import Solution, SolverSettings, METHOD, VERSION, hashes
from ...registry.repositories import runs as sql
from ...storage import ArraySpec, CorruptPackage, formats
from ...storage.filesystem import atomic_write, ensure_directory
from .. import generate_bpr, generate_graph
from ..demand import demand_from_matrix
from .recipe import digest, dump, inputs, matrices, restore


def require(condition, reason):
    if not condition:
        raise CorruptPackage(reason)


def snapshot(project, rid):
    with sql.session(project) as (db, uid):
        row = sql.one(db, "SELECT * FROM generation_runs WHERE run_number=?", rid.number)
    return checked_run(row, uid)


def checked_run(row, uid):
    recipe = restore(row["recipe"])
    plan = json.loads(row["plan"])
    require(
        row["project_id"] == uid
        and digest(plan) == row["plan_hash"]
        and plan["recipe_hash"] == digest(asdict(recipe))
        and plan["schema"] == 1
        and plan["solver"] == [METHOD, VERSION],
        "Foreign or incompatible RUN",
    )
    return recipe, plan, row["ready"], uid


class Work:
    def __init__(self, api, rid):
        self.api = api
        self.project = api.project
        self.rid = rid
        self.recipe, self.plan, self.ready, uid = snapshot(api.project, rid)
        self.area = api.project.storage.workspace("generation", str(rid))
        self.network = lru_cache(maxsize=2)(self._network)
        for name, value in (
            ("request", dict(project_id=uid, run_id=str(rid), recipe=json.loads(dump(asdict(self.recipe))))),
            ("plan", self.plan),
        ):
            try:
                existing = self.area.load(name)
            except FileNotFoundError:
                self.area.save(name, value)
                existing = self.area.load(name)
            require(digest(existing) == digest(value), f"Invalid RUN {name}")

    def _network(self, nid):
        return self.api.load_network(ObjectId(T.NETWORK, nid))

    def _find(self, kind, graph_hash, network_hash=None):
        with sql.session(self.project) as (db, _):
            if kind == T.GRAPH:
                row = db.execute(
                    """SELECT object_number FROM graphs JOIN objects USING(object_pk)
                                  WHERE graph_hash=?""",
                    (graph_hash,),
                ).fetchone()
            else:
                row = db.execute(
                    """SELECT o.object_number FROM networks n JOIN objects o USING(object_pk)
                                  JOIN graphs g ON g.object_pk=n.graph_pk WHERE graph_hash=? AND network_hash=?""",
                    (graph_hash, network_hash),
                ).fetchone()
        return ObjectId(kind, row[0]) if row else None

    def _prepare(self, entry):
        group = self.recipe.graphs[entry["group"]]
        seed = self.recipe.seed
        gh = entry["graph_hash"]
        gid = self._find(T.GRAPH, gh)
        if not gid:
            graph = generate_graph(
                group.spec, seed=seed, candidate=entry["candidate"], attempt=entry["attempt"]
            )
            require(graph.graph_hash == gh, "Graph changed")
            gid = self.api.publish_graph(graph, request_key="series:graph:" + gh).object_id
        graph = self.api.load_graph(gid)
        require(graph.graph_hash == gh, "Graph mismatch")
        nets = []
        for net in entry["nets"]:
            nh = net["network_hash"]
            nid = self._find(T.NETWORK, gh, nh)
            source = net["source"]
            if isinstance(source, str):
                require(str(nid) == source, "Wrong NET")
            if not nid:
                profile = generate_bpr(
                    graph, inputs(self.recipe, self.recipe.graphs[net["group"]])[1][source], seed=seed
                )
                require(profile.network_hash == nh, "Network changed")
                nid = self.api.publish_network(
                    gid, profile, request_key=f"series:network:{gh}:{nh}"
                ).object_id
            network = self.network(nid.number)
            require(network.graph_id == gid and network.network_hash == nh, "Inconsistent NET")
            nets.append(nid)
        demands = []
        for d in entry["demands"]:
            if not d["side"]:
                pair = matrices(graph, self.recipe.demands[d["group"]], seed, d["candidate"])
            demand = pair[d["side"]]
            require(demand.demand_hash == d["demand_hash"], "Demand changed")
            address = self._matrix_address(demand.demand_hash)
            stream = io.BytesIO()
            np.save(stream, demand.matrix, allow_pickle=False)
            path = self.project.storage.resolve("data", address)
            if not path.exists():
                atomic_write(self.area.paths, "data", address, stream.getvalue(), replace=False)
            require(file_sha256(path) == sha256(stream.getvalue()).hexdigest(), "Existing DEM file differs")
            demands.append((d, address, dump(dict(**d, family=entry["family"], graph_hash=gh))))
        return gid, nets, demands

    def prepare(self):
        if not self.ready:
            ensure_directory(self.area.paths, "data", self.area.relative + "/demands")
            groups = [self._prepare(entry) for entry in self.plan["groups"]]
            with sql.session(self.project, True) as (db, _):
                sql.seed_queue(db, self.rid.number, groups, self.recipe.settings.max_iterations)
        ensure_directory(self.area.paths, "data", self.area.relative + "/solutions")
        with sql.session(self.project) as (db, _):
            jobs = sql.rows(db, sql.JOBS + " WHERE j.run_number=? ORDER BY j.job_number", self.rid.number)
        require(len(jobs) == self.plan["jobs"], "Incomplete queue")
        expected = ((g, d, n) for g in self.plan["groups"] for d in g["demands"] for n in g["nets"])
        checked = set()
        networks = {}
        pairs = {}
        for job, (g, d, n) in zip(jobs, expected, strict=True):
            require(
                job["network_hash"] == n["network_hash"]
                and job["demand_hash"] == d["demand_hash"]
                and job["factors"] == dump(dict(**d, family=g["family"], graph_hash=g["graph_hash"]))
                and bool(job["pair_number"]) == d["paired"]
                and job["side"] == d["side"]
                and (job["status"] == "published") == (job["sample_number"] is not None),
                "Queue changed",
            )
            if job["nid"] not in networks:
                net = self.network(job["nid"])
                networks[job["nid"]] = (
                    net.graph_id.number,
                    net.bpr_id.number,
                    net.network_hash,
                    net.graph.graph_hash,
                )
            require(
                networks[job["nid"]] == (job["gid"], job["bpr_number"], n["network_hash"], g["graph_hash"]),
                "Network binding mismatch",
            )
            if d["paired"]:
                address = (job["gid"], d["group"], d["candidate"])
                require(pairs.setdefault(address, job["pair_number"]) == job["pair_number"], "PAIR mismatch")
            if job["bid"] and job["bid"] not in checked:
                self.project.publications.get(ObjectId(T.SAMPLE_BLOCK, job["bid"]), verify="full")
                checked.add(job["bid"])
            if job["status"] == "published":
                require(
                    job["state"] == "validated"
                    and job["sample_number"] == job["first_number"] + job["row_index"]
                    and job["sample_hash"] == json.loads(job["diagnostics"])["result"]["sample_hash"],
                    "Published sample mismatch",
                )
            else:
                network, demand = self.inputs(job)
                if job["status"] in ("solved", "validated", "failed"):
                    self.result(job, network, demand)
        return jobs

    def _matrix_address(self, key):
        return f"{self.area.relative}/demands/{key}.npy"

    def inputs(self, job):
        net = self.network(job["nid"])
        require(
            net.network_hash == job["network_hash"]
            and net.graph_id.number == job["gid"]
            and net.graph.graph_hash == json.loads(job["factors"])["graph_hash"]
            and net.bpr_id.number == job["bpr_number"],
            "Inconsistent network",
        )
        n = len(net.graph.node_id)
        require(job["matrix"] == self._matrix_address(job["demand_hash"]), "Unexpected matrix address")
        path = self.project.storage.resolve("data", job["matrix"])
        demand = demand_from_matrix(net.graph, formats.read_npy(path, spec=ArraySpec("<f8", (n, n))))
        require(demand.demand_hash == job["demand_hash"], "DEM hash mismatch")
        return net, demand

    def _address(self, job):
        return (
            f"{self.area.relative}/solutions/{ObjectId(T.SOLVER_JOB,job['job_number'])}-{job['attempt']}.npz"
        )

    def result(self, job, net, demand):
        require(job["address"] == self._address(job), "Unexpected result address")
        path = self.project.storage.resolve("data", job["address"])
        require(file_sha256(path) == job["sha256"], "Checkpoint hash mismatch")
        settings = replace(self.recipe.settings, max_iterations=job["max_iterations"])
        require(dump(asdict(settings)) == job["settings"], "Settings changed")
        n, e = len(net.graph.node_id), len(net.graph.edge_id)
        arrays = formats.read_npz(
            path, specs={"flow": ArraySpec("<f8", (e,)), "by_source": ArraySpec("<f8", (n, e))}
        )
        diag = json.loads(job["diagnostics"])
        result = Solution(**arrays, settings=settings, **diag["result"])
        require(
            hashes(net.profile, demand, result.flow, settings)
            == (result.problem_hash, result.solution_hash, result.sample_hash, result.computation_key),
            "Solution changed",
        )
        report = validate_solution(net.graph, net.profile, demand, result)
        if job["status"] == "validated":
            require(report.ok and job["state"] == "validated", "Validation failed")
        return result, report

    def perform(self, job):
        net, demand = self.inputs(job)
        number = job["job_number"]
        settings = replace(self.recipe.settings, max_iterations=job["max_iterations"])
        params = dump(asdict(settings))
        if job["status"] == "pending":
            job.update(attempt=job["attempt"] + 1, settings=params, status="running")
            with sql.session(self.project, True) as (db, _):
                db.execute(
                    "UPDATE solver_jobs SET status='running',attempt=? WHERE job_number=?",
                    (job["attempt"], number),
                )
                db.execute(
                    "INSERT INTO solver_attempts(job_number,attempt,settings,state) VALUES (?,?,?,'running')",
                    (number, job["attempt"], params),
                )
        require(job["settings"] == params, "Attempt mismatch")
        if job["status"] == "running":
            result = solve(net.graph, net.profile, demand, settings=settings)
            data = {
                f.name: getattr(result, f.name)
                for f in fields(result)
                if f.name not in ("flow", "by_source", "settings", "validation")
            }
            stream = io.BytesIO()
            np.savez(stream, flow=result.flow, by_source=result.by_source)
            address = self._address(job)
            atomic_write(self.area.paths, "data", address, stream.getvalue(), replace=True)
            checksum = sha256(stream.getvalue()).hexdigest()
            raw = dump(dict(result=data))
            with sql.session(self.project, True) as (db, _):
                db.execute(
                    """UPDATE solver_attempts SET state='solved',diagnostics=?,address=?,sha256=?
                            WHERE job_number=? AND attempt=?""",
                    (raw, address, checksum, number, job["attempt"]),
                )
                db.execute("UPDATE solver_jobs SET status='solved' WHERE job_number=?", (number,))
            job.update(status="solved", diagnostics=raw, address=address, sha256=checksum)
        result, report = self.result(job, net, demand)
        state = "validated" if report.ok else "failed"
        diag = json.loads(job["diagnostics"])
        diag["validation"] = asdict(report)
        with sql.session(self.project, True) as (db, _):
            db.execute(
                "UPDATE solver_attempts SET state=?,diagnostics=? WHERE job_number=? AND attempt=?",
                (state, dump(diag), number, job["attempt"]),
            )
            db.execute("UPDATE solver_jobs SET status=? WHERE job_number=?", (state, number))
