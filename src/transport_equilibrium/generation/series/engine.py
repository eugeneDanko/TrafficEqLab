"""Public series operations. Registry is authoritative, state.json a replaceable snapshot."""

import json
from collections import Counter
from dataclasses import asdict, dataclass

from ...core.identifiers import ObjectId, ObjectType as T
from ...publication_service import _owner
from ...registry.repositories import runs as sql
from .recipe import dump, digest, limit
from .work import Work, snapshot, require


@dataclass(frozen=True, slots=True)
class Audit:
    run_id: ObjectId
    requested: int
    planned: int
    duplicates: int
    statuses: dict
    failures: dict
    jobs: tuple[dict, ...]
    attempts: tuple[dict, ...]
    sample_ids: tuple[ObjectId, ...]
    unique_hashes: int

    @property
    def published(self):
        return len(self.sample_ids)

    @property
    def deficit(self):
        return self.requested - self.published

    @property
    def retries(self):
        return sum(a["attempt"] > 1 for a in self.attempts)


def _run(value):
    return ObjectId.parse(str(value), expected_type=T.RUN)


class SeriesAPI:
    __slots__ = ()

    def start(self, recipe, *, request_key: str) -> Audit:
        plan = self.preview(recipe).plan
        rid = sql.start(self.project, request_key, dump(asdict(recipe)), dump(plan), digest(plan))
        with _owner(self.project.registry.path, self.project.project_id, "series/" + str(rid)):
            work = Work(self, rid)
            return self._state(work)

    def _state(self, work):
        audit = self.audit(work.rid)
        work.area.save(
            "state",
            dict(
                run_id=str(work.rid),
                statuses=audit.statuses,
                planned=audit.planned,
                published=audit.published,
                attempts=len(audit.attempts),
                deficit=audit.deficit,
            ),
        )
        return audit

    def iter_samples(self, *, run_ids, batch_size=1000):
        """Read published metadata in one snapshot. Close promptly on early exit."""
        from .catalog import catalog

        if type(batch_size) is not int:
            raise TypeError("batch_size must be an integer")
        if not 1 <= batch_size <= 2**31 - 1:
            raise ValueError("batch_size outside SQLite fetchmany range")
        if isinstance(run_ids, (str, bytes)):
            raise TypeError("Expected an iterable of RUN identifiers")
        ids = sorted({_run(value) for value in run_ids}, key=lambda rid: rid.number)
        return catalog(self.project, ids, batch_size)

    def audit(self, run_id) -> Audit:
        rid = _run(run_id)
        recipe, plan, ready, _ = snapshot(self.project, rid)
        with sql.session(self.project) as (db, _):
            data = sql.rows(db, sql.JOBS + " WHERE j.run_number=? ORDER BY j.job_number", rid.number)
            attempts = sql.rows(
                db,
                """SELECT a.* FROM solver_attempts a JOIN solver_jobs j USING(job_number)
                               WHERE j.run_number=? ORDER BY job_number,attempt""",
                rid.number,
            )
        require(not ready or len(data) == plan["jobs"], "Queue incomplete")
        jobs, samples, unique = [], [], set()
        failures = Counter()
        for a in attempts:
            a["job_id"] = str(ObjectId(T.SOLVER_JOB, a["job_number"]))
            a["settings"] = json.loads(a["settings"])
            if a["diagnostics"]:
                a["diagnostics"] = json.loads(a["diagnostics"])
        scenarios = {n["network_hash"]: n["scenario"] for g in plan["groups"] for n in g["nets"]}
        for j in data:
            sample = None
            if j["sample_number"]:
                sample = ObjectId(T.SAMPLE, j["sample_number"])
                samples.append(sample)
                unique.add(j["sample_hash"])
            require((sample is not None) == (j["status"] == "published"), "Sample link mismatch")
            diag = json.loads(j["diagnostics"])["result"] if j["diagnostics"] else {}
            if j["status"] == "failed":
                failures[diag["reason"]] += 1
            jobs.append(
                dict(
                    **json.loads(j["factors"]),
                    scenario=scenarios[j["network_hash"]],
                    job_id=str(ObjectId(T.SOLVER_JOB, j["job_number"])),
                    status=j["status"],
                    graph_id=str(ObjectId(T.GRAPH, j["gid"])),
                    network_id=str(ObjectId(T.NETWORK, j["nid"])),
                    bpr_id=str(ObjectId(T.BPR, j["bpr_number"])),
                    demand_id=str(ObjectId(T.DEMAND, j["dem_number"])),
                    pair_id=str(ObjectId(T.DEMAND_PAIR, j["pair_number"])) if j["pair_number"] else None,
                    sample_id=str(sample) if sample else None,
                    block_id=str(ObjectId(T.SAMPLE_BLOCK, j["bid"])) if j["bid"] else None,
                    row_index=j["row_index"],
                    attempt=j["attempt"],
                    **diag,
                )
            )
        return Audit(
            rid,
            recipe.requested,
            plan["jobs"],
            plan["duplicates"],
            dict(Counter(j["status"] for j in jobs)),
            dict(failures),
            tuple(jobs),
            tuple(attempts),
            tuple(samples),
            len(unique),
        )

    def resume(self, run_id, *, max_jobs: int | None = None) -> Audit:
        from .blocks import flush

        rid = _run(run_id)
        if max_jobs is not None:
            limit(max_jobs, 100000)
        with _owner(self.project.registry.path, self.project.project_id, "series/" + str(rid)):
            work = Work(self, rid)
            jobs = work.prepare()
            for net in sorted({j["net_pk"] for j in jobs if j["status"] == "validated"}):
                flush(work, net)
            count = 0
            for job in jobs:
                if job["status"] in ("pending", "running", "solved"):
                    work.perform(job)
                    flush(work, job["net_pk"])
                    count += 1
                    if count == max_jobs:
                        break
            return self._state(work)

    def retry_failed(self, run_id, *, max_iterations: int) -> Audit:
        limit(max_iterations, 2**63 - 1)
        rid = _run(run_id)
        with _owner(self.project.registry.path, self.project.project_id, "series/" + str(rid)):
            work = Work(self, rid)
            jobs = work.prepare() if work.ready else []
            retry = [
                j
                for j in jobs
                if j["status"] == "failed"
                and j["attempt"] < work.recipe.max_attempts
                and json.loads(j["diagnostics"])["result"]["reason"] == "iteration_limit"
            ]
            if any(j["max_iterations"] >= max_iterations for j in retry):
                raise ValueError("Increase max_iterations")
            with sql.session(self.project, True) as (db, _):
                db.executemany(
                    "UPDATE solver_jobs SET status='pending',max_iterations=? WHERE job_number=?",
                    [(max_iterations, j["job_number"]) for j in retry],
                )
            return self._state(work)

    def load_sample(self, sample_id):
        from .blocks import load

        return load(self, ObjectId.parse(str(sample_id), expected_type=T.SAMPLE))
