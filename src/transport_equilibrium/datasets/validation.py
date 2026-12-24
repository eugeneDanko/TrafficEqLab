"""Selected metadata and physical dependencies. Never re-run historical selection."""

from contextlib import closing
from dataclasses import dataclass

from ..generation.series import verification
from ..generation.series.catalog import candidates
from ..generation.series.recipe import digest
from ..generation.series.work import require
from ..registry.repositories import datasets as sql
from ..storage import CorruptPackage
from .selection import collect
from .statistics import summarize


@dataclass(frozen=True)
class Evidence:
    records: dict
    jobs: dict
    runs: dict
    dependencies: dict


def _records(db, preview):
    spec = preview.spec
    allowed = set(spec.run_ids or ())
    expected = dict(zip(preview.sample_ids, preview.sample_hashes, strict=True))
    records = {}

    def checked(rows):
        for r, n, e in rows:
            require(r.sample_id not in records and expected.get(r.sample_id) == r.sample_hash,
                    f"Missing, duplicate or wrong sample hash: {r.sample_id}")
            require(not allowed or r.run_id in allowed, f"Foreign RUN {r.run_id} for {r.sample_id}")
            records[r.sample_id] = r
            yield r, n, e

    with closing(candidates(db, str(preview.project_id), None, preview.sample_ids, 1000)) as rows:
        count, excluded, representatives = collect(spec, checked(rows))
    require(records.keys() == expected.keys() and count == len(expected), "Incomplete selected SMP set")
    require(not any(excluded.values()), f"Selected SMP violate filters: {excluded}")
    require(len(representatives) == count, "Prohibited duplicate selected SMP")
    require(summarize(list(representatives)) == preview.statistics, "Selected SMP statistics changed")
    return records


def metadata(db, preview):
    records = _records(db, preview)
    return evidence_for(db, preview.project_id, records)


def check_job(sid, r, j):
    require(j["job_number"] == r.job_id.number and j["row_index"] == r.row_index
            and j["sample_hash"] == r.sample_hash and j["first_number"] + r.row_index == sid.number
            and j["run_number"] == r.run_id.number and j["bid"] == r.block_id.number
            and j["nid"] == r.network_id.number and j["gid"] == r.graph_id.number
            and j["bpr_number"] == r.bpr_id.number and j["dem_number"] == r.demand_id.number,
            f"Invalid selected JOB for {sid}")


def check_block(sid, r, j, op, index):
    require(op.handler == "register:series-block-v1:reserve:check"
            and op.request.network_id == str(r.network_id)
            and op.request.block_number == j["local_number"]
            and op.request.run_id == str(r.run_id)
            and index["plan_id"] == j["plan_id"]
            and index["first_number"] == j["first_number"]
            and index["last_number"] - index["first_number"] + 1 == j["size"]
            and 0 <= r.row_index < j["size"],
            f"Block binding or hash mismatch for {sid}, {r.network_id}, {r.block_id}, row_index={r.row_index}")


def evidence_for(db, project_id, records, *, whole_blocks=True):
    jobs = sql.selected_jobs(db, records.values())
    require(jobs.keys() == {i.number for i in records}, "Selected JOB mapping changed")
    runs, dependencies = {}, {}
    for sid, r in records.items():
        j = jobs[sid.number]
        check_job(sid, r, j)
        if r.run_id not in runs:
            runs[r.run_id] = sql.run_metadata(db, r.run_id)
        for oid in (r.graph_id, r.network_id, r.block_id):
            if oid not in dependencies:
                with verification.checking(oid):
                    op, index = sql.dependency(db, project_id, oid)
                    require(op.request.schema_version == op.request.hash_protocol_version
                            == op.request.content_version == 1, "Unsupported dependency version")
                    if oid == r.block_id:
                        if whole_blocks:
                            members = sql.block_members(db, j)
                            require(op.request.content_hash == digest(["generation-block", 1, members]),
                                    "Block hash mismatch")
                    dependencies[oid] = (op, index)
        # Bind every row, including later members of an already checked BLK.
        op, index = dependencies[r.block_id]
        check_block(sid, r, j, op, index)
    return Evidence(records, jobs, runs, dependencies)


def sources(project, preview, previous=None):
    with sql.session(project) as (db, _, info):
        require(info.project_id == preview.project_id, "Foreign project")
        evidence = metadata(db, preview)
    if previous is not None and evidence != previous:
        raise CorruptPackage("Source metadata changed since initial validation")
    verification.verify(project, evidence)
    return evidence
