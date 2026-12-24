"""Logical checks over the authenticated selection, with no transport reads."""

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass

from ..core.exceptions import IdentifierError, ProjectPathError
from ..core.identifiers import ObjectId, ObjectType as T
from ..generation.series import catalog
from ..generation.series.recipe import digest
from ..registry.exceptions import RegistryIntegrityError, ReservationNotFoundError, ObjectNotFoundError
from ..registry.repositories import datasets as sql, runs
from ..storage import CorruptPackage
from . import validation
from .selection import collect
from .statistics import summarize

BAD_LINK = (CorruptPackage, RegistryIntegrityError, ReservationNotFoundError, ObjectNotFoundError,
            ValueError, IdentifierError, ProjectPathError)


@dataclass(frozen=True, slots=True)
class PhysicalPosition:
    index: int
    sample_hash: str
    record: catalog.SampleRecord
    nodes: int
    edges: int


@dataclass(frozen=True, slots=True)
class PhysicalPlan:
    positions: list[PhysicalPosition]
    evidence: validation.Evidence


def _members(db, report, pk, ids):
    missing = set()
    with closing(sql.member_numbers(db, pk)) as numbers:
        actual = next(numbers, None)
        for sid in ids:
            while actual is not None and actual < sid.number:
                report.add("membership", "UNEXPECTED_MEMBER", "Unexpected registry member", ObjectId(T.SAMPLE, actual))
                actual = next(numbers, None)
            if actual == sid.number:
                actual = next(numbers, None)
            else:
                missing.add(sid)
                report.add("membership", "MISSING_MEMBER", "Expected registry member missing", sid)
        while actual is not None:
            report.add("membership", "UNEXPECTED_MEMBER", "Unexpected registry member", ObjectId(T.SAMPLE, actual))
            actual = next(numbers, None)
    report.passed("membership")
    return missing


def _availability(row):
    for kind, field, domain in ((T.RUN, "run_number", "run"), (T.DEMAND, "dem_number", "demand"),
                                (T.DEMAND_PAIR, "pair_number", "pair"), (T.BPR, "bpr_number", "bpr")):
        if row[field] is not None and row[domain] is None:
            yield ObjectId(kind, row[field]), "DEPENDENCY_MISSING"
    if row["run"] is not None and row["run_reservation"] is None:
        yield ObjectId(T.RUN, row["run"]), "DEPENDENCY_MISMATCH"
    for kind, key, domain in ((T.GRAPH, "g", "graph"), (T.NETWORK, "n", "network"),
                              (T.SAMPLE_BLOCK, "b", "block")):
        number = row[key + "id"]
        if number is None:
            continue
        oid = ObjectId(kind, number)
        if row[domain] is None or row[key+"s"] is None or row[key+"phase"] is None:
            yield oid, "DEPENDENCY_MISSING"
        elif row[key+"s"] != "available" or row[key+"phase"] != "Registered":
            yield oid, "DEPENDENCY_UNAVAILABLE"


def _catalog(db, uid, report, preview):
    links = sql.audit_links(db, preview.sample_ids)
    affected = defaultdict(int)
    examples = defaultdict(list)
    by_run = defaultdict(dict)
    broken_blocks = set()
    for sid, expected in zip(preview.sample_ids, preview.sample_hashes, strict=True):
        row = links.get(sid.number)
        if row is None:
            report.add("dependencies", "DEPENDENCY_MISSING", "Sample missing", sid)
            continue
        unavailable = list(_availability(row))
        for oid, code in unavailable:
            affected[oid, code] += 1
            if affected[oid, code] <= 20:
                examples[oid, code].append(sid)
        bad_hash = row["sample_hash"] != expected
        if bad_hash:
            report.add("dependencies", "SAMPLE_HASH_MISMATCH", "Sample hash differs from index", sid,
                       expected=expected, actual=row["sample_hash"], row_index=row["row_index"])
        invalid = (row["job"] is None or row["status"] != "published" or row["position"] != row["row_index"]
                   or row["job_plan"] != row["plan_id"] or row["block_plan"] not in (None, row["plan_id"])
                   or (not unavailable and any(row[k] is None for k in ("gid", "nid", "bid"))))
        if invalid:
            report.add("dependencies", "ROW_REFERENCE_INVALID", "Invalid JOB or block position", sid,
                       row_index=row["row_index"])
        if invalid or bad_hash or unavailable:
            broken_blocks.add(row["plan_id"])
            continue
        by_run[ObjectId(T.RUN, row["run_number"])][row["job"]] = sid

    for (oid, code), count in affected.items():
        report.add("dependencies", code, "Missing, invalid or unavailable registry dependency", oid,
                   affected_count=count, sample_examples=examples[oid, code])

    rows = {}
    for rid, wanted in by_run.items():
        try:
            context = catalog.run_context(db, str(uid), rid)
        except BAD_LINK:
            report.add("dependencies", "DEPENDENCY_MISMATCH", "Invalid RUN plan", rid,
                       affected_count=len(wanted), sample_examples=tuple(wanted.values())[:20])
            continue
        pending = set(wanted)
        with closing(runs.catalog_rows(db, rid.number, 1000, wanted)) as cursor:
            for raw in cursor:
                job = raw["job_number"]
                pending.remove(job)
                sid = wanted[job]
                try:
                    record, n, e = catalog.checked_record(rid, context, raw)
                    if record.sample_id != sid:
                        raise CorruptPackage("Sample binding")
                except BAD_LINK:
                    report.add("dependencies", "ROW_REFERENCE_INVALID", "Invalid catalogue references", sid,
                               row_index=links[sid.number]["row_index"])
                    broken_blocks.add(links[sid.number]["plan_id"])
                    continue
                rows[sid] = record, n, e
        for job in sorted(pending):
            report.add("dependencies", "ROW_REFERENCE_INVALID", "Missing published JOB", wanted[job])
    return rows, broken_blocks


def _dependencies(db, uid, report, rows, broken_blocks, excluded):
    dependencies = {}
    jobs = sql.selected_jobs(db, (r for r, _, _ in rows.values()))
    groups = defaultdict(list)
    for sid in sorted(rows, key=lambda x: x.number):
        r = rows[sid][0]
        for oid in (r.graph_id, r.network_id, r.block_id):
            groups[oid].append(sid)
    for oid, ids in groups.items():
        try:
            op, index = sql.dependency(db, uid, oid)
            if not (op.request.schema_version == op.request.hash_protocol_version == op.request.content_version == 1):
                raise CorruptPackage("Dependency version")
            if oid.object_type is T.SAMPLE_BLOCK:
                first = None
                for sid in ids:
                    r = rows[sid][0]
                    j = jobs.get(sid.number)
                    try:
                        if j is None:
                            raise CorruptPackage("Missing job")
                        validation.check_job(sid, r, j)
                        validation.check_block(sid, r, j, op, index)
                    except BAD_LINK:
                        report.add("dependencies", "ROW_REFERENCE_INVALID", "Invalid block binding", sid,
                                   row_index=r.row_index)
                        excluded.add(sid)
                        broken_blocks.add(index["plan_id"])
                    else:
                        first = j
                if first is not None and index["plan_id"] not in broken_blocks:
                    members = sql.block_members(db, first)
                    if op.request.content_hash != digest(["generation-block", 1, members]):
                        raise CorruptPackage("Block hash")
            if report.level == "full":
                dependencies[oid] = op, index
        except BAD_LINK:
            excluded.update(ids)
            report.add("dependencies", "DEPENDENCY_MISMATCH", "Inconsistent registry dependency", oid,
                       affected_count=len(ids), sample_examples=ids[:20])
    report.passed("dependencies")
    return jobs, dependencies


def logical(db, report, pk, preview):
    excluded_ids = _members(db, report, pk, preview.sample_ids)
    rows, broken = _catalog(db, preview.project_id, report, preview)
    jobs, dependencies = _dependencies(db, preview.project_id, report, rows, broken, excluded_ids)
    spec = preview.spec
    allowed = set(spec.run_ids or ())
    total, excluded, chosen = collect(spec, rows.values())
    chosen = list(chosen)
    if (any(excluded.values()) or len(chosen) != total
            or (allowed and any(r.run_id not in allowed for r, _, _ in rows.values()))):
        report.add("statistics", "SELECTION_MISMATCH", "Source, filters or deduplication changed")
    elif total == len(preview.sample_ids):
        try:
            stats = summarize(chosen)
        except CorruptPackage:
            stats = None
        if stats != preview.statistics:
            report.add("statistics", "STATISTICS_MISMATCH", "Selected sample aggregates changed")
        report.passed("statistics")
    if report.level != "full":
        return None

    # Only authenticated index positions may enter the physical traversal.
    positions, recipes = [], {}
    records = {}
    for i, sid in enumerate(preview.sample_ids):
        if sid in excluded_ids or sid not in rows:
            continue
        r, n, e = rows[sid]
        if allowed and r.run_id not in allowed:
            continue
        if r.run_id not in recipes:
            recipes[r.run_id] = sql.run_metadata(db, r.run_id)
        records[sid] = r
        positions.append(PhysicalPosition(i, preview.sample_hashes[i], r, n, e))
    return PhysicalPlan(positions, validation.Evidence(records, jobs, recipes, dependencies))
