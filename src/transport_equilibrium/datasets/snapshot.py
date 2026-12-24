"""Dataset v1 invariants shared by previews, files and recovery plans."""

import math
import re
from dataclasses import dataclass, fields, replace
from uuid import UUID

from ..core.hashing import canonical_bytes
from ..core.identifiers import ObjectId, ObjectType as T
from ..registry.repositories.publications import Operation, PublicationRequest
from ..registry.schema import _timestamp
from ..storage.formats.json import decode
from ..storage.manifest import NAME, digest
from .hashes import fingerprints
from .records import DatasetPreview, DatasetStatistics, QuotaSummary, _plain
from .specification import CATEGORIES, DatasetSpec, SampleFilter

HANDLER = "register:dataset-v1:reserve:check"
REAL = ("q_min", "q_max", "max_relative_gap", "max_load_min", "max_load_max")
DISTRIBUTIONS = dict(family="families", scenario="scenarios", pattern="patterns", regime="regimes")
RANGES = ("nodes_range", "edges_range", "q_range", "relative_gap_range", "max_load_range")
REPORT = ("repeated_input_count", "source_count", "filtered_count", "excluded", "unique_count",
          "duplicate_count", "requested_count", "selected_count", "deficit", "quotas",
          "can_publish", "reasons")
HEADER = ("schema_version", "hash_protocol_version", "content_version", "project_id", "dataset_id",
          "created_at", "name", "description", "selection_spec", "sample_count",
          "specification_hash", "membership_hash", "dataset_hash", "publication_hash")


@dataclass(frozen=True, slots=True)
class DatasetSnapshot:
    preview: DatasetPreview
    specification_hash: str
    membership_hash: str
    dataset_hash: str
    publication_hash: str


def check(ok, field):
    if not ok:
        raise ValueError(f"Invalid dataset {field}")


def integer(value, field, minimum=0):
    check(type(value) is int and minimum <= value < 2**63, field)
    return value


def _real(x):
    check(type(x) in (float, int), "real number")
    try:
        value = float(x)
    except OverflowError as exc:
        raise ValueError("Dataset float overflow") from exc
    check(math.isfinite(value) and value >= 0 and value == x, "finite, exact real")
    return value or 0.0


def _keys(data, names):
    check(type(data) is dict and data.keys() == set(names), f"fields {names}")


def selection_spec(spec):
    data = _plain(spec)
    for k in ("name", "description", "repeated_input_count"):
        del data[k]
    data["selection_version"] = 1
    if spec.seed is not None:
        data["seed"] = str(spec.seed)
    return data


def _spec(name, description, selection, repeats):
    check(type(selection) is dict, "selection_spec")
    args = selection.copy()
    check(integer(args.pop("selection_version", None), "selection_version") == 1, "selection_version")
    seed = args.get("seed")
    if seed is not None:
        check(type(seed) is str and re.fullmatch(r"0|[1-9][0-9]{0,19}", seed), "seed")
        args["seed"] = int(seed)
    filters = args.pop("filters", None)
    check(type(filters) is dict, "filters")
    spec = DatasetSpec(name=name, description=description, filters=SampleFilter(**filters), **args)
    check(canonical_bytes(selection_spec(spec)) == canonical_bytes(selection), "noncanonical selection")
    check("\0" not in name, "name")
    # Normalized sources cannot reconstruct the historical multiplicity.
    object.__setattr__(spec, "repeated_input_count", integer(repeats, "repeated_input_count"))
    return spec


class SelectionMismatch(ValueError):
    """The selected statistics contradict explicit constraints."""


def _selection_check(ok, field):
    if not ok:
        raise SelectionMismatch(f"Invalid dataset {field}")


def _statistics(stats, spec, hashes):
    k = len(hashes)
    check(type(stats) is DatasetStatistics and integer(stats.sample_count, "sample_count") == k, "statistics")
    for f in fields(stats):
        if f.name.startswith("unique_"):
            check(integer(getattr(stats, f.name), f.name, 1) <= k, f.name)
    check(stats.unique_samples == len(set(hashes)), "unique_samples")
    check(stats.unique_topologies <= stats.unique_graphs
          and stats.unique_topologies <= stats.unique_networks <= stats.unique_problems
          and stats.unique_demands <= stats.unique_problems <= stats.unique_samples, "unique counts")
    if spec.deduplication == "problem_hash":
        _selection_check(stats.unique_problems == k, "unique_problems")
    if spec.deduplication in ("problem_hash", "sample_hash"):
        _selection_check(stats.unique_samples == k, "duplicate sample hash")
    for key, name in DISTRIBUTIONS.items():
        counts = getattr(stats, name)
        allowed = getattr(spec.filters, name) or CATEGORIES[key]
        _selection_check(set(counts) <= set(allowed), name)
        check(sum(integer(v, name, 1) for v in counts.values()) == k, name)
    for key in ("complete_pairs", "incomplete_pairs", "singletons", "overloaded_count"):
        integer(getattr(stats, key), key)
    check(2*stats.complete_pairs + stats.incomplete_pairs + stats.singletons == k, "pairs")
    f = spec.filters
    if f.paired is not None:
        _selection_check(stats.singletons == (0 if f.paired else k), "paired")
    if f.side is not None:
        _selection_check(stats.incomplete_pairs == k, "side")
    ranges = {}
    for key in RANGES:
        pair = getattr(stats, key)
        check(type(pair) is tuple and len(pair) == 2, key)
        if key in RANGES[:2]:
            lo, hi = (integer(x, key, 2) for x in pair)
            if key == "edges_range":
                check(lo % 2 == hi % 2 == 0, key)
        else:
            lo, hi = map(_real, pair)
        check(lo <= hi and (k > 1 or lo == hi), key)
        ranges[key] = (lo, hi)
    for n, e in zip(ranges["nodes_range"], ranges["edges_range"]):
        check(2*(n-1) <= e <= n*(n-1), "graph sizes")
    for key in ("nodes", "edges", "q", "max_load"):
        lo, hi = ranges[key + "_range"]
        lower, upper = getattr(f, key + "_min"), getattr(f, key + "_max")
        for value, bound, is_min in ((lo, lower, True), (hi, upper, False)):
            if bound is None:
                continue
            if key == "q" and math.isclose(value, bound, rel_tol=1e-12, abs_tol=1e-9):
                continue
            _selection_check(value >= bound if is_min else value <= bound, key)
    _selection_check(f.max_relative_gap is None or ranges["relative_gap_range"][1] <= f.max_relative_gap, "gap")
    lo, hi = ranges["max_load_range"]
    _selection_check((f.max_load_min_inclusive or f.max_load_min != lo)
          and (f.max_load_max_inclusive or f.max_load_max != hi), "max_load")
    check(0 <= stats.overloaded_count <= k and (lo > 1) == (stats.overloaded_count == k)
          and (hi > 1) == (stats.overloaded_count > 0), "overloaded_count")
    return replace(stats, **ranges)


def _report(p, k):
    s = p.spec
    for name in REPORT:
        if name not in ("excluded", "quotas", "can_publish", "reasons"):
            integer(getattr(p, name), name)
    check(p.can_publish is True and p.reasons == () and p.deficit == 0
          and k == p.selected_count == p.requested_count and k <= p.unique_count, "publishability")
    check(p.repeated_input_count == s.repeated_input_count, "repeated_input_count")
    check(set(p.excluded) == {"network", "bpr", "od", "pairing", "solution"}, "excluded")
    check(p.source_count == p.filtered_count + sum(integer(x, "excluded") for x in p.excluded.values())
          and p.filtered_count == p.unique_count + p.duplicate_count, "counts")
    if s.sample_ids:
        check(p.source_count == len(s.sample_ids) and set(p.sample_ids) <= set(s.sample_ids), "sources")
    if s.deduplication == "sample_id":
        check(p.duplicate_count == 0, "duplicate_count")
    if s.selection == "all":
        check(k == p.unique_count, "all")
    if s.selection == "random":
        check(k == s.size, "size")
    check(set(p.quotas) == set(s.quotas or {}), "quota keys")
    if s.selection == "stratified":
        check(getattr(p.statistics, DISTRIBUTIONS[s.stratify_by]) == s.quotas, "quota frequencies")
        for key, q in p.quotas.items():
            check(type(q) is QuotaSummary, "quota")
            for f in fields(q):
                integer(getattr(q, f.name), f.name)
            check(s.quotas[key] == q.selected == q.requested <= q.available and q.deficit == 0, "quota")
        check(sum(q.available for q in p.quotas.values()) <= p.unique_count, "available")
    return {key: _plain(getattr(p, key)) for key in REPORT}


def make_snapshot(preview, *, project_id):
    p = preview
    check(type(p) is DatasetPreview and type(p.spec) is DatasetSpec
          and type(p.spec.filters) is SampleFilter, "preview")
    check(type(project_id) is UUID and project_id.version == 4 and p.project_id == project_id, "project")
    check(integer(p.selection_version, "selection_version") == 1, "selection_version")
    check(type(p.sample_ids) is tuple and type(p.sample_hashes) is tuple
          and len(p.sample_ids) == len(p.sample_hashes) > 0, "members")
    last = 0
    for oid, h in zip(p.sample_ids, p.sample_hashes):
        check(type(oid) is ObjectId and oid.object_type is T.SAMPLE and oid.number > last, "sample order")
        last = oid.number
        digest(h)
    f = p.spec.filters
    normalized = {key: _real(getattr(f, key)) for key in REAL if getattr(f, key) is not None}
    spec = p.spec
    selection = selection_spec(spec)
    selection["filters"].update(normalized)
    spec = _spec(spec.name, spec.description, selection, spec.repeated_input_count)
    p = replace(p, spec=spec, statistics=_statistics(p.statistics, spec, p.sample_hashes))
    report = _report(p, len(p.sample_ids))
    return DatasetSnapshot(p, *fingerprints(project_id, spec, selection, p.sample_ids, p.sample_hashes,
                                            report, p.statistics.to_dict()))


def binding(op):
    check(type(op) is Operation and type(op.request) is PublicationRequest, "operation")
    r = op.request
    check(r.object_type is T.DATASET and op.object_id.object_type is T.DATASET
          and op.handler == HANDLER and r.run_id is None and r.job_id is None, "DS operation")
    for v in (r.schema_version, r.hash_protocol_version, r.content_version):
        check(integer(v, "version") == 1, "version")
    _timestamp(op.created_at)
    location = ("data", f"datasets/{op.object_id}/{NAME}")
    check(r.destination(op.object_id) == location, "destination")
    for item in (op.prepared, op.manifest):
        if item is not None:
            check((item.root, item.address) == location and item.object_id == str(op.object_id), "path")
    if op.manifest is not None:
        check(op.manifest.project_id == str(r.project_id) and op.manifest.schema_version == 1, "manifest")
    return location


def documents(snap, op):
    binding(op)
    p = snap.preview
    check(p.project_id == op.request.project_id and snap.publication_hash == op.request.content_hash,
          "operation hash or UUID")
    header = dict(schema_version=1, hash_protocol_version=1, content_version=1,
                  project_id=str(p.project_id), dataset_id=str(op.object_id), created_at=op.created_at,
                  name=p.spec.name, description=p.spec.description, selection_spec=selection_spec(p.spec),
                  sample_count=len(p.sample_ids), specification_hash=snap.specification_hash,
                  membership_hash=snap.membership_hash, dataset_hash=snap.dataset_hash,
                  publication_hash=snap.publication_hash)
    statistics = dict(report=_report(p, len(p.sample_ids)), statistics=p.statistics.to_dict())
    return canonical_bytes(header), canonical_bytes(statistics)


def checked_documents(snap, op):
    checked = make_snapshot(snap.preview, project_id=op.request.project_id)
    check(checked == snap, "snapshot fingerprints")
    return documents(checked, op)


def header_count(data, op):
    binding(op)
    header = decode(data)
    _keys(header, HEADER)
    check(header["project_id"] == str(op.request.project_id) and header["dataset_id"] == str(op.object_id)
          and header["created_at"] == op.created_at and header["publication_hash"] == op.request.content_hash,
          "header binding")
    return integer(header["sample_count"], "sample_count", 1)


def decoded_preview(spec_bytes, stats_bytes, ids, hashes, op):
    check(header_count(spec_bytes, op) == len(ids), "member count")
    header, data = decode(spec_bytes), decode(stats_bytes)
    _keys(data, ("report", "statistics"))
    report, stats = data["report"], data["statistics"]
    _keys(report, REPORT)
    _keys(stats, (f.name for f in fields(DatasetStatistics)))
    spec = _spec(header["name"], header["description"], header["selection_spec"],
                 report["repeated_input_count"])
    for key in RANGES:
        check(type(stats[key]) is list, key)
        stats[key] = tuple(stats[key])
    check(report["reasons"] == [] and type(report["quotas"]) is dict, "report")
    report["reasons"] = ()
    report["quotas"] = {key: QuotaSummary(**v) for key, v in report["quotas"].items()}
    p = DatasetPreview(spec, op.request.project_id, 1, ids, hashes,
                       statistics=DatasetStatistics(**stats), **report)
    return p


def restore(spec_bytes, stats_bytes, ids, hashes, op):
    p = decoded_preview(spec_bytes, stats_bytes, ids, hashes, op)
    snap = make_snapshot(p, project_id=op.request.project_id)
    check(documents(snap, op) == (spec_bytes, stats_bytes), "noncanonical or altered documents")
    return snap
