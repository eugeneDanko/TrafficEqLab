"""Portable candidate codec. Reconstruct the recorded decisions without a search."""

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from struct import iter_unpack
from types import MappingProxyType
from uuid import UUID

from ..core.hashing import canonical_bytes
from ..core.identifiers import ObjectId, ObjectType as T
from ..storage import CorruptPackage
from ..storage.formats.json import decode
from .construction import EqualSizeEvidence
from .hashes import array_bytes, fingerprints
from .identity import assignment_hash, report_hash, specification_hash
from .preview import SplitPreview
from .records import SplitIssue
from .search import Attempt, Limits
from .specification import PARTS, SplitSpec
from .statistics import AllocationIssue, AllocationScore, CategoryStatistics, PartitionStatistics

HANDLER = "register:split-v1:reserve:check"
MAX_BYTES = 64 * 1024**2


def check(ok, field):
    if not ok:
        raise CorruptPackage(f"Invalid SPL {field}")


def binding(op):
    req = op.request
    location = ("data", f"splits/{op.object_id}/files.manifest.json")
    check(op.handler == HANDLER and req.object_type is T.SPLIT and op.object_id.object_type is T.SPLIT
          and req.run_id is None and req.job_id is None and req.destination(op.object_id) == location
          and (req.schema_version, req.hash_protocol_version, req.content_version) == (1, 1, 1),
          "operation")
    for item in (op.prepared, op.manifest):
        if item is not None:
            check((item.root, item.address) == location and item.object_id == str(op.object_id), "location")
    return location


def document(raw):
    check(len(raw) <= MAX_BYTES, "document length")
    obj = decode(raw)
    check(type(obj) is dict and canonical_bytes(obj) == raw, "canonical JSON")
    return obj


def decode_spec(obj):
    args = dict(obj)
    for field in ("policy_version", "size_unit", "effective_keys"):
        del args[field]
    if args["strategy"] != "unseen_network":
        del args["allow_demand_overlap"]
    for field in ("size_tolerance_pp", "allocation_tolerance_pp"):
        args[field] = Decimal(args[field])
    if args["fractions"] is not None:
        args["fractions"] = {p: Decimal(n) for p, n in args["fractions"].items()}
    args["seed"] = int(args["seed"])
    spec = SplitSpec(**args)
    check(canonical_bytes(dict(spec.to_dict(), seed=str(spec.seed))) == canonical_bytes(obj), "specification")
    return spec


def _fraction(value):
    if value is None:
        return None
    n, d = value
    return Fraction(int(n), int(d))


def _measurement(obj):
    data = dict(obj)
    for field in ("target_count", "target_share", "actual_share", "delta_count", "delta_pp", "excess_pp"):
        data[field] = _fraction(data[field])
    return data


def _score(obj):
    if obj is None:
        return None
    parts = {}
    for p in PARTS:
        item = _measurement(obj["partitions"][p])
        item["categories"] = MappingProxyType({
            axis: MappingProxyType({c: CategoryStatistics(**_measurement(v)) for c, v in values.items()})
            for axis, values in item["categories"].items()
        })
        item["issues"] = tuple(AllocationIssue(**i) for i in item["issues"])
        parts[p] = PartitionStatistics(**item)
    axes = obj["j_by_axis"]
    return AllocationScore(MappingProxyType(parts), obj["free_groups"], obj["free_samples"],
                           obj["complete"], obj["feasible"], tuple(AllocationIssue(**i) for i in obj["issues"]),
                           _fraction(obj["j_size"]), None if axes is None else
                           MappingProxyType({f: _fraction(x) for f, x in axes.items()}), _fraction(obj["j"]))


def decode_preview(obj):
    def sample(i):
        return ObjectId.parse(i, expected_type=T.SAMPLE)

    def issue(item):
        values = dict(item)
        values["group_examples"] = tuple(map(sample, item["group_examples"]))
        if item["code"] == "INFEASIBLE_INTERVALS":
            data = dict(item["actual"])
            data["intervals"] = tuple(map(tuple, data["intervals"]))
            data["reasons"] = tuple(data["reasons"])
            values["actual"] = EqualSizeEvidence(**data)
        return SplitIssue(**values)

    def attempt(item):
        values = dict(item)
        for key in ("initial", "final"):
            n, *rest = values[key]
            values[key] = (n, *map(_fraction, rest))
        return Attempt(**values)

    fields = dict(obj)
    del fields["can_publish"]
    fields.update(project_id=UUID(obj["project_id"]), dataset_id=ObjectId.parse(obj["dataset_id"], expected_type=T.DATASET),
                  spec=decode_spec(obj["spec"]), score=_score(obj["score"]), limits=Limits(**obj["limits"]),
                  attempts=tuple(map(attempt, obj["attempts"])), issues=tuple(map(issue, obj["issues"])),
                  labels=tuple(map(sample, obj["labels"])),
                  assignments={sample(g): obj["assignments"][g] for g in sorted(obj["assignments"],
                               key=lambda g: sample(g).number)},
                  partitions={p: tuple(map(sample, obj["partitions"][p])) for p in PARTS if p in obj["partitions"]})
    v = SplitPreview(**fields)
    check(canonical_bytes(v.to_dict()) == canonical_bytes(obj), "preview round trip")
    return v


@dataclass(frozen=True, slots=True)
class Snapshot:
    preview: SplitPreview
    specification: bytes
    audit: bytes
    arrays: tuple[bytes, ...]
    split_hash: str
    publication_hash: str


def make_snapshot(v, report):
    check(v.status == "candidate_found" and v.score.feasible and v.score.complete
          and type(v.sample_count) is int and 3 <= v.sample_count <= MAX_BYTES//8, "coverage")
    check(v.spec.dataset_id == v.dataset_id and v.specification_hash == specification_hash(v.spec, v.version, v.limits)
          and v.assignment_hash == assignment_hash(v.source_hash, v.specification_hash,
                                                   v.labels, v.assignments, v.partitions)
          and v.preview_hash == report_hash("split-preview", v, "preview_hash"), "candidate identity")
    check(report["can_publish"] is True and report["status"] == "passed"
          and report["preview_hash"] == v.preview_hash and report["assignment_hash"] == v.assignment_hash,
          "audit binding")
    arrays = tuple(array_bytes(v.partitions[p]) for p in PARTS)
    sizes, hashes, split, publication = fingerprints(v, report["audit_hash"], arrays)
    check(min(sizes.values()) > 0 and sum(sizes.values()) == len(v.labels) == v.sample_count, "counts")
    fields = v.to_dict()
    del fields["partitions"], fields["assignments"]
    fields["labels"] = [label.number for label in v.labels]
    spec = canonical_bytes(dict(schema_version=1, preview=fields, sizes=sizes,
                                split_hash=split, publication_hash=publication))
    audit = canonical_bytes(dict(schema_version=1, report=report, array_hashes=hashes,
                                 split_hash=split, publication_hash=publication))
    check(len(spec)+len(audit)+8*v.sample_count <= MAX_BYTES, "plan limit")
    return Snapshot(v, spec, audit, arrays, split, publication)


def counts(spec):
    sizes = spec["sizes"]
    values = tuple(sizes[p] for p in PARTS)
    check(all(type(n) is int and 0 < n <= MAX_BYTES//8 for n in values)
          and sum(values) <= MAX_BYTES//8 and sum(values) == spec["preview"]["sample_count"], "sizes")
    return values


def restore(spec_bytes, audit_bytes, arrays, op):
    binding(op)
    spec = document(spec_bytes)
    sizes = counts(spec)
    check(tuple(map(len, arrays)) == tuple(n*8 for n in sizes), "array lengths")
    check(len(spec_bytes)+len(audit_bytes)+sum(sizes)*8 <= MAX_BYTES, "payload length")
    rows, parts = {}, {}
    for p, data in zip(PARTS, arrays):
        ids = []
        last = 0
        for (i,) in iter_unpack("<q", data):
            check(i > last and i not in rows, "sample order or duplicate")
            rows[i] = p
            ids.append(str(ObjectId(T.SAMPLE, i)))
            last = i
        parts[p] = ids
    obj = spec["preview"]
    assignments = {}
    labels = []
    check(len(obj["labels"]) == len(rows), "labels")
    for i, g in zip(sorted(rows), obj["labels"]):
        check(type(g) is int and g in rows and g <= i and rows[g] == rows[i], "group")
        label = str(ObjectId(T.SAMPLE, g))
        check(g == i or label in assignments, "minimum group label")
        assignments[label] = rows[i]
        labels.append(label)
    check(len(assignments) == obj["group_count"], "group count")
    v = decode_preview(dict(obj, labels=labels, assignments=assignments, partitions=parts))
    result = make_snapshot(v, document(audit_bytes)["report"])
    check(v.project_id == op.request.project_id and result.publication_hash == op.request.content_hash
          and result.specification == spec_bytes and result.audit == audit_bytes and result.arrays == arrays,
          "snapshot mismatch")
    return result
