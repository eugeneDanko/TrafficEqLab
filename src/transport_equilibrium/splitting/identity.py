"""Canonical v1 identities portable across project roots."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from fractions import Fraction

from ..core.hashing import content_hash
from .records import plain
from .specification import PARTS, SplitSpec


def wire(value):
    if isinstance(value, Fraction):
        return [str(value.numerator), str(value.denominator)]
    if isinstance(value, SplitSpec):
        return dict(value.to_dict(), seed=str(value.seed))
    if isinstance(value, Mapping):
        return {str(k): wire(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [wire(v) for v in value]
    if is_dataclass(value) and type(value).__module__.startswith(__package__ + "."):
        return {f.name: wire(getattr(value, f.name)) for f in fields(value)}
    return plain(value)


def metadata_hash(row):
    return content_hash("split-row", plain(row))


def source_hash(source, rows):
    return content_hash("split-source", {
        "project_id": str(source.project_id), "dataset_id": str(source.dataset_id),
        "dataset_hash": source.dataset_hash, "membership_hash": source.membership_hash,
        "publication_hash": source.publication_hash, "rows": rows,
    })


def specification_hash(spec, version, limits):
    return content_hash("split-specification", {
        "spec": wire(spec), "algorithm": version, "limits": wire(limits),
    })


def assignment_hash(source, specification, labels, assignments, partitions):
    return content_hash("split-assignment", {
        "source": source, "specification": specification, "labels": wire(labels),
        "groups": [[str(g), p] for g, p in assignments.items()],
        "partitions": [[p, wire(partitions[p])] for p in PARTS],
    })


def report_hash(domain, report, exclude):
    return content_hash(domain, {f.name: wire(getattr(report, f.name))
                                 for f in fields(report) if f.name != exclude})
