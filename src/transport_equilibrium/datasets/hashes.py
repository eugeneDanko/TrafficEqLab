"""Domain-separated dataset v1 fingerprints."""

from hashlib import sha256

from ..core.hashing import content_hash


def fingerprints(project_id, spec, selection, ids, hashes, report, statistics):
    specification = content_hash("dataset_specification", selection)
    membership = content_hash("membership", dict(project_id=str(project_id),
                                                 sample_ids=[oid.number for oid in ids]))
    dataset = content_hash("dataset", dict(sample_hashes=sorted(hashes)))
    publication = content_hash("dataset_publication", dict(
        project_id=str(project_id), schema_version=1, name=spec.name, description=spec.description,
        specification_hash=specification, membership_hash=membership, dataset_hash=dataset,
        members=[[oid.number, h] for oid, h in zip(ids, hashes, strict=True)],
        report=report, statistics=statistics,
    ))
    return specification, membership, dataset, publication


def plan_digest(op, publication_id, count, spec, stats, ids, hashes):
    return content_hash("dataset_publication_plan", dict(
        plan_version=1, publication_id=publication_id, project_id=str(op.request.project_id),
        request_key=op.request.request_key, dataset_id=str(op.object_id),
        publication_hash=op.request.content_hash, sample_count=count,
        specification_sha256=sha256(spec).hexdigest(), statistics_sha256=sha256(stats).hexdigest(),
        sample_ids_sha256=sha256(ids).hexdigest(), sample_hashes_sha256=sha256(hashes).hexdigest(),
    ))
