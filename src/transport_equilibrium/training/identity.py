"""Shared EXP-002.1 computation dependencies. A training ID never enters the key."""

import hashlib

from ..core.hashing import computation_key, content_hash


def partition_fingerprint(view):
    """Hash a bounded stream of fixed-size, ordered sample digests."""
    digest = hashlib.sha256()
    count = 0
    for sample_id, row in zip(view.sample_ids, view.iter_metadata(), strict=True):
        if sample_id != row.sample_id:
            raise ValueError(f"Wrong sample order in {view.partition}")
        # graph_hash includes coordinates. Do not mix in BLK addressing or diagnostics.
        item = dict(sample_id=str(sample_id), nodes=row.nodes, edges=row.edges,
                    topology_hash=row.topology_hash, graph_hash=row.graph_hash,
                    network_hash=row.network_hash, demand_hash=row.demand_hash,
                    problem_hash=row.problem_hash, solution_hash=row.solution_hash,
                    sample_hash=row.sample_hash)
        digest.update(bytes.fromhex(content_hash("experiment-sample", item, version=1)))
        count += 1
    if not count or count != len(view):
        raise ValueError(f"Incomplete {view.partition} metadata")
    return content_hash("experiment-partition", dict(
        partition=view.partition, count=count, ordered_sha256=digest.hexdigest(),
    ), version=1)


def operation_key(kind, parameters):
    return computation_key("experiment-operation", dict(kind=kind, parameters=parameters), version=1)


def training_inputs(condition, fingerprints, model_seed, shuffle_seed):
    """Only dependencies of training. Publication scope is checked separately."""
    versions = condition["versions"]
    return dict(
        train=fingerprints["train"], val=fingerprints["val"],
        model=condition["model"], representation=condition["representation"],
        training=condition["training"], model_seed=str(model_seed), shuffle_seed=str(shuffle_seed),
        versions=dict(representation=versions["representation"], preparation=1,
                      training=versions["training"], sampler=1, loss=1, selection=1),
        numerical_policy=dict(device="cpu", dtype="float64", backend="torch", version=1),
    )


def fingerprints(split):
    return {name: partition_fingerprint(getattr(split, name)) for name in ("train", "val")}


def actual_inputs(meta, hashes):
    config = meta["training"]
    spec = meta["data_spec"]
    effective = dict(
        model=dict(architecture=meta["architecture"], scheme=meta["scheme"]),
        representation=dict(adapter=meta["adapter"]["format"], data_spec=spec,
                            output_spec=spec["output"], preprocessing=meta["transform"]["mode"]),
        training=dict(epochs=config["epochs"], learning_rate=config["learning_rate"],
                      batch_size=meta["sampler"]["batch_size"], loss=config["weights"],
                      **{k: meta[k] for k in ("optimizer", "stopping", "order", "selection")}),
        versions=dict(representation=1, training=1))
    return training_inputs(effective, hashes, meta["model_seed"], meta["sampler"]["seed"])
