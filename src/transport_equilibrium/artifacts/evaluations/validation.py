"""Bind a procedure to an actual model before inference. Recheck reports without prediction."""

from dataclasses import fields
from math import fsum, isclose, isfinite, sqrt

from ...core.hashing import content_hash
from ...experiments.identity import evaluation_hash, evaluation_key
from ...pipelines.inference import encode
from ...storage.manifest import digest
from ...training.identity import partition_fingerprint
from ..documents import ensure
from ..models.loading import checked
from ..references import PublicationRef


def options(partition, batch_size, balance_atol, balance_rtol):
    if type(partition) is not str or partition not in ("train", "val"):
        raise ValueError("Only train and val are enabled. Test requires a separate decision.")
    if type(batch_size) is not int or not 1 <= batch_size < 2**63:
        raise ValueError("Invalid batch size")
    for value in (balance_atol, balance_rtol):
        if type(value) not in (int, float) or not 0 <= value < float("inf"):
            raise ValueError("Invalid tolerance")
    if balance_rtol >= 1:
        raise ValueError("Invalid relative tolerance")
    return dict(partition=partition, batch_size=batch_size, balance_atol=float(balance_atol),
                balance_rtol=float(balance_rtol))


def bind(project, model, procedure, *, permit=None):
    predictor, info, source = checked(project, model, with_source=True)
    metadata = predictor.metadata
    ref = PublicationRef.from_dict(info.provenance["split"])
    split = project.splits.load(ref.object_id)
    registration = split.registration.to_dict()
    registration.pop("reused")
    ensure(encode(registration) == encode(metadata["source"]), "Changed SPL")
    registration.pop("created_at")
    view = getattr(split, procedure["partition"])
    params = dict(training_key=info.computation_key,
                  source=content_hash("experiment-source", registration, version=1),
                  evaluation=dict(procedure, requires_test_approval=permit is not None),
                  partition_fingerprint=partition_fingerprint(view),
                  procedure="evaluate-v1", metrics=["flow_errors-v1", "aggregate_errors-v1", "physical_metrics-v1"],
                  output_spec=metadata["data_spec"]["output"], version=1)
    spec = dict(format_version=1, model=info.reference.to_dict(), model_hash=info.model_hash, split=ref.to_dict(),
                parameters=params, units=metadata["units"], sample_ids=[str(s) for s in view.sample_ids],
                evaluation_key=evaluation_key(params, info.model_hash), has_predictions=False)
    if permit is not None:
        ensure(spec["model"] == permit["model"] and spec["split"] == permit["split"]
               and encode(procedure) == encode(permit["procedure"]), "Different approved inputs")
        spec["access"] = permit
    return spec, predictor, split, info, (ref, source)


def number(value):
    return type(value) in (float, int) and isfinite(value) and value >= 0


def validate_report(doc, meta, view, procedure):
    from ...metrics.physical import PhysicalMetrics

    required = dict(version=1, model_hash=doc["model_hash"], source=meta["source"],
                    architecture=meta["architecture"], device="cpu", dtype="float64", units=meta["units"],
                    edge_order="local edge_id 0..E-1", best_epoch=meta["best_epoch"], **procedure)
    ensure(set(doc) == required.keys() | {"versions", "seconds", "summary", "samples"}
           and encode({k: doc[k] for k in required}) == encode(required), "Evaluation settings or model")
    ensure(set(doc["versions"]) == {"package", "torch", "numpy"}
           and all(type(v) is str and v for v in doc["versions"].values()), "Environment")
    times = doc["seconds"]
    ensure(set(times) == {"total", "metrics", "forward", "preparation_and_checks"}
           and all(number(t) for t in times.values()), "Timings")
    rows = doc["samples"]
    ensure(type(rows) is list and len(rows) == len(view) > 0, "SMP coverage")
    for item, expected in zip(rows, view.iter_metadata(), strict=True):
        identity = dict(sample_id=str(expected.sample_id), sample_hash=expected.sample_hash,
                        graph_id=str(expected.graph_id), network_id=str(expected.network_id), edges=expected.edges)
        ensure(set(item) == identity.keys() | {"prediction_hash", "mae", "rmse", "load_mae", "physics"}
               and encode({k: item[k] for k in identity}) == encode(identity)
               and all(number(item[k]) for k in ("mae", "rmse", "load_mae")), "Invalid or foreign sample")
        digest(item["prediction_hash"])
        r = item["physics"]
        ensure(set(r) == {f.name for f in fields(PhysicalMetrics)} and r["status"] in
               ("confirmed", "unknown", "violated") and type(r["negatives"]) is int
               and 0 <= r["negatives"] <= item["edges"] and len(r["residuals"]) == expected.nodes
               and max(map(abs, r["residuals"])) == r["max_abs_residual"]
               and isclose(r["demand"], expected.q, rel_tol=1e-10, abs_tol=1e-9)
               and r["balance_atol"] == procedure["balance_atol"] and r["balance_rtol"] == procedure["balance_rtol"]
               and r["relative_gap"] is None and r["gap_reason"] == r["reason"]
               and r["total_cost"] is None and r["shortest_cost"] is None, "Physical metrics")
    count, edges = len(rows), sum(i["edges"] for i in rows)
    stats = dict(samples=count, edges=edges, mae_smp=fsum(i["mae"] for i in rows)/count,
                 rmse_smp=fsum(i["rmse"] for i in rows)/count,
                 mae_edge=fsum(i["mae"]*i["edges"] for i in rows)/edges,
                 rmse_edge=sqrt(fsum(i["rmse"]**2*i["edges"] for i in rows)/edges),
                 mae_load_smp=fsum(i["load_mae"] for i in rows)/count,
                 minimum=min(i["physics"]["minimum"] for i in rows),
                 negatives=sum(i["physics"]["negatives"] for i in rows),
                 max_abs_residual=max(i["physics"]["max_abs_residual"] for i in rows),
                 statuses={k: sum(i["physics"]["status"] == k for i in rows)
                           for k in ("confirmed", "unknown", "violated")}, gap_count=0, gap_coverage=0.)
    summary = doc["summary"]
    ensure(stats.keys() == summary.keys(), "Summary fields")
    for k, v in stats.items():
        if k in ("mae_edge", "rmse_edge"):
            ensure(number(summary[k]) and isclose(v, summary[k], rel_tol=1e-12), k)
        else:
            ensure(encode(v) == encode(summary[k]), k)
    if view.partition == "val":
        ensure(isclose(stats["mae_smp"], meta["history"][meta["best_epoch"]]["val"]["mae_smp"],
                       rel_tol=1e-10, abs_tol=1e-9), "Validation MAE")


def validate(project, docs, *, permit=None):
    expected, doc = docs["specification"], docs["evaluation"]
    config = expected["parameters"]["evaluation"].copy()
    ensure(config.pop("requires_test_approval") is (permit is not None), "No test permission")
    if permit is None:
        procedure = options(**config)
    else:
        ensure(config["partition"] == "test", "Expected approved test")
        procedure = dict(options(**dict(config, partition="val")), partition="test")
    spec, predictor, split, info, source = bind(project, PublicationRef.from_dict(expected["model"]),
                                              procedure, permit=permit)
    spec["result_hash"] = evaluation_hash(doc)
    ensure(encode(expected) == encode(spec) and doc["model_hash"] == info.model_hash,
           "Different model, specification or evaluation")
    validate_report(doc, predictor.metadata, getattr(split, procedure["partition"]), procedure)
    return spec, info, source
