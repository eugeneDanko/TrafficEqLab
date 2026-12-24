"""Evaluate the entire chosen partition against the registered source in bounded batches."""

from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
from math import isclose
from time import perf_counter

from ..dataloading.loader import safe_inputs
from ..pipelines.bundle import directory
from ..pipelines.inference import encode, state_hash


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    _json: bytes

    def to_dict(self):
        return json.loads(self._json)

    @property
    def summary(self):
        return self.to_dict()["summary"]

    @property
    def samples(self):
        return self.to_dict()["samples"]

    def save(self, path):
        target = directory(path)
        with target.open("xb") as file:
            file.write(self._json)
        return target


def require(condition, reason):
    if not condition:
        raise ValueError(f"Evaluation failed: {reason}")


def _modules(model, reference):
    import torch

    # A state_dict alone does not distinguish activation functions, V/R order,
    # message modifiers, or a hook that replaces a forward result.
    global_hooks = vars(torch.nn.modules.module)
    require(not any(value for name, value in global_hooks.items()
                    if name.startswith("_global_") and name.endswith("_hooks")), "global hooks")
    for (name, module), (expected_name, expected) in zip(
            model.named_modules(), reference.named_modules(), strict=True):
        require(name == expected_name and type(module) is type(expected), "changed module or activation")
        require(not any(value for key, value in vars(module).items() if key.endswith("_hooks"))
                and "forward" not in vars(module) and "state_dict" not in vars(module),
                "hooks or overrides can change predictions or weights")
        for key, value in vars(expected).items():
            if not key.startswith("_") and key != "training":
                require(getattr(module, key, None) == value, f"changed module setting {name}.{key}")


def _independent(predictor, split, part):
    """Only a newly built registered implementation runs the evaluation."""
    from ..pipelines.bundle import configuration
    from ..pipelines.inference import Predictor
    from ..pipelines.model_pipeline import _CheckedAdapter

    meta, arch, scheme, adapter, spec, transform, _ = configuration(predictor._description)
    supplied = predictor.adapter
    if isinstance(supplied, _CheckedAdapter):
        supplied = supplied.reference
    require(type(supplied) is type(adapter), "unverified adapter")
    fresh = arch.build(scheme, spec, seed=meta["model_seed"])
    _modules(predictor.model, fresh)
    _identity(predictor, split, part)
    fresh.load_state_dict(predictor.model.state_dict(), strict=True)
    if hasattr(fresh, "validate_state"):
        fresh.validate_state()
    independent = Predictor(fresh.eval(), scheme, adapter, spec, transform, predictor._description)
    _identity(independent, split, part)
    return independent


def _identity(predictor, split, part):
    import torch

    meta = predictor.metadata
    source = split.registration.to_dict()
    source.pop("reused")
    view = getattr(split, part)
    require(source == meta["source"] and view.registration == split.registration and view.partition == part
            and split.preview.preview_hash == source["preview_hash"] and split.audit.audit_hash == source["audit_hash"]
            and view.sample_ids == split.preview.partitions[part] and len(view) == len(view.sample_ids),
            "project, dataset or split mismatch")
    require(encode(asdict(predictor.scheme)) == encode(meta["scheme"])
            and encode(asdict(predictor.data_spec)) == encode(meta["data_spec"])
            and predictor.adapter.name == meta["adapter"]["format"]
            and encode(asdict(predictor.transform)) == encode(meta["transform"]), "representation mismatch")
    current = predictor.model.state_dict()
    require(all(v.dtype == torch.float64 and v.device.type == "cpu" for v in current.values())
            and [[k, list(v.shape)] for k, v in current.items()] == meta["layout"]
            and state_hash(predictor.model) == meta["weights_sha256"], "changed model weights or buffers")
    return meta


def _check_sample(sample, row, dataset_id):
    from ..equilibrium.model import SolverSettings, hashes
    from ..generation.demand import demand_from_matrix

    require(sample.dataset_id == dataset_id and all(getattr(sample, k) == getattr(row, k) for k in (
        "sample_id", "graph_id", "network_id", "bpr_id", "block_id", "row_index",
        "run_id", "demand_id", "sample_hash")), "foreign sample or incorrect references")
    net = sample.network
    require(net.graph.graph_hash == row.graph_hash and net.graph.topology_hash == row.topology_hash
            and net.network_hash == row.network_hash and len(net.graph.edge_id) == row.edges
            and len(net.graph.node_id) == row.nodes, "wrong graph or network")
    d = demand_from_matrix(net.graph, sample.demand)
    problem, solution, sample_hash, _ = hashes(net.profile, d, sample.equilibrium_flow, SolverSettings())
    require((problem, solution, sample_hash, d.demand_hash) ==
            (row.problem_hash, row.solution_hash, row.sample_hash, row.demand_hash), "sample content changed")
    return d


def _batch(predictor, rows):
    import numpy as np
    from ..dataloading.torch_backend import convert

    ids = tuple(s.sample_id for s in rows)
    data = predictor.adapter.collate(tuple(safe_inputs(s) for s in rows), predictor.data_spec, predictor.transform)
    batch = convert(data, sample_ids=ids)
    m = batch.mapping
    require(m.sample_ids == ids and len(m.road_ptr) == len(m.node_ptr) == len(ids)+1
            and m.road_ptr[0] == m.node_ptr[0] == 0, "sample mapping")
    for j, s in enumerate(rows):
        offset = m.node_ptr[j]
        ix = slice(*m.road_ptr[j:j+2])
        g, p = s.network.graph, s.network.profile
        require(m.node_ptr[j+1] == offset+len(g.node_id)
                and ix.stop == ix.start+len(g.edge_id)
                and np.array_equal(m.edge_ids[ix].numpy(), g.edge_id)
                and np.array_equal(batch.tail[ix].numpy(), g.tail+offset)
                and np.array_equal(batch.head[ix].numpy(), g.head+offset)
                and np.array_equal(batch.model_inputs.capacity[ix].numpy(), p.capacity)
                and (batch.model_inputs.active[ix].numpy() == bool(s.demand.any())).all(),
                "invalid directed edge mapping")
    require(m.road_ptr[-1] == len(m.edge_ids) == len(batch.tail) == len(batch.head), "edge coverage")
    return batch


def evaluate(predictor, split, *, partition="val", batch_size=32, allow_test=False,
             balance_atol=1e-8, balance_rtol=1e-10):
    """No fit, no Trainer and no implied access to the test set."""
    if partition not in ("train", "val", "test") or type(allow_test) is not bool:
        raise ValueError("Expected train, val or test and a boolean allow_test")
    if partition == "test" and not allow_test:
        raise ValueError("Explicit allow_test=True required after fixing the evaluation protocol")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Expected positive batch_size")
    import numpy as np
    import torch
    from ..generation.hashes import fingerprint
    from ..metrics import flow_errors, aggregate_errors, physical_metrics

    start = perf_counter()
    source = predictor
    predictor = _independent(source, split, partition)
    meta = predictor.metadata
    view = getattr(split, partition)
    expected = {}
    for row in view.iter_metadata():
        require(row.sample_id not in expected, "duplicate metadata")
        expected[row.sample_id] = row
    require(tuple(expected) == view.sample_ids and expected, "metadata membership")
    by_id, errors = {}, []
    prediction_time = checking_time = 0.
    model = predictor.model
    model.eval()
    with torch.no_grad():
        for rows in view.iter_batches(batch_size=batch_size):
            require(0 < len(rows) <= batch_size, "batch size")
            ids = tuple(s.sample_id for s in rows)
            require(len(set(ids)) == len(ids) and all(i in expected and i not in by_id for i in ids),
                    "missing, duplicate or foreign sample")
            demands = [_check_sample(s, expected[s.sample_id], split.dataset_id) for s in rows]
            batch = _batch(predictor, rows)
            before = perf_counter()
            flow = model(batch.model_inputs)
            prediction_time += perf_counter()-before
            before = perf_counter()
            ptr = batch.mapping.road_ptr
            require(flow.shape == (ptr[-1],) and flow.dtype == torch.float64 and torch.isfinite(flow).all(),
                    "prediction shape, precision or numerical failure")
            for j, s in enumerate(rows):
                y = flow[ptr[j]:ptr[j+1]].numpy()
                net = s.network
                error = flow_errors(s.equilibrium_flow, y, net.profile.capacity)
                errors.append(error)
                diagnostic = physical_metrics(net.graph, net.profile, demands[j], y,
                                              balance_atol=balance_atol, balance_rtol=balance_rtol)
                by_id[s.sample_id] = dict(sample_id=str(s.sample_id), sample_hash=s.sample_hash,
                    graph_id=str(s.graph_id), network_id=str(s.network_id), edges=error.edges,
                    prediction_hash=fingerprint("road_flow", y, "veh/h"),
                    mae=error.mae, rmse=error.rmse, load_mae=error.load_mae,
                    physics=asdict(diagnostic))
            checking_time += perf_counter()-before
            del flow, y, rows, batch, demands, s, net
    require(by_id.keys() == expected.keys(), "incomplete partition")
    require(predictor.model_hash == source.model_hash, "changed model identity")
    _modules(source.model, predictor.model)
    _identity(source, split, partition)
    _identity(predictor, split, partition)
    samples = [by_id[i] for i in view.sample_ids]
    summary = asdict(aggregate_errors(errors))
    physics = [s["physics"] for s in samples]
    gaps = sum(r["relative_gap"] is not None for r in physics)
    summary.update(minimum=min(r["minimum"] for r in physics),
                   negatives=sum(r["negatives"] for r in physics),
                   max_abs_residual=max(r["max_abs_residual"] for r in physics),
                   statuses={key: sum(r["status"] == key for r in physics)
                             for key in ("confirmed", "unknown", "violated")},
                   gap_count=gaps, gap_coverage=gaps/len(samples))
    if partition == "val":
        saved = meta["history"][meta["best_epoch"]]["val"]["mae_smp"]
        require(isclose(summary["mae_smp"], saved, rel_tol=1e-10, abs_tol=1e-9),
                "validation MAE differs from selected checkpoint")
    elapsed = perf_counter()-start
    return EvaluationReport(encode(dict(
        version=1, model_hash=predictor.model_hash, source=meta["source"],
        architecture=meta["architecture"], partition=partition, batch_size=batch_size,
        balance_atol=balance_atol, balance_rtol=balance_rtol, device="cpu", dtype="float64",
        units=meta["units"], edge_order="local edge_id 0..E-1", best_epoch=meta["best_epoch"],
        versions=dict(package=version("transport-equilibrium"), torch=str(torch.__version__), numpy=np.__version__),
        seconds=dict(total=elapsed, forward=prediction_time, metrics=checking_time,
                     preparation_and_checks=elapsed-prediction_time-checking_time),
        summary=summary, samples=samples)))
