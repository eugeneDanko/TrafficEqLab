"""An exclusive local inference bundle. No pickle, dynamic imports or registry access."""

from dataclasses import asdict, fields
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from uuid import UUID

from ..core.identifiers import ObjectId, ObjectType
from ..dataloading.contracts import DataSpec, OutputSpec
from ..dataloading.loader import Sampler, uint64
from ..models import MLPArchitecture, EdgeArchitecture, MPNNArchitecture, HetGATArchitecture
from ..preprocessing import Transform
from ..splitting.split import SplitPublicationResult
from .inference import Predictor, arrays, encode, state_hash

FILES = {"model.json", "weights.f64", "model.sha256"}
MAX_DESCRIPTION = 64 * 1024**2


def check(ok, reason):
    if not ok:
        raise ValueError(f"Invalid model bundle: {reason}")


def directory(path):
    path = Path(path).absolute()
    for p in (path, *path.parents):
        check(not p.is_symlink() and not p.is_junction(), "linked path")
    return path


def save(predictor, path):
    root = directory(path)
    check(len(predictor._description) <= MAX_DESCRIPTION, "description length")
    check(state_hash(predictor.model) == predictor.metadata["weights_sha256"], "weights changed since selection")
    root.mkdir(parents=True, exist_ok=False)
    with (root/"weights.f64").open("xb") as out:
        for _, array in arrays(predictor.model):
            out.write(memoryview(array).cast("B"))
    with (root/"model.json").open("xb") as out:
        out.write(predictor._description)
    # A missing final digest identifies an unfinished export.
    with (root/"model.sha256").open("xb") as out:
        out.write(predictor.model_hash.encode("ascii"))
    return root


def records(meta):
    source = meta["source"]
    check(set(source) == {f.name for f in fields(SplitPublicationResult)}-{"reused"}, "source fields")
    check(str(UUID(source["project_id"])) == source["project_id"], "project")
    ObjectId.parse(source["split_id"], expected_type=ObjectType.SPLIT)
    ObjectId.parse(source["dataset_id"], expected_type=ObjectType.DATASET)
    for k, v in source.items():
        if k.endswith(("_hash", "_sha256")):
            check(re.fullmatch("[0-9a-f]{64}", v), k)
    check(type(source["sample_count"]) is int and source["sample_count"] >= 3, "SPL size")
    uint64(meta["model_seed"])
    Sampler(**meta["sampler"])
    history = meta["history"]
    config = meta["training"]
    check(meta["selection"] == "min_val_mae_smp_earliest" and meta["optimizer"] == "Adam"
          and meta["order"] == "shuffle-train-v1" and meta["stopping"] == "fixed_epochs", "training protocol")
    check(type(config["epochs"]) is int and len(history) == config["epochs"] > 0, "epochs")
    weights = config["weights"]
    check(set(weights) == {"flow", "load", "balance"} and all(
        type(w) in (float, int) and isfinite(w) and w >= 0 for w in weights.values()) and any(weights.values()),
          "loss weights")
    lr = config["learning_rate"]
    check(type(lr) in (float, int) and isfinite(lr) and lr > 0, "learning rate")
    for j, entry in enumerate(history):
        check(type(entry["epoch"]) is int and entry["epoch"] == j, "history order")
        for part in ("train", "val"):
            r = entry[part]
            check(type(r["count"]) is int and r["count"] == history[0][part]["count"] > 0, "coverage")
            for key in ("mse", "load_mae", "balance_mae", "mae_smp", "loss"):
                check(type(r[key]) is float and isfinite(r[key]) and r[key] >= 0, "metrics")
    best = min(range(len(history)), key=lambda i: history[i]["val"]["mae_smp"])
    check(type(meta["best_epoch"]) is int and meta["best_epoch"] == best, "checkpoint selection")
    check(history[0]["train"]["count"]+history[0]["val"]["count"] < source["sample_count"], "split counts")


def configuration(raw):
    """Parse only registered formats and determine the state layout without allocating weights."""
    import torch

    meta = json.loads(raw)
    check(encode(meta) == raw and type(meta["format_version"]) is int and meta["format_version"] == 1,
          "description encoding or version")
    records(meta)
    known = {a.name: a for a in (MLPArchitecture, EdgeArchitecture, MPNNArchitecture, HetGATArchitecture)}
    check(meta["architecture"] in known, "unknown architecture")
    arch = known[meta["architecture"]]()
    scheme_doc = meta["scheme"].copy()
    if "hidden_dims" in scheme_doc:
        scheme_doc["hidden_dims"] = tuple(scheme_doc["hidden_dims"])
    scheme = arch.create_scheme(**scheme_doc)
    adapter = arch.get_default_adapter(scheme)
    check(meta["adapter"]["format"] == adapter.name, "unknown adapter format")
    spec_doc = meta["data_spec"].copy()
    for name in ("fields", "node_fields", "relations", "node_scale", "road_scale"):
        if name in spec_doc:
            spec_doc[name] = tuple(spec_doc[name])
    spec_doc["output"] = OutputSpec(**spec_doc["output"])
    spec = getattr(arch, "spec_type", DataSpec)(**spec_doc)
    check(encode(asdict(spec)) == encode(meta["data_spec"]) and
          encode(asdict(scheme)) == encode(meta["scheme"]), "incomplete specification")
    arch.validate_data(scheme, spec)
    t = meta["transform"]
    transform = Transform(t["mode"], t["count"], tuple(t["center"]), tuple(t["scale"]))
    check(len(transform.center) == spec.width and
          (transform.count == 0 or transform.count == meta["history"][0]["train"]["count"]), "input statistics")
    # Verify size before allocating any layer from the stored dimensions.
    check(transform.mode in getattr(spec, "transforms", ("identity", "standardize")), "preprocessing mode")
    with torch.device("meta"):
        template = arch.build(scheme, spec, seed=meta["model_seed"])
    layout = [[key, list(v.shape)] for key, v in template.state_dict().items()]
    check(encode(meta["layout"]) == encode(layout), "tensor layout")
    expected = 8*sum(v.numel() for v in template.state_dict().values())
    return meta, arch, scheme, adapter, spec, transform, expected


def _load(root, expected_hash):
    import numpy as np
    import torch

    check({f.name for f in root.iterdir()} == FILES, "file set")
    for name in FILES:
        f = root/name
        check(not f.is_symlink() and f.is_file(), name)
    check((root/"model.json").stat().st_size <= MAX_DESCRIPTION and
          (root/"model.sha256").stat().st_size == 64, "length")
    raw = (root/"model.json").read_bytes()
    digest = sha256(raw).hexdigest()
    check(digest.encode("ascii") == (root/"model.sha256").read_bytes(), "metadata checksum")
    check(expected_hash is None or digest == expected_hash, "unexpected model")
    meta, arch, scheme, adapter, spec, transform, expected = configuration(raw)
    weights = root/"weights.f64"
    check(weights.stat().st_size == expected, "weights length")
    model = arch.build(scheme, spec, seed=meta["model_seed"])
    check(meta["layout"] == [[name, list(a.shape)] for name, a in arrays(model)], "tensor layout")
    checksum = sha256()
    with weights.open("rb") as stream, torch.no_grad():
        for tensor in model.state_dict().values():
            data = stream.read(tensor.numel()*8)
            checksum.update(data)
            a = np.frombuffer(data, dtype="<f8").reshape(tuple(tensor.shape))
            check(np.isfinite(a).all(), "nonfinite weight")
            tensor.copy_(torch.from_numpy(a.copy()))
        check(not stream.read(1) and checksum.hexdigest() == meta["weights_sha256"], "weight checksum")
    if hasattr(model, "validate_state"):
        model.validate_state()
    return Predictor(model.eval(), scheme, adapter, spec, transform, raw)


def load_model(path, *, expected_hash=None):
    """Optionally pin the independent model identity recorded at training time."""
    try:
        return _load(directory(path), expected_hash)
    except (AttributeError, IndexError, KeyError, TypeError, OverflowError, RecursionError, RuntimeError) as exc:
        raise ValueError("Invalid model bundle structure") from exc
