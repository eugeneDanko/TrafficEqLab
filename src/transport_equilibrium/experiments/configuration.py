"""Validate selected CPU training settings without binding data or building a model."""

from collections.abc import Iterator
from dataclasses import asdict, fields
from inspect import signature
import re
from uuid import UUID

from ..core.exceptions import IdentifierError
from ..core.hashing import canonical_bytes
from ..core.identifiers import ObjectId, ObjectType
from ..dataloading.contracts import DataSpec
from ..evaluation import evaluate
from ..models import EdgeArchitecture, HetGATArchitecture, MLPArchitecture, MLPScheme, MPNNArchitecture
from ..pipelines import model_pipeline
from ..training import LossWeights, Trainer
from ..training.losses import number
from .records import ConfiguredCondition, DesignError, SelectedCondition, _json
from .resolver import iter_selected_conditions
from .result import CombinationResult


_ARCHITECTURES = {cls.name: cls for cls in (
    MLPArchitecture, EdgeArchitecture, MPNNArchitecture, HetGATArchitecture,
)}
_PROTOCOL = dict(optimizer="Adam", stopping="fixed_epochs", order="shuffle-train-v1",
                 selection="min_val_mae_smp_earliest")
_HASHES = ("dataset_hash", "split_hash", "publication_hash")
_TRAIN_BATCH = signature(model_pipeline.prepare_model).parameters["batch_size"].default
_EVALUATION = {key: signature(evaluate).parameters[key].default
               for key in ("partition", "batch_size", "balance_atol", "balance_rtol")}


def _paths(obj, prefix=""):
    """Report input paths at leaf granularity, including explicit empty objects."""
    for name, value in obj.items():
        field = f"{prefix}.{name}" if prefix else name
        if isinstance(value, dict) and value:
            yield from _paths(value, field)
        else:
            yield field


def _record(obj):
    return {key: _json(value) for key, value in asdict(obj).items()}


class _Configuration:
    def __init__(self, source):
        self.origin = source["origin"]
        self.raw = source["condition"]
        self.automatic = {}

    def error(self, reason, field, detail):
        return DesignError("configure", reason, field=field, detail=detail,
                           case_index=self.origin["case_index"], result_ref=self.origin["result_ref"],
                           group_path=self.origin["group_path"])

    def section(self, obj, prefix, allowed, required=()):
        if type(obj) is not dict:
            raise self.error("invalid_type", prefix, "Expected a JSON object")
        base = prefix + "." if prefix else ""
        for key in obj:
            if key not in allowed:
                raise self.error("unknown_field", base + key, "Unknown configuration field")
        for key in required:
            if key not in obj:
                raise self.error("missing_field", base + key, "Required configuration field")
        return obj

    def real(self, value, field):
        if not number(value):
            raise self.error("invalid_number", field, "Expected a finite real number")
        converted = float(value)
        if converted != value:
            raise self.error("precision_loss", field, "Integer is not exactly representable in float64")
        return converted if converted else 0.0

    def batch_size(self, value, field):
        if type(value) is not int or value <= 0:
            raise self.error("invalid_batch_size", field, "Expected positive batch_size")
        return value

    def data(self):
        data = self.section(self.raw["data"], "data", ("split_id", "dataset_id", "project_id", *_HASHES),
                            required=("split_id",))
        for key, kind in (("split_id", ObjectType.SPLIT), ("dataset_id", ObjectType.DATASET)):
            if key in data:
                try:
                    ObjectId.parse(data[key], expected_type=kind)
                except IdentifierError as exc:
                    raise self.error("invalid_id", "data." + key, str(exc)) from exc
        if "project_id" in data:
            uid = data["project_id"]
            if type(uid) is not str:
                raise self.error("invalid_type", "data.project_id", "Expected UUID string")
            try:
                parsed = UUID(uid)
            except ValueError as exc:
                raise self.error("invalid_id", "data.project_id", str(exc)) from exc
            if str(parsed) != uid:
                raise self.error("invalid_id", "data.project_id", "Expected canonical UUID")
        for key in _HASHES:
            if key in data and (type(data[key]) is not str or not re.fullmatch("[0-9a-f]{64}", data[key])):
                raise self.error("invalid_hash", "data." + key, "Expected lowercase SHA-256")
        return data

    def scheme(self, arch, raw):
        allowed = {f.name for f in fields(getattr(arch, "scheme_type", MLPScheme))}
        options = self.section(raw, "model.scheme", allowed).copy()
        if "hidden_dims" in options:
            if type(options["hidden_dims"]) is not list:
                raise self.error("invalid_type", "model.scheme.hidden_dims", "Expected a JSON array")
            options["hidden_dims"] = tuple(options["hidden_dims"])
        try:
            scheme = arch.create_scheme(**options)
        except ValueError as exc:
            # Some owner errors cover several fields. Recheck supplied parameters
            # against the same defaults to locate the invalid field without a parser
            # for human-readable exception strings.
            for key, value in options.items():
                try:
                    arch.create_scheme(**{key: value})
                except ValueError:
                    raise self.error("invalid_scheme", "model.scheme." + key, str(exc)) from exc
            field = "model.scheme.od_use" if "od_use" in options else "model.scheme"
            raise self.error("invalid_scheme", field, str(exc)) from exc
        if "od_use" in options and options["od_use"] != scheme.od_use:
            self.automatic["model.scheme.od_use"] = dict(requested=options["od_use"], resolved=scheme.od_use)
        return scheme

    def model(self):
        raw = self.section(self.raw["model"], "model", ("architecture", "adapter", "scheme"),
                           required=("architecture",))
        name = raw["architecture"]
        if type(name) is not str or name not in _ARCHITECTURES:
            raise self.error("unknown_architecture", "model.architecture", "Expected a registered architecture")
        arch = _ARCHITECTURES[name]()
        scheme = self.scheme(arch, raw.get("scheme", {}))
        requirements = arch.get_requirements(scheme)
        output = arch.get_output_spec(scheme)
        requested = raw.get("adapter", "AUTO")
        if requested == "AUTO":
            adapter = model_pipeline.resolve(arch, scheme, model_pipeline.AUTO)
            self.automatic["model.adapter"] = dict(requested=requested, resolved=adapter.name)
        elif requested == requirements.adapter:
            adapter = model_pipeline.resolve(arch, scheme, arch.get_default_adapter(scheme))
        else:
            raise self.error("invalid_adapter", "model.adapter", f"Expected AUTO or {requirements.adapter}")
        if "preprocessing" in self.raw and type(self.raw["preprocessing"]) is not str:
            raise self.error("invalid_type", "preprocessing", "Expected a string")
        try:
            mode = model_pipeline._preprocessing_mode(getattr(arch, "spec_type", DataSpec),
                                                      self.raw.get("preprocessing"))
        except ValueError as exc:
            raise self.error("invalid_preprocessing", "preprocessing", str(exc)) from exc
        model = dict(architecture=name, scheme=_record(scheme), adapter=adapter.name)
        return model, mode, _record(requirements), _record(output)

    def training(self):
        raw = self.section(self.raw["training"], "training",
                           ("epochs", "learning_rate", "batch_size", "loss", *_PROTOCOL), required=("epochs",))
        for key, expected in _PROTOCOL.items():
            if raw.get(key, expected) != expected:
                raise self.error("unsupported_protocol", "training." + key, f"Expected {expected}")
        batch = self.batch_size(raw.get("batch_size", _TRAIN_BATCH), "training.batch_size")
        supplied = self.section(raw.get("loss", {}), "training.loss", {f.name for f in fields(LossWeights)})
        weights = {k: self.real(v, "training.loss." + k) for k, v in supplied.items()}
        try:
            loss = LossWeights(**weights)
        except ValueError as exc:
            path = next(("training.loss." + k for k, v in weights.items() if v < 0), "training.loss")
            raise self.error("invalid_loss", path, str(exc)) from exc
        options = {}
        if "learning_rate" in raw:
            options["learning_rate"] = self.real(raw["learning_rate"], "training.learning_rate")
        epochs = raw["epochs"]
        try:
            trainer = Trainer(epochs=epochs, weights=loss, **options)
        except ValueError as exc:
            key = "epochs" if type(epochs) is not int or epochs < 1 else "learning_rate"
            raise self.error("invalid_training", "training." + key, str(exc)) from exc
        return dict(epochs=trainer.epochs, learning_rate=trainer.learning_rate, batch_size=batch,
                    loss=asdict(trainer.weights), **_PROTOCOL)

    def evaluation(self):
        raw = self.section(self.raw.get("evaluation", {}), "evaluation", _EVALUATION)
        settings = _EVALUATION | raw
        if settings["partition"] not in ("train", "val", "test"):
            raise self.error("invalid_partition", "evaluation.partition", "Expected train, val or test")
        self.batch_size(settings["batch_size"], "evaluation.batch_size")
        # Same bounds as SolverSettings, without importing the numerical solver.
        for key in ("balance_atol", "balance_rtol"):
            x = self.real(settings[key], "evaluation." + key)
            if x < 0 or (key == "balance_rtol" and x >= 1):
                raise self.error("invalid_tolerance", "evaluation." + key, "Invalid balance tolerance")
            settings[key] = x
        return settings

    def build(self):
        self.section(self.raw, "", ("data", "model", "preprocessing", "training", "evaluation"),
                     required=("data", "model", "training"))
        data = self.data()
        model, mode, requirements, output = self.model()
        training = self.training()
        evaluation = self.evaluation()
        condition = dict(data=data, model=model, preprocessing=mode, training=training, evaluation=evaluation)
        explicit = set(_paths(self.raw))
        origin = dict(self.origin, explicit=sorted(explicit), defaults=sorted(set(_paths(condition)) - explicit),
                      automatic=self.automatic)
        # Derived contracts are not user settings and cannot grant permission.
        model.update(requirements=requirements, output=output)
        evaluation["requires_test_approval"] = evaluation["partition"] == "test"
        return ConfiguredCondition(canonical_bytes(dict(origin=origin, condition=condition)))


def _configure(selected: SelectedCondition) -> ConfiguredCondition:
    return _Configuration(selected.to_dict()).build()


def iter_configured_conditions(result: CombinationResult, *, limit: int | None = None) -> Iterator[ConfiguredCondition]:
    """Normalize only requested cases. Data compatibility remains unverified."""
    return (_configure(row) for row in iter_selected_conditions(result, limit=limit))
