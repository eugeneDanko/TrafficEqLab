"""Standalone CPU prediction from an explicit network and demand. No Trainer import."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import platform

from ..dataloading.contracts import SampleInputs


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def arrays(model):
    for name, value in model.state_dict().items():
        yield name, value.detach().cpu().contiguous().numpy().astype("<f8", copy=False)


def state_hash(model):
    digest = sha256()
    for _, array in arrays(model):
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


@dataclass(frozen=True, slots=True, eq=False)
class Predictor:
    model: object
    scheme: object
    adapter: object
    data_spec: object
    transform: object
    _description: bytes

    @property
    def metadata(self):
        return json.loads(self._description)

    @property
    def model_hash(self):
        return sha256(self._description).hexdigest()

    @classmethod
    def from_training(cls, pipeline, model, config, history, best):
        import numpy as np
        import torch

        d = pipeline.data
        actual = getattr(d.adapter, "actual", d.adapter)
        source = d.split.registration.to_dict()
        source.pop("reused")
        meta = dict(
            format_version=1, architecture=pipeline.architecture.name, scheme=asdict(pipeline.scheme),
            adapter=dict(format=d.adapter.name, implementation=f"{type(actual).__module__}.{type(actual).__qualname__}"),
            data_spec=asdict(d.spec), transform=asdict(d.transform), source=source,
            model_seed=pipeline.seed, sampler=asdict(d.sampler), order="shuffle-train-v1",
            training=config, optimizer="Adam", stopping="fixed_epochs", best_epoch=best,
            selection="min_val_mae_smp_earliest", history=history,
            units=dict(mse="(veh/h)^2", load_mae="1", balance_mae="veh/h", mae_smp="veh/h"),
            versions=dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                          package=version("transport-equilibrium")),
            layout=[[name, list(a.shape)] for name, a in arrays(model)],
            weights_sha256=state_hash(model))
        return cls(model, pipeline.scheme, d.adapter, d.spec, d.transform, encode(meta))

    def predict(self, network, demand):
        return self.predict_inputs(SampleInputs.from_network(network, demand))

    def predict_inputs(self, inputs):
        import torch
        from ..dataloading.torch_backend import convert

        batch = convert(self.adapter.collate((inputs,), self.data_spec, self.transform))
        self.model.eval()
        with torch.no_grad():
            flow = self.model(batch.model_inputs)
            if flow.shape != batch.mapping.edge_ids.shape or not torch.isfinite(flow).all():
                raise ValueError("Invalid physical output")
            return flow.cpu().numpy().copy()

    def save(self, path):
        from .bundle import save
        return save(self, path)
