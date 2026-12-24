"""One CPU conversion per buffer. The forward interface excludes labels and IDs."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class ModelInputs:
    features: torch.Tensor
    capacity: torch.Tensor
    active: torch.Tensor
    road_features: torch.Tensor | None = None
    tail: torch.Tensor | None = None
    head: torch.Tensor | None = None
    od: torch.Tensor | None = None
    volume: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class Mapping:
    sample_ids: tuple
    edge_ids: torch.Tensor
    node_ptr: tuple
    road_ptr: tuple
    od_ptr: tuple = ()


@dataclass(frozen=True, slots=True)
class TensorBatch:
    model_inputs: ModelInputs
    mapping: Mapping
    tail: torch.Tensor
    head: torch.Tensor
    balance: torch.Tensor
    targets: torch.Tensor | None


def convert(data, *, sample_ids=(), targets=None):
    k = len(data.road_ptr)-1
    truth = None
    if targets is not None:
        if len(sample_ids) != k or len(set(sample_ids)) != k or len(targets) != k:
            raise ValueError("Target membership mismatch")
        for j, t in enumerate(targets):
            if (t.shape != (data.road_ptr[j+1]-data.road_ptr[j],) or t.dtype.kind not in "iuf"
                    or not np.isfinite(t).all() or (t < 0).any()):
                raise ValueError("Expected finite nonnegative physical flow per directed arc")
        truth = torch.from_numpy(np.concatenate(targets, dtype=np.float64))
    mapping = Mapping(sample_ids, torch.from_numpy(data.edge_ids), data.node_ptr, data.road_ptr, data.od_ptr)
    tail, head = torch.from_numpy(data.tail), torch.from_numpy(data.head)
    graph = data.road_features is not None
    inputs = ModelInputs(torch.from_numpy(data.features), torch.from_numpy(data.capacity),
                         torch.from_numpy(data.active),
                         torch.from_numpy(data.road_features) if graph else None,
                         tail if graph else None, head if graph else None,
                         torch.from_numpy(data.od) if data.od is not None else None,
                         torch.from_numpy(data.volume) if data.volume is not None else None)
    return TensorBatch(inputs, mapping, tail, head, torch.from_numpy(data.balance), truth)
