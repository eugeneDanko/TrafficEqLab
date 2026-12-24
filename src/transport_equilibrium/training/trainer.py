"""A small CPU training loop over batches. No model-family or storage logic."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from math import isfinite
from time import perf_counter
from uuid import UUID, uuid4

from ..pipelines.inference import Predictor, encode
from .identity import fingerprints
from .losses import LossWeights, loss_terms, number


@dataclass(frozen=True, slots=True)
class EpochResult:
    count: int
    mse: float
    load_mae: float
    balance_mae: float
    mae_smp: float
    loss: float


@dataclass(frozen=True, slots=True)
class Epoch:
    epoch: int
    train: EpochResult
    val: EpochResult


def _pass(model, data, partition, epoch, weights, optimizer=None):
    import torch

    training = optimizer is not None
    model.train(training)
    totals = {}
    seen = set()
    view = getattr(data.split, partition)
    with torch.set_grad_enabled(training):
        for batch in data.batches(partition, epoch=epoch):
            ids = batch.mapping.sample_ids
            if seen.intersection(ids):
                raise ValueError(f"Duplicate sample in {partition}")
            seen.update(ids)
            if training:
                optimizer.zero_grad(set_to_none=True)
            terms = loss_terms(model(batch.model_inputs), batch, weights)
            if training:
                terms["loss"].backward()
                if any(p.grad is None or not torch.isfinite(p.grad).all()
                       for p in model.parameters() if p.requires_grad):
                    raise ValueError("Missing or nonfinite gradients")
                optimizer.step()
            for name, value in terms.items():
                totals[name] = totals.get(name, 0.) + float(value.detach())*len(ids)
            del terms, batch
    if not seen or seen != set(view.sample_ids) or not all(map(isfinite, totals.values())):
        raise ValueError(f"Incomplete or invalid {partition}")
    return EpochResult(len(seen), **{k: v/len(seen) for k, v in totals.items()})


@dataclass(frozen=True, slots=True)
class TrainingResult:
    predictor: Predictor
    history: tuple[Epoch, ...]
    best_epoch: int
    training_id: UUID
    _snapshot: bytes

    def save(self, path):
        return self.predictor.save(path)


@dataclass(frozen=True, slots=True)
class Trainer:
    epochs: int
    learning_rate: float = .001
    weights: LossWeights = LossWeights()

    def __post_init__(self):
        if (type(self.epochs) is not int or self.epochs < 1
                or not number(self.learning_rate) or self.learning_rate <= 0
                or type(self.weights) is not LossWeights):
            raise ValueError("Invalid training settings")

    def fit(self, pipeline):
        import torch

        started = perf_counter()
        model = pipeline.build()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        history = []
        best = None
        for epoch in range(self.epochs):
            train = _pass(model, pipeline.data, "train", epoch, self.weights, optimizer)
            val = _pass(model, pipeline.data, "val", epoch, self.weights)
            history.append(Epoch(epoch, train, val))
            if best is None or val.mae_smp < history[best].val.mae_smp:
                best = epoch
                state = deepcopy(model.state_dict())
        model.load_state_dict(state)
        model.eval()
        predictor = Predictor.from_training(pipeline, model, asdict(self), [asdict(h) for h in history], best)
        training_id = uuid4()
        snapshot = encode(dict(training_id=str(training_id), model_hash=predictor.model_hash,
                               seconds=perf_counter()-started,
                               completed_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                               fingerprints=fingerprints(pipeline.data.split)))
        return TrainingResult(predictor, tuple(history), best, training_id, snapshot)
