"""Deterministic bounded reads. Only the epoch's index permutation is materialized."""

from dataclasses import dataclass
import random

from .contracts import SampleInputs


def uint64(value):
    if type(value) is not int or not 0 <= value < 2**64:
        raise ValueError("Expected uint64 seed or epoch")
    return value


@dataclass(frozen=True, slots=True)
class Sampler:
    batch_size: int
    seed: int

    def __post_init__(self):
        uint64(self.seed)
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("Expected positive batch_size")

    def positions(self, view, epoch):
        uint64(epoch)
        positions = range(len(view))
        if view.partition == "train":
            positions = list(positions)
            random.Random((self.seed << 64) | epoch).shuffle(positions)
        for start in range(0, len(view), self.batch_size):
            yield tuple(positions[start:start+self.batch_size])


def safe_inputs(sample):
    return SampleInputs.from_network(sample.network, sample.demand)


@dataclass(frozen=True, slots=True)
class DataModule:
    split: object
    sampler: Sampler
    adapter: object
    spec: object
    transform: object

    def batches(self, partition, *, epoch=0):
        if partition not in ("train", "val", "test"):
            raise ValueError("Unknown partition")
        view = getattr(self.split, partition)
        if view.partition != partition or view.registration != self.split.registration:
            raise ValueError("Wrong partition")
        for indices in self.sampler.positions(view, epoch):
            samples = view.read_positions(indices)
            ids = tuple(s.sample_id for s in samples)
            if ids != tuple(view.sample_ids[i] for i in indices):
                raise ValueError("Sample order mismatch")
            encoded = self.adapter.collate(tuple(safe_inputs(s) for s in samples), self.spec, self.transform)
            targets = tuple(s.equilibrium_flow for s in samples)
            from .torch_backend import convert
            result = convert(encoded, sample_ids=ids, targets=targets)
            del samples, encoded, targets
            yield result
            del result
