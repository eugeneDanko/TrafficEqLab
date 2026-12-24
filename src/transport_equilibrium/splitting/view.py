"""Immutable sparse views over a published Dataset."""

from bisect import bisect_left
from dataclasses import dataclass

from ..core.exceptions import IdentifierError
from ..core.identifiers import ObjectId, ObjectType as T


def _size(n):
    if type(n) is not int:
        raise TypeError("Expected integer batch_size")
    if n <= 0:
        raise ValueError("Expected positive batch_size")
    return n


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class DatasetView:
    _source: object
    partition: str
    positions: tuple[int, ...]

    @property
    def registration(self):
        return self._source.registration

    @property
    def split_id(self):
        return self._source.operation.object_id

    @property
    def dataset_id(self):
        return self._source.dataset.dataset_id

    @property
    def sample_ids(self):
        return self._source.preview.partitions[self.partition]

    def __len__(self):
        return len(self.positions)

    def __repr__(self):
        return f"DatasetView({self.split_id}, {self.partition}, K={len(self)})"

    def __getitem__(self, position):
        if type(position) is not int:
            raise TypeError("Expected integer view position")
        if not -len(self) <= position < len(self):
            raise IndexError(position)
        return self._source.read(self, position % len(self), 1, metadata=False)[0]

    def load_sample(self, sample_id):
        if type(sample_id) is str:
            sample_id = ObjectId.parse(sample_id, expected_type=T.SAMPLE)
        elif type(sample_id) is not ObjectId:
            raise TypeError("Expected a canonical SMP string or ObjectId")
        elif sample_id.object_type is not T.SAMPLE:
            raise IdentifierError("Expected SMP")
        i = bisect_left(self.sample_ids, sample_id.number, key=lambda x: x.number)
        if i >= len(self) or self.sample_ids[i] != sample_id:
            raise LookupError(f"{sample_id} outside {self.split_id}/{self.partition}")
        return self[i]

    def read_positions(self, positions):
        """Read distinct, nonnegative local indices in request order. Empty gives ()."""
        if isinstance(positions, (str, bytes, bytearray, set, frozenset, dict)):
            raise TypeError("Expected ordered local indices")
        indices = {}
        for j in positions:
            if type(j) is not int:
                raise TypeError("Expected integer view position")
            if not 0 <= j < len(self):
                raise IndexError(j)
            if j in indices:
                raise ValueError(f"Duplicate view position {j}")
            indices[j] = None
        return self._source.read_selected(self, tuple(indices), metadata=False) if indices else ()

    def iter_samples(self):
        for i in range(len(self)):
            yield self[i]

    def _batches(self, size, metadata):
        for start in range(0, len(self), size):
            yield self._source.read(self, start, size, metadata=metadata)

    def iter_batches(self, *, batch_size=32):
        return self._batches(min(_size(batch_size), len(self)), False)

    def iter_metadata(self, *, batch_size=1000):
        if _size(batch_size) > 2**31-1:
            raise ValueError("batch_size outside SQLite range")
        return self._metadata(batch_size)

    def _metadata(self, size):
        for batch in self._batches(size, True):
            yield from batch
            del batch
