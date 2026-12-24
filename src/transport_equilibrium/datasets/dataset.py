"""Immutable description and lazy access to registered dataset metadata."""

from dataclasses import dataclass
from uuid import UUID

from ..core.exceptions import IdentifierError
from ..core.identifiers import ObjectId, ObjectType
from .sample import DatasetSample
from .index import DatasetIndex
from .records import DatasetReport, DatasetStatistics
from .specification import DatasetSpec


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Dataset:
    dataset_id: ObjectId
    project_id: UUID
    created_at: str
    spec: DatasetSpec
    selection_version: int
    statistics: DatasetStatistics
    report: DatasetReport
    specification_hash: str
    membership_hash: str
    dataset_hash: str
    publication_hash: str
    _index: DatasetIndex
    _project: object
    _binding: tuple
    _values: tuple

    @property
    def name(self):
        return self.spec.name

    @property
    def description(self):
        return self.spec.description

    @property
    def sample_ids(self):
        return self._index.ids

    @property
    def sample_hashes(self):
        return self._index.hashes

    @property
    def sample_count(self):
        return len(self.sample_ids)

    def __len__(self):
        return self.sample_count

    def __repr__(self):
        s = self.statistics
        name = self.name if len(self.name) <= 64 else self.name[:61] + "..."
        return (f"Dataset({self.dataset_id}, {name!r}, K={len(self)}, graphs={s.unique_graphs}, "
                f"networks={s.unique_networks}, problems={s.unique_problems})")

    def __getitem__(self, position) -> DatasetSample:
        if type(position) is not int:
            raise TypeError("Expected integer dataset position")
        if not -len(self) <= position < len(self):
            raise IndexError(position)
        from .reader import read_positions

        return read_positions(self, (position % len(self),))[0]

    def load_sample(self, sample_id) -> DatasetSample:
        if type(sample_id) is str:
            sample_id = ObjectId.parse(sample_id, expected_type=ObjectType.SAMPLE)
        elif not isinstance(sample_id, ObjectId):
            raise TypeError("Expected a canonical SMP string or ObjectId")
        elif sample_id.object_type is not ObjectType.SAMPLE:
            raise IdentifierError("Expected SMP")
        position = self.sample_ids._position(sample_id)
        if position is None:
            raise LookupError(f"{sample_id} is not a member of {self.dataset_id}")
        return self[position]

    def iter_samples(self):
        """Read one checked task per next(), without prefetching."""
        for position in range(len(self)):
            yield self[position]

    def iter_batches(self, *, batch_size=32):
        """Yield checked tuples in dataset order. No prefetch or cross-batch cache."""
        if type(batch_size) is not int:
            raise TypeError("batch_size must be an integer")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        from .reader import batches

        return batches(self, min(batch_size, len(self)))

    def iter_metadata(self, *, batch_size=1000):
        """Read a fresh registry snapshot per batch, closed before yielding."""
        from .access import iterate

        if type(batch_size) is not int:
            raise TypeError("batch_size must be an integer")
        if not 1 <= batch_size <= 2**31 - 1:
            raise ValueError("batch_size outside SQLite fetchmany range")
        return iterate(self, batch_size)
