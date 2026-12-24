"""Compact v1 index. Only scalar values and requested slices escape the views."""

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass

from ..core.identifiers import ObjectId, ObjectType


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class _View(Sequence):
    _buffer: bytes

    def __len__(self):
        return len(self._buffer) // self._width

    def __getitem__(self, i):
        if isinstance(i, slice):
            return tuple(self._value(item) for item in self._array[i])
        if type(i) is not int:
            raise TypeError("Expected integer position or slice")
        if not -len(self) <= i < len(self):
            raise IndexError(i)
        return self._value(self._array[i])


class _Ids(_View):
    __slots__ = ()
    _width = 8

    @property
    def _array(self):
        import numpy as np
        return np.frombuffer(self._buffer, dtype="<i8")

    @staticmethod
    def _value(number):
        return ObjectId(ObjectType.SAMPLE, int(number))

    def __contains__(self, item):
        if not isinstance(item, ObjectId) or item.object_type is not ObjectType.SAMPLE:
            return False
        return self._position(item) is not None

    def _position(self, item):
        numbers = self._array
        i = bisect_left(numbers, item.number)
        return i if i < len(self) and int(numbers[i]) == item.number else None


class _Hashes(_View):
    __slots__ = ()
    _width = 32

    @property
    def _array(self):
        import numpy as np
        return np.frombuffer(self._buffer, dtype="|u1").reshape(-1, 32)

    @staticmethod
    def _value(row):
        return row.tobytes().hex()


@dataclass(frozen=True, slots=True, eq=False, init=False)
class DatasetIndex:
    ids: _Ids
    hashes: _Hashes

    def __init__(self, numbers, hashes):
        import numpy as np

        if (numbers.dtype.str != "<i8" or numbers.ndim != 1 or not numbers.size
                or hashes.dtype.str != "|u1" or hashes.shape != (len(numbers), 32)
                or numbers[0] <= 0 or np.any(numbers[1:] <= numbers[:-1])):
            raise ValueError("Invalid dataset index")
        object.__setattr__(self, "ids", _Ids(numbers.tobytes()))
        object.__setattr__(self, "hashes", _Hashes(hashes.tobytes()))
