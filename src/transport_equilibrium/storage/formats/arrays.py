from dataclasses import dataclass

from ..filesystem import address


@dataclass(frozen=True, slots=True)
class ArraySpec:
    dtype: str
    shape: tuple[int, ...]

    def __post_init__(self):
        if (type(self.dtype) is not str or not self.dtype or type(self.shape) is not tuple
                or any(type(n) is not int or n < 0 for n in self.shape)):
            raise ValueError("Invalid dtype or shape")

    def check(self, array):
        import numpy as np

        if (array.dtype.kind not in "iufc" or array.dtype != np.dtype(self.dtype)
                or array.shape != self.shape):
            raise ValueError(f"Expected {self}, got {array.dtype} {array.shape}")


def validate(array, spec=None):
    if array.dtype.kind not in "iufc":
        raise ValueError("Only numeric arrays are supported")
    if spec is not None:
        spec.check(array)


def names(keys, *, nested=False):
    if not keys:
        raise ValueError("Empty array collection")
    for key in keys:
        address(key, component=not nested)
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate array name")
