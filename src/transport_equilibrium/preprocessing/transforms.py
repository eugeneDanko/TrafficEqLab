"""Frozen, portable state. A population standard deviation of zero uses scale one."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Transform:
    mode: str
    count: int
    center: tuple[float, ...]
    scale: tuple[float, ...]

    def __post_init__(self):
        if (self.mode not in ("identity", "standardize") or type(self.count) is not int
                or self.count < 0 or (self.mode == "identity") != (self.count == 0)
                or type(self.center) is not tuple or type(self.scale) is not tuple
                or len(self.center) != len(self.scale) or not self.center
                or any(type(x) is not float or not isfinite(x) for xs in (self.center, self.scale) for x in xs)
                or min(self.scale) <= 0):
            raise ValueError("Invalid input preprocessing state")
        if self.mode == "identity" and (any(self.center) or any(x != 1 for x in self.scale)):
            raise ValueError("Nonidentity transform")

    def apply(self, features):
        import numpy as np

        if features.shape[-1] != len(self.scale):
            raise ValueError("Feature width mismatch")
        with np.errstate(over="raise", invalid="raise"):
            result = (features-self.center)/self.scale
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite transformed inputs")
        return result


def fit(rows, width, mode):
    if mode == "identity":
        return Transform(mode, 0, (0.,)*width, (1.,)*width)
    if mode != "standardize":
        raise ValueError("Expected standardize or identity")

    import numpy as np

    mean = np.zeros(width)
    m2 = np.zeros(width)
    count = 0
    with np.errstate(over="raise", invalid="raise"):
        for features in rows:
            if features.shape != (width,):
                raise ValueError("Feature width mismatch")
            count += 1
            delta = features-mean
            mean += delta/count
            m2 += delta*(features-mean)
        if not count:
            raise ValueError("Empty train")
        scale = np.sqrt(m2/count)
    scale[scale == 0] = 1.
    return Transform(mode, count, tuple(mean.tolist()), tuple(scale.tolist()))
