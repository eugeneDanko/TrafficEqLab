"""Numeric NumPy files. No pickle."""

from pathlib import Path
from zipfile import ZipFile

from .arrays import names, validate


def write_npy(path, array):
    import numpy as np

    validate(array)
    with Path(path).open("xb") as stream:
        np.save(stream, array, allow_pickle=False)


def read_npy(path, *, spec=None):
    import numpy as np

    with Path(path).open("rb") as stream:
        result = np.lib.format.read_array(stream, allow_pickle=False)
        if stream.read(1):
            raise ValueError("Trailing NPY data")
    validate(result, spec)
    return result


def _npz_field(name, array, spec):
    if array.dtype.kind == "U":
        import numpy as np

        if (name not in ("schema_version", "graph_id", "bpr_id") or spec is None
                or spec.shape != () or array.shape != () or array.dtype != np.dtype(spec.dtype)
                or not array.item() or "\0" in array.item()):
            raise ValueError(f"Undeclared or invalid NPZ metadata: {name}")
    else:
        validate(array, spec)


def write_npz(path, arrays, *, specs=None):
    import numpy as np

    names(arrays.keys())
    specs = specs or {}
    if not specs.keys() <= arrays.keys():
        raise ValueError("Missing arrays")
    for name, array in arrays.items():
        _npz_field(name, array, specs.get(name))
    with Path(path).open("xb") as stream, ZipFile(stream, "w") as archive:
        for name, array in sorted(arrays.items()):
            with archive.open(name + ".npy", "w", force_zip64=True) as entry:
                np.save(entry, array, allow_pickle=False)


def read_npz(path, *, specs=None):
    import numpy as np

    specs = specs or {}
    result = {}
    with ZipFile(path) as archive:
        files = archive.namelist()
        if any(not name.endswith(".npy") for name in files):
            raise ValueError("Non-NPY entry")
        keys = [name[:-4] for name in files]
        names(keys)
        if not specs.keys() <= set(keys):
            raise ValueError("Missing arrays")
        for key in keys:
            with archive.open(key + ".npy") as entry:
                array = np.lib.format.read_array(entry, allow_pickle=False)
                if entry.read(1):
                    raise ValueError("Trailing NPY data")
                _npz_field(key, array, specs.get(key))
                result[key] = array
    return result
