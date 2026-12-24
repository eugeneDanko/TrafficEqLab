"""Numeric HDF5 datasets with direct row selection."""

from contextlib import contextmanager

from .arrays import names, validate


def write_hdf5(path, arrays, *, attrs=None):
    import h5py

    names(arrays.keys(), nested=True)
    for array in arrays.values():
        validate(array)
    with h5py.File(path, "x") as file:
        for key, array in sorted(arrays.items()):
            file.create_dataset(key, data=array, track_times=False)
        for key, value in sorted((attrs or {}).items()):
            file.attrs[key] = value


def _datasets(file, specs, required, *, exact=False):
    import h5py

    if not set(required) <= set(file.attrs):
        raise ValueError("Missing HDF5 attributes")
    datasets = {}
    seen = {file.id}

    def visit(group):
        for key in group:
            if not isinstance(group.get(key, getlink=True), h5py.HardLink):
                raise ValueError("External and soft links are forbidden")
            obj = group[key]
            if obj.id in seen:
                raise ValueError("Aliased HDF5 object")
            seen.add(obj.id)
            if isinstance(obj, h5py.Group):
                if exact and not any(k.startswith(obj.name[1:] + "/") for k in specs):
                    raise ValueError(f"Unexpected HDF5 group {obj.name}")
                visit(obj)
            elif isinstance(obj, h5py.Dataset) and not obj.is_virtual and not obj.external:
                name = obj.name[1:]
                validate(obj, specs.get(name))
                datasets[name] = obj
            else:
                raise ValueError("Expected self-contained numeric dataset")

    visit(file)
    names(datasets.keys(), nested=True)
    if exact and specs.keys() != datasets.keys():
        raise ValueError("Unexpected HDF5 datasets")
    if not specs.keys() <= datasets.keys():
        raise ValueError("Missing HDF5 datasets")
    return datasets


def check_hdf5(path, *, specs=None, required=()):
    import h5py

    with h5py.File(path, "r") as file:
        for dataset in _datasets(file, specs or {}, required).values():
            if dataset.ndim == 0:
                dataset[()]
            else:
                for index in range(dataset.shape[0]):
                    dataset[index]


def read_hdf5(path, *, specs=None, required=()):
    import h5py

    with h5py.File(path, "r") as file:
        return {key: ds[()] for key, ds in _datasets(file, specs or {}, required).items()}


@contextmanager
def _row_reader(path, *, specs, required=(), exact=False, check_attrs=None):
    """Validate once and allow direct, bounded reads while the file is open."""
    import h5py

    with h5py.File(path, "r") as file:
        if check_attrs is not None:
            check_attrs(file.attrs)
        datasets = _datasets(file, specs, required, exact=exact)

        def read(index):
            if type(index) is not int or index < 0:
                raise ValueError("Expected a nonnegative row index")
            if any(not datasets[key].ndim or index >= datasets[key].shape[0] for key in specs):
                raise IndexError(index)
            return {key: datasets[key][index] for key in specs}

        def usable():
            return bool(file.id.valid and all(ds.id.valid for ds in datasets.values()))

        read.usable = usable
        try:
            yield read
        finally:
            # An exception traceback can retain the reader closure after file close.
            # Release the dataset wrappers and their cached HDF5 datatype IDs now.
            datasets.clear()


def read_hdf5_row(path, index, *, specs, required=(), exact=False):
    if type(index) is not int or index < 0 or not specs:
        raise ValueError("Expected a nonnegative row index and array specifications")
    with _row_reader(path, specs=specs, required=required, exact=exact) as read:
        return read(index)
