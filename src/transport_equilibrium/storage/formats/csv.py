"""CSV with unique, nonempty headings and rectangular rows."""

import csv
from pathlib import Path


def _header(names, required=()):
    if (not names or any(type(n) is not str or not n.strip() for n in names)
            or len(set(names)) != len(names) or not set(required) <= set(names)):
        raise ValueError(f"Invalid CSV header: {names}")


def read_csv(path, *, required=()):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, None)
        _header(header, required)
        return [dict(zip(header, row, strict=True)) for row in reader]


def write_csv(path, rows, *, header):
    _header(header)
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        for row in rows:
            if row.keys() != set(header):
                raise ValueError("CSV fields differ from header")
            writer.writerow(row)
