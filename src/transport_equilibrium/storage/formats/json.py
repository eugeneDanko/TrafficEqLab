"""Strict UTF-8 JSON with deterministic bytes."""

import json
import math
from pathlib import Path


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key}")
        result[key] = value
    return result


def _validate(value):
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("JSON object keys must be strings")
            key.encode()
            _validate(item)
    elif type(value) is list:
        for item in value:
            _validate(item)
    elif type(value) is str:
        value.encode()
    elif type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Non-finite JSON number")
    elif value is not None and type(value) not in (int, bool):
        raise ValueError("Not a JSON value")


def encode(value):
    _validate(value)
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode()


def decode(data):
    value = json.loads(data.decode("utf-8"), object_pairs_hook=_pairs)
    _validate(value)
    return value


def read_json(path, *, required=None):
    value = decode(Path(path).read_bytes())
    if required is not None and (type(value) is not dict or not set(required) <= value.keys()):
        raise ValueError(f"Expected JSON fields: {required}")
    return value


def write_json(path, value):
    data = encode(value)
    with Path(path).open("xb") as stream:
        stream.write(data)
