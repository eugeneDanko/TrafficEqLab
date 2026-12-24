import hashlib
from enum import IntEnum
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from transport_equilibrium.core.exceptions import (
    CanonicalizationError, FileHashError, HashingError, VersionError,
)
from transport_equilibrium.core.hashing import (
    canonical_bytes, computation_key, content_hash, file_sha256,
)

CONTENT = "89707c2a34503966cf7c629d178ca2f8a97836612eb743e0a95c159188a65ec6"
COMPUTATION = "7e8f8df49681aabc76157048a07b9135903c9f3ef73b2792c5d6d879e45fca08"


def test_vectors():
    payload = {"b": "ёж", "a": [1, 1.0, True, None]}
    assert canonical_bytes(payload) == '{"a":[1,1.0,true,null],"b":"ёж"}'.encode("utf-8")
    assert content_hash("example", payload) == CONTENT
    assert computation_key("example", payload) == COMPUTATION
    assert content_hash("example", payload, version=2) != CONTENT
    assert content_hash("example-2_x", payload) != CONTENT


def test_canonical_rules():
    shared = [1]
    assert canonical_bytes([shared, shared]) == b"[[1],[1]]"
    assert canonical_bytes({"x": {"b": 0, "a": 1}}) == canonical_bytes({"x": {"a": 1, "b": 0}})
    assert canonical_bytes("ё") != canonical_bytes("е\u0308")
    assert len({canonical_bytes(x) for x in (1, 1.0, True, 0.0, -0.0)}) == 5
    assert len({content_hash("x", x) for x in ([1, 2], [2, 1], [1, 2, 2])}) == 3
    assert canonical_bytes([-(2**63), 2**63 - 1]) == b"[-9223372036854775808,9223372036854775807]"


class Number(IntEnum):
    ONE = 1


class Label(str):
    pass


@pytest.mark.parametrize("bad", [
    (), set(), b"abc", Path("test"), object(), {1: "x"}, {Label("x"): 1}, Label("x"),
    Number.ONE, -(2**63) - 1, 2**63, float("nan"), float("inf"), -float("inf"), "\ud800",
    {"parent": 2**63}, {"kind": "seed", "payload": {"parent": 2**64 - 1}},
])
def test_bad_structure(bad):
    with pytest.raises(CanonicalizationError):
        canonical_bytes(bad)
    for function in (content_hash, computation_key):
        with pytest.raises(CanonicalizationError):
            function("child", bad)


def test_cycle():
    values = []
    values.append({"loop": values})
    with pytest.raises(CanonicalizationError):
        canonical_bytes(values)


@pytest.mark.parametrize("bad", ["", "A", "ё", "-a", "1a", "aa.b", "a\n", None])
def test_invalid_domain(bad):
    with pytest.raises(HashingError):
        content_hash(bad, {})


def test_invalid_versions():
    with pytest.raises(VersionError):
        canonical_bytes(None, protocol=2)
    for function in (content_hash, computation_key):
        with pytest.raises(VersionError):
            function("example", [], protocol=2)
        with pytest.raises(VersionError):
            function("example", [], version=True)


def test_files():
    with TemporaryDirectory() as temp:
        path = Path(temp) / "контроль.bin"
        with pytest.raises(FileHashError, match="контроль.bin") as error:
            file_sha256(path)
        assert isinstance(error.value.__cause__, FileNotFoundError)
        for data in (b"", b"abc", b"x" * (2**20 + 17)):
            path.write_bytes(data)
            assert file_sha256(path) == hashlib.sha256(data).hexdigest()
        path.write_bytes(data[:-1] + b"y")
        assert file_sha256(str(path)) != hashlib.sha256(data).hexdigest()


def test_bounded_read(monkeypatch):
    sizes = []

    class Reader(BytesIO):
        def read(self, size=-1):
            sizes.append(size)
            return super().read(size)

    stream = Reader(b"x" * (2**20 + 1))
    monkeypatch.setattr(Path, "open", lambda self, mode: stream)
    file_sha256("sample")
    assert len(sizes) >= 3
    assert all(0 < size <= 2**20 for size in sizes)
