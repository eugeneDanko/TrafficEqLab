"""Воспроизводимые адреса операций без глобального генератора."""

from .exceptions import CanonicalizationError, SeedError
from .hashing import _digest
from .versions import CANONICAL_PROTOCOL, SEED_PROTOCOL, require_protocol


def _seed_digest(parent, path, version, protocol):
    require_protocol("seed", version)
    if type(parent) is not int or not 0 <= parent < 2**64:
        raise SeedError("parent должен быть целым числом в диапазоне uint64")
    if type(path) is not list or not path:
        raise SeedError("path должен быть непустым списком")
    steps = path.copy()
    for index, step in enumerate(steps):
        if type(step) is str and step.strip():
            continue
        if type(step) is int and 0 <= step < 2**63:
            continue
        raise SeedError(f"path[{index}]: требуется непустая метка или неотрицательный индекс int64")
    try:
        return _digest("seed", "child", {"parent": parent, "path": steps}, version, protocol)
    except CanonicalizationError as exc:
        raise SeedError(f"Не удалось закодировать path: {exc}") from exc


def child_seed(
    parent: int,
    path: list[str | int],
    *,
    version: int = SEED_PROTOCOL,
    protocol: int = CANONICAL_PROTOCOL,
) -> int:
    """Вернуть первые 64 бита SHA-256 адреса в порядке big-endian."""
    return int.from_bytes(_seed_digest(parent, path, version, protocol)[:8], "big")
