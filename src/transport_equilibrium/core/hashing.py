"""Каноническое представление v1 и SHA-256 разных назначений."""

import hashlib
import json
import re
from pathlib import Path

from .exceptions import CanonicalizationError, FileHashError, HashingError
from .versions import CANONICAL_PROTOCOL, require_protocol, validate_schema_version

_BLOCK_SIZE = 1024 * 1024
_DOMAIN = re.compile(r"[a-z][a-z0-9_-]*")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as stream:
            while block := stream.read(_BLOCK_SIZE):
                digest.update(block)
    except (OSError, ValueError, TypeError) as exc:
        raise FileHashError(f"Не удалось прочитать {path!r}: {exc}") from exc
    return digest.hexdigest()


def _validate(value, ancestors):
    kind = type(value)
    if value is None or kind in (bool, float, str):
        return
    if kind is int:
        if not -(2**63) <= value < 2**63:
            raise CanonicalizationError("Целое вне диапазона int64")
        return
    if kind not in (dict, list):
        raise CanonicalizationError(f"Недопустимый тип {kind.__name__}")
    if id(value) in ancestors:
        raise CanonicalizationError("Циклическая структура")
    ancestors.add(id(value))
    if kind is dict:
        if any(type(key) is not str for key in value):
            raise CanonicalizationError("Ключи словаря должны быть строками")
        value_items = value.values()
    else:
        value_items = value
    for item in value_items:
        _validate(item, ancestors)
    ancestors.remove(id(value))


def canonical_bytes(value: object, *, protocol: int = CANONICAL_PROTOCOL) -> bytes:
    require_protocol("canonical", protocol)
    try:
        _validate(value, set())
    except RecursionError as exc:
        raise CanonicalizationError("Слишком глубокая вложенность") from exc
    return _encode(value)


def _encode(value):
    try:
        return json.dumps(
            value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise CanonicalizationError(f"Ошибка кодирования UTF-8 JSON: {exc}") from exc


def _digest(kind, domain, payload, version, protocol):
    if type(domain) is not str or not _DOMAIN.fullmatch(domain):
        raise HashingError(f"Недопустимый домен {domain!r}")
    validate_schema_version(version)
    envelope = {
        "domain": domain, "kind": kind, "payload": payload, "protocol": protocol, "version": version,
    }
    # Для seed родитель и индексы отдельно проверены в randomness.
    if kind == "seed":
        require_protocol("canonical", protocol)
        data = _encode(envelope)
    else:
        data = canonical_bytes(envelope, protocol=protocol)
    return hashlib.sha256(data).digest()


def content_hash(domain: str, payload: object, *, version: int = 1,
                 protocol: int = CANONICAL_PROTOCOL) -> str:
    return _digest("content", domain, payload, version, protocol).hex()


def computation_key(domain: str, payload: object, *, version: int = 1,
                    protocol: int = CANONICAL_PROTOCOL) -> str:
    return _digest("computation", domain, payload, version, protocol).hex()
