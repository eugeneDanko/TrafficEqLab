"""Immutable scheme descriptions, independent of data, training and weights."""

from dataclasses import dataclass
import json
from types import MappingProxyType

from ...core.hashing import canonical_bytes, content_hash
from .validation import exact_fields, parameters, restore_pair


@dataclass(frozen=True, slots=True, init=False)
class SchemeDescriptor:
    format_version: int
    architecture: str
    _scheme_json: bytes

    def __init__(self, format_version: int, architecture: str, scheme: dict):
        if type(format_version) is not int or format_version != 1:
            raise ValueError("format_version: expected integer 1")
        arch, restored = restore_pair(architecture, scheme)
        object.__setattr__(self, "format_version", format_version)
        object.__setattr__(self, "architecture", architecture)
        object.__setattr__(self, "_scheme_json", canonical_bytes(parameters(arch, restored)))

    @property
    def scheme(self):
        """Read-only parameters, with the native tuple for Flat MLP widths."""
        values = json.loads(self._scheme_json)
        if "hidden_dims" in values:
            values["hidden_dims"] = tuple(values["hidden_dims"])
        return MappingProxyType(values)

    @property
    def scheme_hash(self) -> str:
        return content_hash("scheme", self.to_dict(), version=1)

    def to_dict(self) -> dict:
        return dict(format_version=self.format_version, architecture=self.architecture,
                    scheme=json.loads(self._scheme_json))

    @classmethod
    def from_dict(cls, data: dict) -> "SchemeDescriptor":
        exact_fields(data, {"format_version", "architecture", "scheme"}, "descriptor")
        return cls(**data)

    def restore(self):
        """Create a fresh registered architecture and scheme without allocating weights."""
        return restore_pair(self.architecture, json.loads(self._scheme_json))


def describe_scheme(architecture, scheme) -> SchemeDescriptor:
    """Describe a registered instance and its complete, effective scheme."""
    data = parameters(architecture, scheme)
    return SchemeDescriptor(1, architecture.name, data)
