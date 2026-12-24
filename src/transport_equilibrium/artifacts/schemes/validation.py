"""Strict v1 wire checks. Models owns parameter validation and normalization."""

from dataclasses import fields

from ...core.exceptions import CanonicalizationError
from ...core.hashing import canonical_bytes
from ...models import (
    EdgeArchitecture, HetGATArchitecture, HetGATScheme, MLPArchitecture,
    MLPScheme, MPNNArchitecture, RoadScheme,
)


_REGISTERED = {
    cls.name: (cls, scheme) for cls, scheme in (
        (MLPArchitecture, MLPScheme), (EdgeArchitecture, RoadScheme),
        (MPNNArchitecture, RoadScheme), (HetGATArchitecture, HetGATScheme),
    )
}


def exact_fields(data, names, section):
    if type(data) is not dict or any(type(key) is not str for key in data):
        raise ValueError(f"{section}: expected a JSON object with string keys")
    missing, extra = names - data.keys(), data.keys() - names
    if missing or extra:
        raise ValueError(f"{section}: missing {sorted(missing)}, unexpected {sorted(extra)}")


def _registered(name):
    if type(name) is not str or name not in _REGISTERED:
        raise ValueError("architecture: unknown registered name or version")
    return _REGISTERED[name]


def parameters(architecture, scheme):
    name = getattr(type(architecture), "name", None)
    arch_type, scheme_type = _registered(name)
    # All registered v1 architectures are stateless. Overrides would be lost on restore.
    if type(architecture) is not arch_type or vars(architecture):
        raise ValueError("architecture: expected an unmodified registered instance")
    if type(scheme) is not scheme_type:
        raise ValueError(f"scheme: expected {scheme_type.__name__} for {name}")
    try:
        values = {f.name: getattr(scheme, f.name) for f in fields(scheme_type)}
    except AttributeError as exc:
        raise ValueError(f"scheme: missing field {exc.name}") from exc
    if scheme_type is MLPScheme:
        if type(values["hidden_dims"]) is not tuple:
            raise ValueError("scheme.hidden_dims: expected a tuple in MLPScheme")
        values["hidden_dims"] = list(values["hidden_dims"])
    return values


def restore_pair(name, data):
    arch_type, scheme_type = _registered(name)
    exact_fields(data, {f.name for f in fields(scheme_type)}, "scheme")
    options = data.copy()
    if scheme_type is MLPScheme:
        if type(data["hidden_dims"]) is not list:
            raise ValueError("scheme.hidden_dims: expected a JSON array")
        options["hidden_dims"] = tuple(data["hidden_dims"])
    try:
        # Core enforces exact JSON scalar types and signed int64, including widths.
        original = canonical_bytes(data)
        arch = arch_type()
        scheme = arch.create_scheme(**options)
    except (CanonicalizationError, TypeError, ValueError) as exc:
        raise ValueError(f"scheme: {exc}") from exc
    if canonical_bytes(parameters(arch, scheme)) != original:
        raise ValueError("scheme: expected fully normalized parameters, including od_use")
    return arch, scheme
