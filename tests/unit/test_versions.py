import pytest

from transport_equilibrium.core.exceptions import UnsupportedVersionError, VersionError
from transport_equilibrium.core.versions import (
    require_algorithm,
    require_protocol,
    require_schema_version,
    validate_algorithm_version,
    validate_schema_version,
)


def test_versions():
    assert validate_schema_version(1) == 1
    assert validate_algorithm_version("0.0.0") == "0.0.0"
    assert validate_algorithm_version("10.0.23") == "10.0.23"
    require_algorithm("model", "1.0.0", expected_name="model", expected_version="1.0.0")
    require_schema_version("graph", 1, {1, 3})
    with pytest.raises(UnsupportedVersionError, match=r"graph.*2.*1.*3"):
        require_schema_version("graph", 2, {1, 3})


@pytest.mark.parametrize("bad", [True, False, 0, -1, 1.0, "1", None])
def test_bad_schema(bad):
    with pytest.raises(VersionError):
        validate_schema_version(bad)
    with pytest.raises(VersionError):
        require_schema_version("graph", 1, [1, bad])
    with pytest.raises(VersionError):
        require_schema_version("graph", bad, [1])


@pytest.mark.parametrize("bad", ["1", "1.0", "01.0.0", "1.00.0", "1.0.00", "1.0.0-dev",
                                 "1.0.０", "1.0.0\n", " 1.0.0", "-1.0.0", True, 1])
def test_bad_algorithm_version(bad):
    with pytest.raises(VersionError):
        validate_algorithm_version(bad)


@pytest.mark.parametrize("name,version", [("other", "1.0.0"), ("model", "1.0.1")])
def test_incompatible_algorithm(name, version):
    with pytest.raises(UnsupportedVersionError, match="model 1.0.0"):
        require_algorithm(name, version, expected_name="model", expected_version="1.0.0")


def test_protocols():
    for name in ("canonical", "seed"):
        require_protocol(name, 1)
        with pytest.raises(UnsupportedVersionError):
            require_protocol(name, 2)
        with pytest.raises(VersionError):
            require_protocol(name, True)
    with pytest.raises(UnsupportedVersionError):
        require_protocol("unknown", 1)
