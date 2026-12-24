"""Only explicit (package, database, operation, minimum) combinations allow older reads."""

import pytest

from transport_equilibrium.registry.repositories.identifiers import _historical_read


@pytest.mark.parametrize("package", [7, 8, 9, 10, 11, 12, 13, 14, 15])
@pytest.mark.parametrize("version", range(5, 15))
def test_exact_read_policy(package, version):
    expected = {
        (8, 6): {"sample_catalog"},
        (8, 7): {"sample_catalog", "dataset"},
        (9, 6): {"sample_catalog"},
        (9, 7): {"sample_catalog", "dataset"},
        (9, 8): {"sample_catalog", "dataset", "split", "publication_reference"},
        (10, 6): {"sample_catalog"},
        (10, 7): {"sample_catalog", "dataset"},
        (10, 8): {"sample_catalog", "dataset", "split", "publication_reference"},
        (10, 9): {"sample_catalog", "dataset", "split", "publication_reference", "scheme"},
        (11, 6): {"sample_catalog"},
        (11, 7): {"sample_catalog", "dataset"},
        (11, 8): {"sample_catalog", "dataset", "split", "publication_reference"},
        (11, 9): {"sample_catalog", "dataset", "split", "publication_reference", "scheme"},
        (11, 10): {"sample_catalog", "dataset", "split", "publication_reference", "scheme", "model"},
        (12, 6): {"sample_catalog"},
        (12, 7): {"sample_catalog", "dataset"},
        (12, 8): {"sample_catalog", "dataset", "split", "publication_reference"},
        (12, 9): {"sample_catalog", "dataset", "split", "publication_reference", "scheme"},
        (12, 10): {"sample_catalog", "dataset", "split", "publication_reference", "scheme", "model"},
        (12, 11): {"sample_catalog", "dataset", "split", "publication_reference", "scheme", "model", "evaluation"},
        (13, 6): {"sample_catalog"},
        (13, 7): {"sample_catalog", "dataset"},
        (13, 8): {"sample_catalog", "dataset", "split", "publication_reference"},
        (13, 9): {"sample_catalog", "dataset", "split", "publication_reference", "scheme"},
        (13, 10): {"sample_catalog", "dataset", "split", "publication_reference", "scheme", "model"},
        (13, 11): {"sample_catalog", "dataset", "split", "publication_reference", "scheme", "model", "evaluation"},
        (13, 12): {"sample_catalog", "dataset", "split", "publication_reference", "scheme", "model", "evaluation", "experiment"},
        (14, 6): {"sample_catalog"},
        (14, 7): {"sample_catalog", "dataset"},
        (14, 8): {"sample_catalog", "dataset", "split", "publication_reference"},
        (14, 9): {"sample_catalog", "dataset", "split", "publication_reference", "scheme"},
        (14, 10): {"sample_catalog", "dataset", "split", "publication_reference", "scheme", "model"},
        (14, 11): {"sample_catalog", "dataset", "split", "publication_reference", "scheme", "model", "evaluation"},
        (14, 12): {"sample_catalog", "dataset", "split", "publication_reference", "scheme", "model", "evaluation", "experiment"},
        (14, 13): {"sample_catalog", "dataset", "split", "publication_reference", "scheme", "model", "evaluation", "experiment", "execution"},
    }.get((package, version), set())
    phases = dict(sample_catalog=6, dataset=7, split=8, publication_reference=8,
                  scheme=9, model=10, evaluation=11, experiment=12, execution=13, publication=4, objects=3, series=6, reservations=2, unknown=8)
    for phase, minimum in phases.items():
        assert _historical_read(package, version, phase, minimum, False) == (phase in expected)
        for other in (minimum-1, minimum+1, float(minimum), True):
            assert not _historical_read(package, version, phase, other, False)
        for write in (True, 0, None):
            assert not _historical_read(package, version, phase, minimum, write)
