import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import transport_equilibrium

SOURCE = Path(__file__).resolve().parents[1] / "src" / "transport_equilibrium" / "__init__.py"


def test_editable_import():
    assert Path(transport_equilibrium.__file__).resolve() == SOURCE


def test_distribution_version():
    assert version("transport-equilibrium") == "0.1.0"


def test_isolated_import():
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        result = subprocess.run(
            [sys.executable, "-I", "-c", "import transport_equilibrium as te; print(te.__file__)"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        assert Path(result.stdout.strip()).resolve() == SOURCE
        assert not list(tmp_path.iterdir())
