"""Один явный корень в независимых процессах с разными рабочими каталогами."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from transport_equilibrium import Project

ROOT = Path(__file__).resolve().parents[2]

CHECK = """
import json, logging, os, random, sys
from pathlib import Path
from transport_equilibrium import Project

def state():
    return (Path.cwd(), dict(os.environ), logging.root.level, tuple(logging.root.handlers),
            random.getstate(), set(Path(sys.argv[1]).iterdir()), set(Path.cwd().iterdir()))

before = state()
paths = Project.open(sys.argv[1]).context.paths
assert state() == before
print(json.dumps([str(paths.project_root), str(paths.graphs_root), str(paths.registry_path)]))
"""


def test_open_from_different_directories():
    paths = Project.open(ROOT).context.paths
    assert paths.project_root == ROOT
    expected = [str(ROOT), str(paths.graphs_root), str(paths.registry_path)]
    with TemporaryDirectory() as temp:
        nested = Path(temp) / "notebooks" / "вложенная папка"
        nested.mkdir(parents=True)
        for cwd in (ROOT, nested):
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c", CHECK, str(ROOT)],
                cwd=cwd,
                text=True,
                capture_output=True,
                check=True,
            )
            assert json.loads(result.stdout) == expected
