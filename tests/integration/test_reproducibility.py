import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


CHECK = """
import json, random, sys
from pathlib import Path

root = Path(sys.argv[1])
def state():
    return (random.getstate(), Path.cwd(), set(Path.cwd().rglob("*")), set(root.iterdir()))

before = state()
from transport_equilibrium.core.identifiers import ObjectId, ObjectType
from transport_equilibrium.core.hashing import content_hash, computation_key
from transport_equilibrium.core.randomness import child_seed

payload = {key: key for key in {"x", "y", "z"}}
results = [
    str(ObjectId(ObjectType.MODEL, 12)),
    content_hash("model", payload),
    computation_key("model", payload),
    child_seed(42, ["generation", "demand", 500, "attempt", 0]),
]
assert before == state()
print(json.dumps(results))
"""


def test_independent_processes():
    root = Path(__file__).resolve().parents[2]
    results = []
    with TemporaryDirectory() as temp:
        for directory in ("first", "second/nested"):
            cwd = Path(temp) / directory
            cwd.mkdir(parents=True)
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c", CHECK, str(root)],
                cwd=cwd,
                text=True,
                capture_output=True,
                check=True,
            )
            results.append(json.loads(result.stdout))
    assert results[0] == results[1]
    identifier, content, key, seed = results[0]
    assert identifier == "MDL-0012"
    assert content != key
    assert seed == 7133577211087694598
