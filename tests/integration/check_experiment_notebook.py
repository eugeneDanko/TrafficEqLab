"""Run notebook 06 in a temporary project and reopen it in a fresh kernel."""

import ast
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/04_experiments/06_persistent_experiment.ipynb"


def run(folder, settings):
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    config, = (c for c in nb.cells if c.id == "tes06-01")
    lines = config.source.splitlines()
    for key, value in settings.items():
        index, = (i for i, line in enumerate(lines) if line.startswith(key + " = "))
        lines[index] = f"{key} = {value!r}"
    config.source = "\n".join(lines)
    nb.cells.insert(0, nbformat.v4.new_code_cell(
        "from pathlib import Path\nimport sys, transport_equilibrium\n"
        f"assert Path(sys.prefix) == Path({sys.prefix!r})\n"
        f"assert Path(transport_equilibrium.__file__).resolve().is_relative_to(Path({str(ROOT)!r}))"
    ))
    nb.cells.append(nbformat.v4.new_code_cell(
        "assert project.registry.check().ok\n"
        "assert state.status == 'SUCCEEDED', state.status\n"
        "assert len(state.outputs) == 4\n"
        "assert len(state.experiment.plan.bindings) == 2\n"
        "if MODE == 'demo':\n"
        "    assert manual.reference in state.outputs.values()\n"
        "print(repr((str(project.context.paths.project_root), str(execution_id),\n"
        "            sorted(str(ref.object_id) for ref in state.outputs.values()))))"
    ))
    env = dict(os.environ, TEMP=str(folder), TMP=str(folder), TMPDIR=str(folder),
               IPYTHONDIR=str(folder / "ipython"), JUPYTER_CONFIG_DIR=str(folder / "jupyter"),
               PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    NotebookClient(nb, kernel_name="tes-cpu", timeout=180, allow_errors=False,
                   resources={"metadata": {"path": str(folder)}}).execute(env=env)
    output = "".join(o.get("text", "") for o in nb.cells[-1].outputs if o.get("name") == "stdout")
    return ast.literal_eval(output.strip())


if __name__ == "__main__":
    with TemporaryDirectory(prefix="tes-check-") as tmp:
        folder = Path(tmp).resolve()
        result = run(folder, {"MODE": "demo"})
        root, execution_id, outputs = result
        assert Path(root).resolve().is_relative_to(folder)
        assert len(set(outputs)) == 4
        assert run(folder, {"MODE": "project", "ROOT": root, "EXECUTION_ID": execution_id}) == result
        print("Demo and restart passed. Saved models and validation reports:", *outputs)
