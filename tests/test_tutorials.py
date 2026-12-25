"""Every notebook must run from top to bottom, and be saved with its results."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
BOOKS = [
    *sorted((ROOT / "tutorials").glob("*.ipynb")),
    *sorted((ROOT / "experiments").glob("*.ipynb")),
]


def test_all_notebooks_are_found():
    assert len(BOOKS) == 15


@pytest.mark.parametrize("path", BOOKS, ids=[f"{p.parent.name}-{p.stem}" for p in BOOKS])
def test_notebook_runs(path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.syspath_prepend(path.parent)
    monkeypatch.chdir(path.parent)
    space = {}
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"], "run the notebook before committing it"
            assert all(out["output_type"] != "error" for out in cell["outputs"])
            exec("".join(cell["source"]), space)
    plt.close("all")


def test_readme_lists_every_notebook():
    listed = (ROOT / "README.md").read_text(encoding="utf-8")
    listed += (ROOT / "experiments" / "README.md").read_text(encoding="utf-8")
    for path in BOOKS:
        assert re.search(rf"\({path.parent.name}/{path.name}\)|\({path.name}\)", listed), path.name
