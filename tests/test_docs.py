import re


def test_guide_code_runs(request, tmp_path, monkeypatch):
    guide = (request.config.rootpath / "docs" / "guide.md").read_text(encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    blocks = re.findall(r"```python\n(.*?)```", guide, re.DOTALL)
    assert blocks
    space = {}
    for block in blocks:
        exec(block, space)
    assert (tmp_path / "move.npz").exists()


def test_local_links_exist(request):
    root = request.config.rootpath
    pages = [
        root / "README.md",
        *(root / "docs").glob("*.md"),
        *(root / "tutorials").glob("*.ipynb"),
        *(root / "experiments").glob("*.ipynb"),
        root / "experiments" / "README.md",
    ]
    for page in pages:
        for link in re.findall(r"\]\(([^)#\s]+)", page.read_text(encoding="utf-8")):
            if "://" not in link:
                assert (page.parent / link).exists(), f"{page.name}: {link}"


def test_code_map_is_complete(request, monkeypatch):
    """Every part of the package has a place on the overview diagram."""
    import pytest

    pytest.importorskip("matplotlib")
    monkeypatch.syspath_prepend(request.config.rootpath / "docs" / "figures")
    import make_overview

    assert set(make_overview.imports()) == set(make_overview.PLACES)
