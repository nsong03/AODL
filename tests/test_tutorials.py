import json

import pytest

NAMES = (
    "1_steering_light_with_sound",
    "2_fast_moves_without_blur",
    "3_moving_in_3d",
    "4_staying_up",
)


@pytest.mark.parametrize("name", NAMES)
def test_tutorial_runs(name, request):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = request.config.rootpath / "tutorials" / f"{name}.ipynb"
    book = json.loads(path.read_text(encoding="utf-8"))
    space = {}
    for cell in book["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"], "run the notebook before committing it"
            exec("".join(cell["source"]), space)
    plt.close("all")
