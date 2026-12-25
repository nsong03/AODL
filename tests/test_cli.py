import os
import subprocess
import sys

import pytest

import aodlkit as ak
from aodlkit.cli import main


def test_waveform_command(tmp_path, capsys):
    out, fig = tmp_path / "w.npz", tmp_path / "w.png"
    args = ["waveform", "--stop", "10", "5", "6", "--duration", "120"]
    assert main([*args, "--out", str(out), "--plot", str(fig)]) == 0
    assert ak.Waveforms.load(out).samples.shape[0] == 4 and fig.stat().st_size > 10_000
    assert main(["waveform", "--stop", "500", "0", "0", "--duration", "9"]) == 1
    assert "band" in capsys.readouterr().err


def test_user_rig_errors_are_clear(tmp_path, capsys):
    rig = tmp_path / "rig.py"
    rig.write_text("x = 1\n")
    assert main(["calibrate", "--rig", str(rig)]) == 1
    assert "build_rig" in capsys.readouterr().err


@pytest.mark.parametrize("script", ["01_move_a_tweezer.py", "02_arbitrary_paths.py"])
def test_examples_run(script, tmp_path, request):
    path = request.config.rootpath / "examples" / script
    env = {**os.environ, "PYTHONPATH": str(request.config.rootpath / "src")}
    done = subprocess.run(
        [sys.executable, path], cwd=tmp_path, capture_output=True, text=True, env=env
    )
    assert done.returncode == 0, done.stderr
