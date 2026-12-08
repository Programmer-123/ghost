"""The Mac runner refuses cleanly here, and importing synthview never imports torch (V5's fast version). Owner: aryan."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from synthview import run_encoder

SERVICES = Path(__file__).resolve().parents[2]


def test_importing_synthview_does_not_import_torch():
    code = ("import sys, importlib, pathlib\n"
            "for p in sorted(pathlib.Path('synthview').glob('*.py')):\n"
            "    importlib.import_module('synthview.' + p.stem if p.stem != '__init__' else 'synthview')\n"
            "print(any(m == 'torch' or m.startswith('torch.') for m in sys.modules))")
    r = subprocess.run([sys.executable, "-c", code], cwd=SERVICES, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False"


def test_runner_without_torch_exits_2(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "torch", None)  # blocks importlib.import_module too
    clip = tmp_path / "c.mov"
    clip.write_bytes(b"x")
    code = run_encoder.run(["--clip", str(clip), "--model", "dinov2", "--stem", f"test-{tmp_path.name}"])
    assert code == 2
    assert "torch is not installed" in capsys.readouterr().err


def test_runner_refuses_a_trials_clip_before_anything_else(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "torch", None)
    trials = tmp_path / "trials"
    trials.mkdir()
    (trials / "c.mov").write_bytes(b"x")
    assert run_encoder.run(["--clip", str(trials / "c.mov"), "--model", "dinov2"]) == 2
    err = capsys.readouterr().err
    assert "trials" in err and "torch" not in err
