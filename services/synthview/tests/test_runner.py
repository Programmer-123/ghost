"""The Mac runner refuses cleanly here; importing synthview never imports torch (V5, fast version). Owner: aryan."""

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


def test_runner_court_mode_checks_windows_and_paths_then_exits_2_without_torch(monkeypatch, tmp_path, capsys):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from coach.hits import load_mock
    from synthview import validate  # noqa: F401  (sklearn and scipy load before torch is blocked: scipy looks it up)

    monkeypatch.setitem(sys.modules, "torch", None)
    name = "2026-01-02-data7"  # a name no real session uses, so no feature file of it exists on aryan's Mac
    sdir, rdir = tmp_path / "processed", tmp_path / "raw"
    (sdir / name).mkdir(parents=True)
    (rdir / name / "phone").mkdir(parents=True)
    _tiny_video(rdir / name / "phone" / "c1.mov", 200)  # only its frame count is read: torch is refused first
    base = dict(load_mock().rows[0])
    rows = [{**base, "hit_id": f"{name}-runner-{i}", "session": name, "player_id": "player1", "block": "B01",
             "event": "drive", "clean": True, "clip": "c1.mov", "contact_frame": 30 + 40 * i, "fps_real": 240.0}
            for i in range(3)]
    pq.write_table(pa.Table.from_pylist(rows), sdir / name / "hits.parquet")
    args = ["--court", name, "--model", "dinov2", "--sessions-dir", str(sdir), "--raw-dir", str(rdir)]
    assert run_encoder.run(args) == 2
    assert "torch is not installed" in capsys.readouterr().err
    (rdir / name / "phone" / "c1.mov").unlink()
    assert run_encoder.run(args) == 2
    assert "0 of 3 hits have a window to encode" in capsys.readouterr().err


def _tiny_video(path: Path, n: int) -> None:
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 240.0, (32, 32))
    for i in range(n):
        writer.write(np.full((32, 32, 3), i % 255, np.uint8))
    writer.release()


class _Net:
    def __init__(self, name: str) -> None:
        self.name, self.evaluated = name, False

    def eval(self) -> "_Net":
        self.evaluated = True
        return self


def _fake_torch(load):
    import types

    return types.SimpleNamespace(hub=types.SimpleNamespace(load=load))


def test_vjepa2_hub_tuple_keeps_the_encoder():
    net = run_encoder.load_model(_fake_torch(lambda *a: (_Net("encoder"), _Net("predictor"))), "vjepa2")
    assert net.name == "encoder" and net.evaluated
    assert run_encoder.load_model(_fake_torch(lambda *a: _Net("dino")), "dinov2").name == "dino"


def test_a_failing_model_call_is_a_plain_exit_2_message():
    def broken(*a):
        raise RuntimeError("no network")

    import pytest

    with pytest.raises(run_encoder.RunnerError, match=r"model call failed \(NOT CHECKED\).*no network"):
        run_encoder.load_model(_fake_torch(broken), "vjepa2")
    with pytest.raises(run_encoder.RunnerError, match="model call failed"):
        run_encoder.load_model(_fake_torch(lambda *a: object()), "dinov2")  # no .eval()


def test_videomae2_is_refused_before_torch_or_any_path(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert run_encoder.run(["--model", "videomae2", "--synthetic-train", "3"]) == 2
    err = capsys.readouterr().err
    assert "no loader written yet" in err and "torch" not in err
