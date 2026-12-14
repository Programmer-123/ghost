"""Tests that importing bodymesh never imports torch and that the Mac runner refuses cleanly here. Owner: aryan."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bodymesh import run_model
from bodymesh.core import BodymeshError
from bodymesh.tests.helpers import fake_session

SERVICES = Path(__file__).resolve().parents[2]


def test_importing_every_module_imports_no_torch():
    code = ("import sys, importlib, pkgutil, bodymesh\n"
            "for m in pkgutil.walk_packages(bodymesh.__path__, 'bodymesh.'):\n"
            "    importlib.import_module(m.name)\n"
            "print(sorted(k for k in sys.modules if k.split('.')[0] in ('torch', 'smplx', 'sam_3d_body', 'hmr4d')))")
    res = subprocess.run([sys.executable, "-c", code], cwd=SERVICES, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().splitlines()[-1] == "[]"


def test_runner_without_torch_exits_2_and_writes_nothing(tmp_path, clips, monkeypatch, capsys):
    sessions, outputs = fake_session(tmp_path, clips[0], with_output=False)
    for name in ("torch", "sam_3d_body", "hmr4d", "notebook", "notebook.utils"):
        monkeypatch.setitem(sys.modules, name, None)  # blocks importlib.import_module too (changed after the review)
    code = run_model.main(["--session", "2026-12-05-data1", "--model", "sam3d_body", "--sessions-dir", str(sessions),
                           "--out-dir", str(outputs)])
    assert code == 2
    assert "torch" in capsys.readouterr().err
    assert not outputs.exists() or not any(outputs.rglob("*.json"))


def test_a_model_answer_in_another_shape_is_a_plain_error(monkeypatch):
    # added after the review: the NOT CHECKED model calls fail as BodymeshError (exit 2), not with a traceback
    import contextlib
    import types

    torch = types.ModuleType("torch")
    torch.no_grad = contextlib.nullcontext
    utils = types.ModuleType("notebook.utils")  # the README's module, here without setup_sam_3d_body
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "sam_3d_body", types.ModuleType("sam_3d_body"))
    monkeypatch.setitem(sys.modules, "notebook", types.ModuleType("notebook"))
    monkeypatch.setitem(sys.modules, "notebook.utils", utils)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    K = run_model.Intrinsics(fx=1400.0, fy=1400.0, cx=960.0, cy=540.0)
    with pytest.raises(BodymeshError, match="NOT CHECKED"):
        run_model.infer_checked("sam3d_body", [np.zeros((4, 4, 3))], K)


def test_runner_refuses_a_trial_session_and_a_bad_out_dir(tmp_path, capsys):
    assert run_model.main(["--session", "2026-12-09-trial", "--model", "gvhmr", "--sessions-dir", str(tmp_path)]) == 2
    assert run_model.main(["--session", "2026-12-05-data1", "--model", "gvhmr", "--sessions-dir", str(tmp_path),
                           "--out-dir", str(run_model.__file__).replace("bodymesh/run_model.py", "../data/raw")]) == 2
