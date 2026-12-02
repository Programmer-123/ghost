"""scripts/sync_report.py (claim C3 on the bench claps) with MOCK files: never writes results from MOCK input."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from acoustic.synth import court_audio
from sync.synth import watch_recording, write_export
from sync.tests.test_sync import _write_wav

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "sync_report.py"


@pytest.fixture(scope="module")
def report():
    spec = importlib.util.spec_from_file_location("sync_report", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


def bench_folder(tmp_path: Path) -> Path:
    """The bench protocol in MOCK form: still, 5 claps, 10 shadow swings (knocks, no sound), 5 claps."""
    folder = tmp_path / "bench"
    folder.mkdir()
    rng = np.random.default_rng(8)
    claps = np.r_[10.0 + 0.45 * np.arange(5), 45.0 + 0.5 * np.arange(5)] + rng.uniform(0, 0.01, 10)
    delay = 3.0 / 343.0
    _write_wav(folder / "IMG_0001.wav", court_audio(list(claps + delay), [0.25] * 10, duration_s=50.0, seed=4))
    offset = 3.7
    swings = 15.0 + 2.8 * np.arange(10)
    knocks = np.r_[offset + claps, offset + swings]
    rec = watch_recording(knocks, kinds=["still"] * 10 + ["swing"] * 10, duration_s=60.0, height_g=5.0, seed=6)
    write_export(folder / "watch-export", rec)
    (folder / "bench.json").write_text(json.dumps({"distance_m": 3.0}))
    return folder


def test_no_bench_recording_writes_nothing(report, tmp_path: Path, capsys) -> None:
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"c5": {"result": "not measured yet"}}))
    assert report.main(["--bench", str(tmp_path / "missing"), "--results", str(results), "--out", str(tmp_path / "s.json")]) == 2
    assert "Nothing was written" in capsys.readouterr().out
    assert json.loads(results.read_text()) == {"c5": {"result": "not measured yet"}}
    assert not (tmp_path / "s.json").exists()


def test_mock_bench_is_synced_but_never_scored(report, tmp_path: Path, capsys) -> None:
    folder = bench_folder(tmp_path)
    results = tmp_path / "results.json"
    results.write_text("{}")
    out = tmp_path / "sync.json"
    assert report.main(["--bench", str(folder), "--results", str(results), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "results.json not touched" in printed
    data = json.loads(out.read_text())
    assert data["label"] == "MOCK" and data["n_impacts"] == 10 and data["events"]["kind"] == "claps"
    assert abs(data["sound_delay_ms"] - 1000 * 3.0 / 343.0) < 1e-3
    assert data["rms_ms"] < 3.0 and not data["drift_fitted"]  # 35 s between the clap groups: drift held
    assert data["video_check"]["note"].endswith("the clip is sound only")
    assert json.loads(results.read_text()) == {}


def test_the_c3_entry_keeps_other_claims_and_the_with_without_part(report, tmp_path: Path) -> None:
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"c5": {"result": "met"}, "c3": {"with_without_watch_result": "watch helps by 12%"}}))
    sync = {"rms_ms": 1.84, "worst_ms": 3.1, "n_impacts": 10, "method": "claps knocks matched to sounds",
            "offset_mid_s": 3.708, "drift_ppm": 0.0, "drift_fitted": False, "sound_delay_ms": 8.746,
            "sound_delay_basis": "distance given", "events": {"kind": "claps"},
            "video_check": {"claps": 10, "seen": 9, "median_frames": 0.4, "median_ms": 1.67, "max_abs_frames": 1.2, "fps": 240.0}}
    previous = json.loads(results.read_text())["c3"]
    report.write_results(results, report.c3_entry(sync, previous))
    data = json.loads(results.read_text())
    assert data["c5"] == {"result": "met"}
    c3 = data["c3"]
    assert c3["sync_rms_ms_bench"] == 1.84 and c3["bench_events"] == 10 and c3["bench_video_check"]["seen"] == 9
    assert c3["result"] == "bench: rms 1.84 ms, worst 3.10 ms over 10 matched events (within the 3 ms target); watch helps by 12%"
