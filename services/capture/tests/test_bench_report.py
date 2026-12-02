"""scripts/bench_report.py on made-up bench folders (MOCK): a good GhostCapture clip with a watch, and a slowed render."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from acoustic.synth import court_audio
from sync.synth import EPOCH_NS, watch_recording, write_watch_export

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="needs ffmpeg")

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = Path(__file__).resolve().parent / "fixtures" / "example_sidecar.json"
OFFSET_S = 2.0  # watch seconds at phone second 0
DISTANCE_M = 1.5
CLAPS_W = [12.0 + 0.45 * k for k in range(5)] + [47.0 + 0.45 * k for k in range(5)]  # watch clock
SWINGS_W = [16.0 + 3.0 * k for k in range(10)]
LAG_S = 0.005
LIMIT_DPS = 2000.0


def _bench_report():
    spec = importlib.util.spec_from_file_location("bench_report", ROOT / "scripts" / "bench_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _watch(folder: Path) -> Path:
    rec = watch_recording(CLAPS_W, ["still"] * len(CLAPS_W), duration_s=56.0, seed=5)
    for k, s in enumerate(SWINGS_W):  # shadow swings: a fast turn, no knock; three go past the sensor's limit
        peak = 2300.0 if k in (2, 5, 8) else 1400.0 + 30 * k
        rec.gyro[:, 2] += np.radians(peak) * np.exp(-0.5 * ((rec.t - s) / 0.05) ** 2)
    rec.gyro[:, 2] = np.clip(rec.gyro[:, 2], -np.radians(LIMIT_DPS), np.radians(LIMIT_DPS))
    return write_watch_export(folder, rec, attitude_lag_s=LAG_S, battery=(0.81, 0.79))


def _clip(path: Path, claps_phone: list[float], seconds: float, fps: int = 240, slowed: bool = False) -> Path:
    audio = court_audio(claps_phone, [0.25] * len(claps_phone), duration_s=seconds, seed=2)
    x = audio.samples
    if slowed:  # a 4x render keeps nothing above about 5 kHz
        x = sosfilt(butter(8, 3000, btype="low", fs=audio.rate, output="sos"), x)
    wav = path.with_suffix(".wav")
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(audio.rate)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=gray:s=64x36:r={fps}:d={seconds}",
           "-i", str(wav), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-t", str(seconds), str(path)]
    subprocess.run(cmd, check=True)
    wav.unlink()
    return path


def _sidecar(clip: Path, frames: int, first_audio_unix_s: float) -> None:
    side = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    side["video_file"] = clip.name
    side["frames"].update({"frame_times_us": [round(i / 240 * 1e6) for i in range(frames)], "count": frames,
                           "dropped_by_camera": 0, "dropped": []})
    side["clock"]["first_audio_sample_utc_ms"] = first_audio_unix_s * 1000
    side["clock"]["first_video_frame_utc_ms"] = first_audio_unix_s * 1000
    clip.with_suffix(".json").write_text(json.dumps(side), encoding="utf-8")


@pytest.fixture(scope="module")
def good_bench(tmp_path_factory):
    folder = tmp_path_factory.mktemp("bench")
    _watch(folder / "watch_export")
    delay = DISTANCE_M / 343.0
    seconds = 52.0
    clip = _clip(folder / "GC_20261202T190000Z_B01.mov", [t - OFFSET_S + delay for t in CLAPS_W], seconds)
    _sidecar(clip, int(seconds * 240), EPOCH_NS / 1e9 + OFFSET_S)
    (folder / "bench.json").write_text(json.dumps({"distance_m": DISTANCE_M}))
    out = folder / "report" / "bench-report.md"
    res = _bench_report().write_report(folder, out, DISTANCE_M, None)
    return folder, out, res


def test_the_yes_no_lines_on_a_good_bench(good_bench):
    _, out, res = good_bench
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# Bench report (MOCK)") and "**MOCK" in text
    lines = res["lines"]

    def line(start: str) -> str:
        return next(x for x in lines if x.startswith(start))

    assert line("- Watch gives 50 or more") == "- Watch gives 50 or more samples a second: yes (100.0 a second)"
    assert line("- Watch rotation flat-tops") == "- Watch rotation flat-tops in fast swings: yes (at 2000 deg/s)"
    assert line("- Phone clip is original 240 fps").startswith("- Phone clip is original 240 fps: yes (240.0 fps")
    assert line("- Phone audio is normal speed") == ("- Phone audio is normal speed at 44.1 or 48 kHz: yes "
                                                      "(48000 Hz, real time)")
    assert line("- GhostCapture file").endswith(": yes")
    assert line("- Attitude lags").startswith("- Attitude lags the turn rate by under 3 ms: no (5.0 ms)")
    worst = float(line("- Claps line up").split("worst error ")[1].split(" ms")[0])
    assert worst < 3.0
    assert line("- Shutter readout") == ("- Shutter readout measured: no (no clip with a steady flicker: "
                                         "film a flickering light)")


def test_the_clap_fit_finds_the_offset_and_the_report_has_its_answers(good_bench):
    folder, out, res = good_bench
    fit = res["fit"]
    assert fit["n"] == 10 and fit["drift_fitted"]
    # The offset keeps the watch's knock rise (sync/watch.py times these synthetic knocks 5.0 ms after they
    # start); the sound's travel time is taken off. Its sign is checked here: left in, it would add 4.4 ms.
    assert fit["offset_mid_s"] == pytest.approx(OFFSET_S + 0.005, abs=0.0015)
    assert abs(fit["drift_ppm"]) < 3 * fit["drift_unc_ppm"]
    assert fit["clocks_agree_ms"] == pytest.approx(5.0, abs=1.5)
    text = out.read_text(encoding="utf-8")
    for needle in ("### 1. Files and columns", "`WristMotion.csv`", "rotationRateX", "### 2. Real sample rates",
                   "### 3. Fast swings", "Flat-tops at 2000.0 deg/s on the z axis (5 samples in a row, 3 times at the top)", "Orientation stream: yes, quaternion",
                   "Real clock times: yes", "`WatchBattery.csv`: 81% to 79%", "lags the turn rate by 5.0 ms",
                   "is the original high-frame-rate file", "GhostCapture check: 240 fps yes",
                   "Shutter readout (audit M10): not measured", "10 claps in the sound",
                   "### 8. Watch time to phone time", "10 claps line up"):
        assert needle in text, needle
    for img in ("bench-gaps.png", "bench-swing.png", "bench-claps.png", "bench-fit.png"):
        assert (out.parent / "img" / img).stat().st_size > 1000
    assert not list(folder.glob("*.png"))  # nothing written into the bench folder


def test_a_slowed_render_with_no_watch_says_no(tmp_path):
    clip = _clip(tmp_path / "IMG_0001.mov", [1.0 + 0.45 * k for k in range(5)], 6.0, fps=30, slowed=True)
    out = tmp_path / "r" / "bench-report.md"
    res = _bench_report().write_report(tmp_path, out, None, None)
    text = out.read_text(encoding="utf-8")
    assert "No Sensor Logger export in the folder." in text
    assert f"`{clip.name}` is NOT an original 240 fps file" in text and "have lost their 5 to 7.5 kHz content" in text
    lines = res["lines"]
    assert any(x.startswith("- Phone clip is original 240 fps: no (30.0 fps") for x in lines)
    assert "- Phone audio is normal speed at 44.1 or 48 kHz: no (48000 Hz, slowed)" in lines
    assert "- Claps line up after the fit: no fit" in lines


def test_a_flicker_clip_with_no_sound_gives_the_readout(tmp_path):
    from capture.tests.test_readout import make_flicker_clip

    make_flicker_clip(tmp_path / "flicker.mov", 0.004)
    out = tmp_path / "r" / "bench-report.md"
    res = _bench_report().write_report(tmp_path, out, None, 100.0)
    line = next(x for x in res["lines"] if x.startswith("- Shutter readout measured"))
    assert line.startswith("- Shutter readout measured: yes (")
    assert float(line.split("(")[1].split(" ms")[0]) == pytest.approx(4.0, abs=0.15)
    assert "ms across the frame (rows, top to bottom)" in out.read_text(encoding="utf-8")


def test_an_empty_folder_writes_nothing(tmp_path, capsys):
    out = tmp_path / "r.md"
    assert _bench_report().main([str(tmp_path), "--out", str(out)]) == 1
    assert not out.exists() and "Nothing to report" in capsys.readouterr().out
