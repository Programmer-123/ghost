"""Readout time from a flickering light (audit M10), on small lossless clips made with ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from capture.readout import ReadoutError, main, readout_time, row_delay_s

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="needs ffmpeg")

SIZE = 96


def make_flicker_clip(path: Path, readout_s: float, light_hz: float = 100.0, fps: int = 240, seconds: float = 2.0,
                      depth: float = 0.25, columns: bool = False, seed: int = 0) -> Path:
    """A grey scene lit by a light flickering at light_hz, read row by row over readout_s."""
    rng = np.random.default_rng(seed)
    scene = 120 + 40 * rng.random((SIZE, SIZE))  # fixed texture: the per-spot normalisation must remove it
    pos = np.linspace(0, 1, SIZE)
    frames = []
    for k in range(int(fps * seconds)):
        t_line = k / fps + pos * readout_s
        light = 1 + depth * np.cos(2 * np.pi * light_hz * t_line + 0.7)
        img = scene * (light[None, :] if columns else light[:, None])
        frames.append(np.clip(img, 0, 255).astype(np.uint8))
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{SIZE}x{SIZE}",
           "-r", str(fps), "-i", "-", "-c:v", "png", str(path)]
    subprocess.run(cmd, input=np.stack(frames).tobytes(), check=True)
    return path


def test_a_four_millisecond_readout_is_recovered(tmp_path):
    r = readout_time(make_flicker_clip(tmp_path / "flicker.mov", 0.004))
    assert r["readout_ms"] == pytest.approx(4.0, abs=0.15)
    assert r["direction"] == "rows, top to bottom" and r["trusted"]
    assert r["light_hz"] == pytest.approx(100.0, abs=0.05)
    assert r["other_direction_ms"] < 0.3
    assert r["share_of_frame_interval"] == pytest.approx(0.96, abs=0.04)  # 4 ms of a 4.17 ms frame


def test_a_sideways_clip_reads_along_the_columns(tmp_path):
    r = readout_time(make_flicker_clip(tmp_path / "side.mov", 0.0025, columns=True))
    assert r["direction"] == "columns, left to right" and r["readout_ms"] == pytest.approx(2.5, abs=0.15)


def test_a_known_light_rate_is_used_when_given(tmp_path):
    r = readout_time(make_flicker_clip(tmp_path / "strobe.mov", 0.003, light_hz=37.0), light_hz=37.0)
    assert r["light_hz"] == pytest.approx(37.0, abs=0.05) and r["readout_ms"] == pytest.approx(3.0, abs=0.2)


def test_a_steady_light_is_refused(tmp_path, capsys):
    clip = make_flicker_clip(tmp_path / "steady.mov", 0.004, depth=0.0)
    with pytest.raises(ReadoutError, match="no steady flicker"):
        readout_time(clip)
    assert main([str(clip)]) == 1 and "no steady flicker" in capsys.readouterr().out


def test_row_delay_scales_with_position():
    assert row_delay_s(0.5, 0.004) == pytest.approx(0.002)
    assert row_delay_s(1.4, 0.004) == pytest.approx(0.004)
