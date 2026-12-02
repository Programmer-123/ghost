"""python -m capture.check on small clips made with ffmpeg: raw 48 kHz sound and a sidecar pass, others say no."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from capture.check import inspect, main
from capture.frames import probe

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="needs ffmpeg")

EXAMPLE = Path(__file__).resolve().parent / "fixtures" / "example_sidecar.json"


def make_clip(path: Path, fps: int = 240, seconds: float = 0.5, audio: str = "pcm_s16le", rate: int = 48_000) -> Path:
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size=160x90:rate={fps}:duration={seconds}",
           "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={rate}:duration={seconds}",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", audio, "-shortest", str(path)]
    subprocess.run(cmd, check=True)
    return path


def write_sidecar(clip: Path, frames: int) -> None:
    side = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    side["video_file"] = clip.name
    side["frames"]["frame_times_us"] = [round(i / 240 * 1e6) for i in range(frames)]
    side["frames"]["count"] = frames
    side["frames"]["dropped_by_camera"] = 0
    side["frames"]["dropped"] = []
    clip.with_suffix(".json").write_text(json.dumps(side), encoding="utf-8")


def test_a_good_clip_passes_every_line(tmp_path, capsys):
    clip = make_clip(tmp_path / "GC_good_B01.mov")
    write_sidecar(clip, 120)
    r = inspect(clip)
    assert all(ok for ok, _ in r["lines"].values()), r["lines"]
    assert r["frames_in_file"] == 120 and r["fps_measured"] == pytest.approx(240, abs=0.5)
    assert main([str(clip)]) == 0
    out = capsys.readouterr().out
    assert "240 fps: yes" in out and "48 kHz raw sound: yes" in out and "complete sidecar: yes" in out


def test_a_slow_clip_with_compressed_sound_and_no_sidecar_fails(tmp_path, capsys):
    clip = make_clip(tmp_path / "camera.mov", fps=30, audio="aac", rate=44_100)
    r = inspect(clip)
    assert r["lines"]["240 fps"][0] is False
    assert r["lines"]["48 kHz raw sound"][0] is False
    assert r["lines"]["complete sidecar"] == (False, "no sidecar beside the clip")
    assert main([str(clip)]) == 1
    assert "240 fps: no" in capsys.readouterr().out


def test_a_sidecar_that_disagrees_with_the_file_is_flagged(tmp_path):
    clip = make_clip(tmp_path / "GC_short_B02.mov")
    write_sidecar(clip, 100)
    r = inspect(clip)
    assert r["lines"]["sidecar matches file"] == (False, "sidecar lists 100 frames, file has 120")


def test_probe_reads_the_streams(tmp_path):
    p = probe(make_clip(tmp_path / "x.mov"))
    assert p["video"]["width"] == 160 and p["video"]["avg_fps"] == pytest.approx(240)
    assert p["audio"]["codec"] == "pcm_s16le" and p["audio"]["sample_rate_hz"] == 48_000


def test_an_unreadable_file_exits_2(tmp_path, capsys):
    bad = tmp_path / "broken.mov"
    bad.write_bytes(b"not a video")
    assert main([str(bad)]) == 2
    assert "could not read it" in capsys.readouterr().out
