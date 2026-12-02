"""The GhostCapture sidecar reader, tested on a sidecar written by the app's own Swift types.

fixtures/example_sidecar.json was written by Sidecar.swift's encoder (see the PR), so these
tests break if the app and the reader stop agreeing on a key.
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from capture.frames import frame_times_from_file, nearest_frame
from capture.sidecar import (
    REQUIRED,
    check,
    frame_gaps,
    frame_times_s,
    load_sidecar,
    measured_fps,
    missing_fields,
    sidecar_for,
    summary,
    utc_of_frame,
)

EXAMPLE = Path(__file__).resolve().parent / "fixtures" / "example_sidecar.json"
SWIFT = Path(__file__).resolve().parents[3] / "apps" / "GhostCapture" / "GhostCapture" / "Sidecar.swift"


@pytest.fixture()
def sc() -> dict:
    return load_sidecar(EXAMPLE)


def test_the_apps_sidecar_is_complete(sc):
    assert missing_fields(sc) == []
    s = summary(sc)
    assert s["complete"] and s["resolution"] == "1920x1080" and s["sample_rate_hz"] == 48000
    assert s["fps_measured"] == pytest.approx(240.0, abs=0.01)


def test_every_required_key_is_one_the_app_writes():
    # Each dotted field's last part must be a property in Sidecar.swift (camelCase there).
    swift = SWIFT.read_text(encoding="utf-8")
    for field in REQUIRED:
        key = field.split(".")[-1]
        camel = key.split("_")[0] + "".join(w.capitalize() for w in key.split("_")[1:])
        assert f"var {camel}" in swift or f"var {camel} =" in swift, field


def test_a_dropped_frame_is_found_and_later_frames_keep_their_time(sc):
    t = frame_times_s(sc)
    assert t.size == 479
    gaps = frame_gaps(t, 240.0)
    assert gaps == [{"after_s": pytest.approx(239 / 240), "gap_ms": pytest.approx(8.333, abs=0.001), "missing": 1}]
    # Frame 240 in the file is the 241st camera frame: frame number / fps would put it 4.2 ms early.
    assert t[240] == pytest.approx(241 / 240, abs=1e-6)
    problems = check(sc)
    assert any("1 dropped frames" in p for p in problems)


def test_a_clean_clip_has_no_problems(sc):
    clean = copy.deepcopy(sc)
    clean["frames"]["frame_times_us"] = [round(i / 240 * 1e6) for i in range(480)]
    clean["frames"]["count"] = 480
    clean["frames"]["dropped_by_camera"] = 0
    clean["frames"]["dropped"] = []
    assert check(clean) == []


@pytest.mark.parametrize("path,value,words", [
    (("video", "fps"), 120.0, "recorded at 120 fps"),
    (("audio", "sample_rate_hz"), 44100.0, "sound at 44100 Hz"),
    (("audio", "format"), "aac", "not uncompressed"),
    (("audio", "session_mode"), "AVAudioSessionModeVideoRecording", "automatic gain may be on"),
    (("exposure", "exposure_locked"), False, "exposure was not locked"),
    (("exposure", "shutter_s"), 1 / 250, "slower than 1/500"),
])
def test_each_wrong_setting_is_named(sc, path, value, words):
    bad = copy.deepcopy(sc)
    bad[path[0]][path[1]] = value
    assert any(words in p for p in check(bad)), check(bad)


def test_a_missing_field_makes_it_incomplete(sc):
    bad = copy.deepcopy(sc)
    del bad["clock"]["first_audio_sample_utc_ms"]
    del bad["block"]
    assert missing_fields(bad) == ["block", "clock.first_audio_sample_utc_ms"]
    assert any("incomplete" in p for p in check(bad))
    assert not summary(bad)["complete"]


def test_frame_times_give_wall_clock_times(sc):
    first = sc["clock"]["first_video_frame_utc_ms"]
    assert utc_of_frame(sc, 0) == pytest.approx(first)
    assert utc_of_frame(sc, 240) == pytest.approx(first + 1000 * 241 / 240, abs=1e-3)
    assert summary(sc)["audio_starts_after_video_ms"] == pytest.approx(12.333, abs=1e-3)


def test_sidecar_sits_beside_the_clip(tmp_path):
    clip = tmp_path / "GC_x_B01.mov"
    clip.write_bytes(b"")
    assert sidecar_for(clip) is None
    (tmp_path / "GC_x_B01.json").write_text(json.dumps({}))
    assert sidecar_for(clip) == tmp_path / "GC_x_B01.json"


def test_nearest_frame_maps_a_sound_time_to_a_frame():
    t = np.array([0.0, 1 / 240, 2 / 240, 4 / 240])  # frame 3 was dropped
    assert nearest_frame(t, 0.0) == (0, 0.0)
    i, err = nearest_frame(t, 3.9 / 240)
    assert i == 3 and err == pytest.approx(0.1 / 240)
    assert nearest_frame(t, -1.0)[0] == 0 and nearest_frame(t, 9.0)[0] == 3
    assert measured_fps(t) == pytest.approx(240.0)


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_frame_times_from_the_file_show_a_dropped_frame(tmp_path):
    # A 0.25 s, 240 fps clip with frames 10 and 11 removed but every timestamp kept.
    out = tmp_path / "drop.mov"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=240:duration=0.25",
         "-vf", "select='not(eq(n\\,10)+eq(n\\,11))'", "-fps_mode", "passthrough",
         "-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", str(out)],
        check=True,
    )
    t = frame_times_from_file(out)
    assert t.size == 58 and t[0] == 0.0
    gaps = frame_gaps(t, 240.0)
    assert len(gaps) == 1 and gaps[0]["missing"] == 2
    assert t[10] == pytest.approx(12 / 240, abs=1e-4)  # frame number / fps would say 10 / 240
