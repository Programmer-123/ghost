"""The key-frame strip: 6 to 8 orange skeleton frames as PNG bytes, drawn in memory only. Owner: aryan."""

from __future__ import annotations

import builtins
import io
from pathlib import Path

import cv2
import numpy as np
import pytest

from visionprops import frames

PNG = b"\x89PNG\r\n\x1a\n"
PACKAGE = Path(__file__).resolve().parents[1]


def _swing(small_day, k=0):
    return small_day[0].materialised()[0][k]


def test_a_strip_is_six_to_eight_pngs_in_orange(small_day):
    strip = frames.render_strip(_swing(small_day), "MOCK")
    assert frames.MIN_FRAMES <= len(strip.frames) <= frames.MAX_FRAMES
    assert len(strip.rows) == len(strip.frames) == len(strip.times_ms)
    assert min(strip.times_ms) < 0 < max(strip.times_ms) and 0.0 in [round(t, 6) for t in strip.times_ms]
    for png in strip.frames:
        assert png.startswith(PNG)
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (frames.FRAME_H, frames.FRAME_W, 3)
        orange = np.all(np.abs(img.astype(int) - np.array([61, 138, 255])) <= 2, axis=2)
        assert orange.sum() > 200


def test_the_label_is_drawn_on_the_frames(small_day):
    a = frames.render_strip(_swing(small_day), "MOCK")
    b = frames.render_strip(_swing(small_day), "")
    assert a.frames[0] != b.frames[0]


def test_drawing_opens_no_file(small_day, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the strip must not open a file")

    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setattr(io, "open", refuse)
    strip = frames.render_strip(_swing(small_day, 3), "MOCK")
    assert len(strip.frames) == 8


def test_a_slow_clip_has_too_few_frames_near_contact():
    t = (np.arange(9) - 4) / 30.0                     # 30 fps: a frame every 33 ms
    joints = np.zeros((9, 33, 3))
    joints[..., 1] = np.linspace(0, 1, 33)[None, :]
    assert len(frames.pick_rows(t)) < frames.MIN_FRAMES
    with pytest.raises(frames.StripError):
        frames.render_strip({"times": t, "joints": joints}, "")


def test_frames_without_joints_are_left_out(small_day):
    s = dict(_swing(small_day))
    j = np.array(s["joints"], dtype=float)
    j[:] = np.nan
    with pytest.raises(frames.StripError):
        frames.render_strip({**s, "joints": j}, "")


def test_no_code_in_the_package_touches_video():
    for p in PACKAGE.rglob("*.py"):
        if p.name == "test_frames.py":
            continue
        text = p.read_text(encoding="utf-8")
        for word in ("VideoCapture", "VideoWriter", "imwrite", "imread", ".mov", ".mp4"):
            assert word not in text, (p.name, word)
