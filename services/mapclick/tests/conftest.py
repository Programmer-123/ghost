"""A synthetic session for mapclick's tests: roots under tmp_path, a drawn court clip, session.yaml and a commented
pilot_eye.yaml. Synthetic only (MOCK court), never a real clip. Owner: aryan."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from mapclick import io, synth

NAME = "2026-12-11-synth"
SESSION_YAML = ("phone: {spot: A, from_front_wall_m: 9.5, from_forehand_wall_m: 3.0, height_m: 1.4}\n"
                "hand: right\ncross: {from_forehand_wall_m: 1.5, height_m: 1.0}\n")
EYE_YAML = """# hand checks for the synthetic session
ball_px_across:   # question 3, by eye
  A: 9
  B: 7
wall_px:
  # spot B: typed in by hand from the pilot sheet
  B:
    clicked_by: aryan
    tin_left: [10, 300]
    tin_right: [600, 300]
    service_left: [12, 200]
    service_right: [598, 200]

# the frames read by eye
wall_frames:
  2026-12-11-synth-001: 1234
"""


@dataclass
class Court:
    raw_root: Path
    processed_root: Path
    folder: Path
    clip: Path
    cam: Any
    clicks: dict[str, list[float]]


@pytest.fixture
def court(tmp_path: Path) -> Court:
    raw_root = tmp_path / "data" / "raw" / "sessions"
    processed_root = tmp_path / "data" / "processed"
    folder = raw_root / NAME
    (folder / "phone").mkdir(parents=True)
    (folder / "session.yaml").write_text(SESSION_YAML, encoding="utf-8")
    (folder / "pilot_eye.yaml").write_text(EYE_YAML, encoding="utf-8")
    cam = synth.camera(640, 360)
    clip = synth.write_video(folder / "phone" / "clip.avi", cam, 6)
    return Court(raw_root, processed_root, folder, clip, cam, synth.true_clicks(cam))


def open_session(c: Court, by: str = "aryan", spot: str = "A", **kw: Any) -> Any:
    from mapclick.session import ClickSession

    frames = io.Frames(c.clip)
    try:
        return ClickSession(frames, c.folder, spot, by, clip_name=c.clip.name, raw_root=c.raw_root,
                            processed_root=c.processed_root, **kw)
    except Exception:
        frames.close()
        raise


def click_all(cs: Any, clicks: dict[str, list[float]], frame: int = 2) -> None:
    for k, v in clicks.items():
        cs.click(k, v, frame)
