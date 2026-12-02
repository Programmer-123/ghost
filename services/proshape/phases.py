"""Four phase marks for one swing, from video only, so pro clips and the player are
marked by exactly the same rule.

- contact: peak racket-hand speed relative to the hips. A proxy: the ball is struck
  a few milliseconds either side. For shape this is the same rule for everyone, so
  never mix it with sound-timed contact when comparing to a pro.
- top: within 0.6 s before contact, the frame where the hand is furthest from where
  it will be at contact (the top of the backswing).
- forward: the first frame after top where the hand has covered 15% of the way from
  top to contact (the start of the forward swing).
- finish: within 0.4 s after contact, the frame where the hand is furthest from the
  contact point (the end of the follow-through).

Top and finish are extremes of a smooth distance, so a frame either side changes the
pose very little. That is what makes them usable at broadcast frame rates. An
earlier speed-threshold version moved by up to 30 degrees of elbow angle when the
same swing was resampled to 60 fps; see sensitivity.py --check.
"""

from __future__ import annotations

import numpy as np

from pipeline.pose import smooth
from proshape import PHASES
from proshape.joints import R_WR, hip_mid, torso_length
from proshape.skeleton import Track

LOOK_BACK_S = 0.6
LOOK_AHEAD_S = 0.4
FORWARD_FRAC = 0.15
SMOOTH_S = 0.05


def hand_path(track: Track) -> np.ndarray:
    """Racket-hand position relative to the hips, smoothed, in torso lengths."""
    if len(track) < 3:
        raise ValueError("Need at least three frames")
    rel = track.world[:, R_WR] - hip_mid(track.world)
    win = max(1, int(round(SMOOTH_S * track.fps_real)) | 1)
    if win > 1:
        rel = smooth(rel, win)
    return rel / torso_length(track.world)


def hand_speed(track: Track) -> np.ndarray:
    """Racket-hand speed relative to the hips, in torso lengths per real second."""
    return np.linalg.norm(np.gradient(hand_path(track), track.t, axis=0), axis=1)


def _nanargmax(x: np.ndarray, offset: int, fallback: int) -> int:
    return offset + int(np.nanargmax(x)) if np.isfinite(x).any() else fallback


def phase_marks(track: Track, contact: int | None = None,
                window: tuple[int, int] | None = None) -> dict:
    path = hand_path(track)
    v = np.linalg.norm(np.gradient(path, track.t, axis=0), axis=1)
    n = len(v)
    lo, hi = window if window else (0, n)
    lo, hi = max(0, lo), min(n, hi)
    if contact is None:
        if not np.isfinite(v[lo:hi]).any():
            raise ValueError("Racket hand never tracked in this window")
        contact = lo + int(np.nanargmax(v[lo:hi]))
    if not np.isfinite(path[contact]).all():
        raise ValueError("Racket hand not tracked at contact")

    back = max(1, int(round(LOOK_BACK_S * track.fps_real)))
    ahead = max(1, int(round(LOOK_AHEAD_S * track.fps_real)))
    a, b = max(0, contact - back), min(n - 1, contact + ahead)

    d_contact = np.linalg.norm(path - path[contact], axis=1)
    top = _nanargmax(d_contact[a:contact + 1], a, a)
    finish = _nanargmax(d_contact[contact:b + 1], contact, b)

    d_top = np.linalg.norm(path - path[top], axis=1)
    span = d_top[contact]
    forward = contact
    if np.isfinite(span) and span > 0 and contact > top:
        target = FORWARD_FRAC * span
        for i in range(top + 1, contact + 1):
            if np.isfinite(d_top[i]) and d_top[i] >= target:
                prev = d_top[i - 1]
                forward = i - 1 if (i - 1 > top and np.isfinite(prev)
                                    and target - prev < d_top[i] - target) else i
                break
    forward = min(max(forward, top), contact)

    t = track.t
    return {
        "top": int(top), "forward": int(forward), "contact": int(contact), "finish": int(finish),
        "peak_speed": float(v[contact]),
        "forward_s": float(t[contact] - t[forward]),
        "top_to_contact_s": float(t[contact] - t[top]),
        "swing_s": float(t[finish] - t[top]),
        "frame_s": float(1.0 / track.fps_real),
        "ordered": bool(top < forward < contact < finish),
    }


def phase_frames(marks: dict) -> dict[str, int]:
    return {p: int(marks[p]) for p in PHASES}
