"""The key-frame strip: 6 to 8 skeleton frames around contact, drawn in memory as PNG bytes. Owner: aryan.

Pure drawing on arrays. The input is one swing as discovery's instruments see it (times in seconds with 0 at
contact, joints (n, 33, 3) in metres, hip-centred, y up, the contact row). Each frame is drawn from a fixed
three-quarter view (turned STRIP_VIEW_DEG about the vertical axis), so a timing along the line of the swing shows,
with the bones and joints in the player's orange (#FF8A3D, the product rule) on a dark ground, the frame's time
from contact written on it, and the label (MOCK for made-up swings) in the corner. All frames share one scale.

Nothing here opens a file: no video is read or written, and the PNG bytes stay in memory (cv2.imencode).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from coach.vision_check import DRAW_BONES, DRAW_JOINTS, ORANGE
from visionprops.errors import VisionPropsError

STRIP_TIMES_MS = (-60.0, -40.0, -25.0, -12.0, -4.0, 0.0, 12.0, 30.0)   # the frames asked for, around contact
MIN_FRAMES, MAX_FRAMES = 6, 8
STRIP_VIEW_DEG = 45.0
FRAME_W, FRAME_H = 240, 320
GROUND = (28, 28, 28)
TEXT = (235, 235, 235)


class StripError(VisionPropsError):
    """This swing cannot be drawn as a strip (too few frames around contact, or no joints)."""


@dataclass(frozen=True)
class Strip:
    """The drawn strip: one PNG per frame, the swing rows they show and their times from contact."""
    frames: tuple[bytes, ...]
    rows: tuple[int, ...]
    times_ms: tuple[float, ...]
    label: str


def pick_rows(times: np.ndarray, targets_ms: tuple[float, ...] = STRIP_TIMES_MS) -> list[int]:
    """The rows nearest each target time (within half the gap to its neighbour target), each used once."""
    t_ms = 1000.0 * np.asarray(times, float)
    rows: list[int] = []
    for k, target in enumerate(targets_ms):
        gaps = [abs(target - other) for other in targets_ms if other != target]
        reach = 0.5 * min(gaps) if gaps else math.inf
        i = int(np.nanargmin(np.abs(t_ms - target))) if np.isfinite(t_ms).any() else -1
        if i >= 0 and abs(t_ms[i] - target) <= reach and i not in rows:
            rows.append(i)
    return sorted(rows)


def _view(joints: np.ndarray) -> np.ndarray:
    """(frames, 33, 2) screen coordinates (right, up) of the turned view."""
    a = math.radians(STRIP_VIEW_DEG)
    u = joints[..., 0] * math.cos(a) - joints[..., 2] * math.sin(a)
    return np.stack([u, joints[..., 1]], axis=-1)


def _png(img: np.ndarray) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise StripError("the frame could not be encoded as PNG")
    return buf.tobytes()


def render_strip(swing: dict, label: str) -> Strip:
    """Draw the strip for one swing. Raises StripError when fewer than 6 frames around contact can be drawn."""
    import cv2

    times = np.asarray(swing.get("times"), float)
    joints = np.asarray(swing.get("joints"), float)
    if times.ndim != 1 or joints.ndim != 3 or joints.shape[0] != len(times) or joints.shape[1] < 33:
        raise StripError("the swing needs times (n,) and joints (n, 33, 3)")
    rows = [r for r in pick_rows(times) if np.isfinite(joints[r, DRAW_JOINTS]).any()][:MAX_FRAMES]
    if len(rows) < MIN_FRAMES:
        raise StripError(f"only {len(rows)} frames near contact have joints; a strip needs {MIN_FRAMES}")
    screen = _view(joints[rows][:, :33, :])
    used = screen[:, sorted({j for bone in DRAW_BONES for j in bone} | set(DRAW_JOINTS))]
    lo, hi = np.nanmin(used, axis=(0, 1)), np.nanmax(used, axis=(0, 1))
    span = float(max(hi[0] - lo[0], hi[1] - lo[1], 0.5))
    scale = 0.8 * min(FRAME_W, FRAME_H - 60) / span
    centre = 0.5 * (lo + hi)
    frames = []
    for k, r in enumerate(rows):
        img = np.full((FRAME_H, FRAME_W, 3), GROUND, np.uint8)

        def at(j: int, k: int = k) -> tuple[int, int] | None:
            p = screen[k, j]
            if not np.isfinite(p).all():
                return None
            return (int(round(FRAME_W / 2 + scale * (p[0] - centre[0]))),
                    int(round(FRAME_H / 2 + 20 - scale * (p[1] - centre[1]))))

        for a, b in DRAW_BONES:
            pa, pb = at(a), at(b)
            if pa and pb:
                cv2.line(img, pa, pb, ORANGE, 3, cv2.LINE_AA)
        for j in DRAW_JOINTS:
            p = at(j)
            if p:
                cv2.circle(img, p, 4, ORANGE, -1, cv2.LINE_AA)
        stamp = f"{1000.0 * times[r]:+.0f} ms"
        cv2.putText(img, stamp, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT, 1, cv2.LINE_AA)
        cv2.putText(img, label, (8, FRAME_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT, 1, cv2.LINE_AA)
        frames.append(_png(img))
    return Strip(frames=tuple(frames), rows=tuple(rows), times_ms=tuple(1000.0 * float(times[r]) for r in rows),
                 label=label)


__all__ = ["MAX_FRAMES", "MIN_FRAMES", "STRIP_TIMES_MS", "Strip", "StripError", "pick_rows", "render_strip"]
