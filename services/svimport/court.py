"""SwingVision's court coordinates to Ghost's tennis court frame. Owner: aryan.

Ghost's frame is serve/court.py's (aryan's serve package; its numbers are copied here, not imported, because
serve's isolation test forbids any importer, and tests/test_court.py checks the copy against serve's text): metres,
x across the court with 0 on the centre line and + to the right as seen from behind the near baseline, y along
the court from the outer edge of the near baseline, + towards the net (net at 11.885 m, far baseline 23.77 m).

SwingVision's frame, as seen in one real export (columns.yaml, frame): metres, origin the centre of the near
baseline (the camera's end), +x to the camera's right, +y away from the camera. So with the camera at the near
end the two frames are the same, and the conversion is

    court_x_m = flip * scale * sv_x                 (flip = -1 only if columns.yaml says flip_x)
    court_y_m = scale * sv_y + y_offset_m

That is the CAMERA frame (court_x_m, court_y_m in the tables). Ghost's serve table puts the hitter at the near
end, so the hitter frame turns a far-end hitter's shot 180 degrees about the court's centre:

    landing_x_m = -court_x_m,  landing_y_m = 23.77 - court_y_m     (Hit Side far)
    landing_x_m =  court_x_m,  landing_y_m = court_y_m             (Hit Side near, or no Hit Side)

so every shot's landing reads as if hit from the near baseline: landing_y_m above the net is the far half,
landing_depth_m = landing_y_m - 11.885 is the distance beyond the net, and a serve's landing_side_m is the
distance from the centre line towards the singles sideline (+ wide), as in serve's box coordinates.
"""

from __future__ import annotations

import math

# serve/court.py, copied
LENGTH_M = 23.77
DOUBLES_WIDTH_M = 10.97
SINGLES_WIDTH_M = 8.23
NET_Y_M = LENGTH_M / 2.0
SERVICE_FROM_NET_M = 6.40
BOX_WIDTH_M = SINGLES_WIDTH_M / 2.0


def wide_sign(side: str) -> float:
    """+1 when wide is +x (a serve from the ad side), -1 when wide is -x (from the deuce side); serve's rule."""
    if side not in ("deuce", "ad"):
        raise ValueError(f"side must be deuce or ad, not {side!r}")
    return -1.0 if side == "deuce" else 1.0


def to_camera(x: float | None, y: float | None, frame: dict[str, float]) -> tuple[float | None, float | None]:
    """SwingVision (x, y) to Ghost's camera frame; (None, None) when either is missing."""
    if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
        return None, None
    s = float(frame.get("scale_to_m", 1.0))
    flip = -1.0 if frame.get("flip_x") else 1.0
    return flip * s * x, s * y + float(frame.get("y_offset_m", 0.0))


def to_hitter(x: float | None, y: float | None, hit_side: str | None) -> tuple[float | None, float | None]:
    """Camera frame to hitter frame: a far-end shot turned 180 degrees about the court's centre."""
    if x is None or y is None:
        return None, None
    if hit_side == "far":
        return -x, LENGTH_M - y
    return x, y


def box_coords(x: float | None, y: float | None, side: str | None) -> tuple[float | None, float | None]:
    """Hitter-frame landing to serve's box coordinates (side_m, + wide; depth_m beyond the net)."""
    if x is None or y is None:
        return None, None
    depth = y - NET_Y_M
    if side not in ("deuce", "ad"):
        return None, depth
    return wide_sign(side) * x, depth


__all__ = ["BOX_WIDTH_M", "LENGTH_M", "NET_Y_M", "SERVICE_FROM_NET_M", "SINGLES_WIDTH_M", "box_coords",
           "to_camera", "to_hitter", "wide_sign"]
