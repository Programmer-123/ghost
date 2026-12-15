"""The tennis court in metres and the hitter's frame for a groundstroke's landing. Owner: aryan.

Sizes are services/serve/court.py's (ITF, to the lines' outer edges), copied, not imported: serve keeps importers
out, and rallytrack, whose rows this package reads, uses the same numbers (rallytrack/court.py mirrors serve's).
tests/test_court.py checks every size against serve's text.

Court coordinates are rallytrack's and serve's: x across, 0 on the centre line, + to the right as the camera behind
the near baseline sees it; y along from the outer edge of the near baseline; z up.

The hitter's frame is serve's box frame (serve/court.py to_box) turned to face whichever end hits:

    side_m   from the centre line, + to the hitter's right as they face the net
    depth_m  beyond the net, towards the far baseline (the service line is at 6.40, the baseline at 11.885)

For a shot from the near end it is serve's ad-box frame exactly (side = x, depth = y - 11.885); from the far end
both axes turn round (side = -x, depth = 11.885 - y). The landing's one-SD uncertainty along court x and y is the
same along side and depth, since the frame only flips signs. The half court a groundstroke must land in, lines in,
is side from -4.115 to 4.115 and depth from 0 to 11.885.
"""

from __future__ import annotations

LENGTH_M = 23.77
SINGLES_WIDTH_M = 8.23
DOUBLES_WIDTH_M = 10.97
NET_Y_M = LENGTH_M / 2.0  # 11.885
SERVICE_FROM_NET_M = 6.40
CENTRE_LINE_HALF_M = 0.025
BOX_WIDTH_M = SINGLES_WIDTH_M / 2.0  # 4.115
HALF_DEPTH_M = NET_Y_M  # net to baseline: 11.885
SIDE_MIN_M, SIDE_MAX_M = -BOX_WIDTH_M, BOX_WIDTH_M
ENDS = ("near", "far")
HANDS = ("right", "left")


def end_sign(end: str) -> float:
    """+1 for a shot from the near end, -1 from the far end (ValueError for anything else)."""
    if end not in ENDS:
        raise ValueError(f"the hitter's end must be near or far, not {end!r}")
    return 1.0 if end == "near" else -1.0


def to_frame(x: float, y: float, end: str) -> tuple[float, float]:
    """Court (x, y) to the hitter's frame (side_m, depth_m) for a shot from `end` (module doc)."""
    s = end_sign(end)
    return s * x, s * (y - NET_Y_M)


def from_frame(side_m: float, depth_m: float, end: str) -> tuple[float, float]:
    """The hitter's frame back to court (x, y)."""
    s = end_sign(end)
    return s * side_m, NET_Y_M + s * depth_m


def own_half(x: float, y: float, end: str) -> tuple[float, float]:
    """A bounce in the hitter's own half as (side_m, from_baseline_m): + to the hitter's right as they face the
    net, and how far inside their own baseline (an incoming ball's bounce)."""
    s = end_sign(end)
    return s * x, (y if end == "near" else LENGTH_M - y)


__all__ = ["BOX_WIDTH_M", "CENTRE_LINE_HALF_M", "DOUBLES_WIDTH_M", "ENDS", "HALF_DEPTH_M", "HANDS", "LENGTH_M",
           "NET_Y_M", "SERVICE_FROM_NET_M", "SIDE_MAX_M", "SIDE_MIN_M", "SINGLES_WIDTH_M", "end_sign", "from_frame",
           "own_half", "to_frame"]
