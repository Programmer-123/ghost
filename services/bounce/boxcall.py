"""One ball against the taped box: IN, OUT, UNSURE (too close to call) or NOT SEEN (with the finder's why).
Owner: aryan.

The ball's bounce comes from bounce's finder (finder.py, unchanged): the kink in the ball's image track, fitted with
two ballistic arcs through the corner camera, and its pixel (the ball's centre at touch-down, `Bounce.px`). The
pixel is mapped through the box's own map (boxmap.py: the 4 corners' exact homography, with the ball's height) into
the box's frame: from the forehand side wall (x) and from the front wall (z), where the box is exactly the plan's
metres. Its sd per axis is the finder's fit, bounce time and pixel registration parts (parts_cm, in metres on the
floor) and the box map's own local error at that pixel (the corners' click error), added in quadrature.

The call. The box's open edges are its inner side (x = hi) and its two ends (z = near, z = far); its outer side is
the forehand side wall, where no ball lands beyond, so it is never an edge to cross. The 2 SD region is the ellipse
of the floor point's sd per axis at CALL_K = 2:
- IN when the point is inside and every open edge is at least CALL_K of its own sd away (the 2 SD region is inside);
- OUT when the point is outside and the 2 SD region does not reach the box (its Mahalanobis distance to the box is at
  least CALL_K);
- UNSURE otherwise: the 2 SD region crosses an edge ("too close to call");
- NOT SEEN when the finder found no bounce, with the finder's own why.
A ball on the tape is IN: the corners are the tape's outer corners, so the tape is inside the box.

The distance to the nearest edge is signed (positive inside, negative outside, metres) with its sd along that edge's
normal (for a point outside a corner, along the line to the corner).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from bounce.boxmap import BoxMap
from bounce.finder import Bounce

CALL_K = 2.0
CALLS = ("IN", "OUT", "UNSURE", "NOT SEEN")
FIT_PARTS = ("fit", "time", "registration")  # the finder's parts carried into the call (columns across, along)


@dataclass
class BallCall:
    ball: int
    hit_id: str
    t_wall_s: float | None
    call: str
    why: str
    bounce_px: list[float] | None = None
    frame: int | None = None
    t_bounce_s: float | None = None
    x_m: float | None = None  # from the forehand side wall, in the box's frame
    z_m: float | None = None  # from the front wall, in the box's frame
    sd_x_m: float | None = None
    sd_z_m: float | None = None
    edge: str = ""  # the nearest open edge: inner side, near end, far end (or a corner)
    edge_dist_m: float | None = None  # signed: + inside, - outside
    edge_dist_sd_m: float | None = None
    sds_from_edge: float | None = None
    parts_cm: dict[str, list[float]] | None = None  # the finder's parts and the box map's (across, along), cm
    finder_court_xz: list[float] | None = None  # the finder's own floor point in court x, z (its camera's)

    def row(self) -> dict[str, Any]:
        return asdict(self)


def decide(x: float, z: float, sx: float, sz: float, lo: float, hi: float, near: float, far: float,
           on_wall: bool = True, k: float = CALL_K) -> tuple[str, str, float, float, float]:
    """(call, nearest edge, signed distance m, its sd m, sds from the edge) for a floor point and its sd per axis
    against the box [lo, hi] x [near, far] (from the forehand wall, from the front wall). on_wall: lo is the side
    wall, never an edge."""
    sx, sz = max(sx, 1e-6), max(sz, 1e-6)
    out_x = max(0.0, x - hi) + (0.0 if on_wall else max(0.0, lo - x))
    out_z = max(0.0, near - z, z - far)
    if out_x == 0.0 and out_z == 0.0:
        cands = [("inner side", hi - x, sx), ("near end", z - near, sz), ("far end", far - z, sz)]
        if not on_wall:
            cands.append(("outer side", x - lo, sx))
        name, d, s = min(cands, key=lambda c: c[1] / c[2])
        sig = d / s
        return ("IN" if sig >= k else "UNSURE"), name, d, s, sig
    maha = math.hypot(out_x / sx, out_z / sz)
    d = math.hypot(out_x, out_z)
    s = math.sqrt((out_x * sx) ** 2 + (out_z * sz) ** 2) / d
    name = ("beyond the corner" if out_x and out_z else "beyond the inner side" if out_x else
            "short of the near end" if z < near else "beyond the far end")
    return ("OUT" if maha >= k else "UNSURE"), name, -d, s, -maha


def judge(ball: int, t_wall_s: float | None, b: Bounce, bm: BoxMap) -> BallCall:
    """One ball's call (module doc)."""
    base = BallCall(ball, b.hit_id, t_wall_s, "NOT SEEN", b.why or "no bounce found")
    if not b.found or b.px is None:
        base.frame, base.t_bounce_s = b.frame, b.t_bounce_s
        return base
    px = np.asarray(b.px, float)
    xz = bm.floor_of(px[None, :])[0]
    sd_map = bm.local_sd(px[None, :])[0]
    parts = b.parts_cm or {}
    fit = np.array([parts.get(p, [0.0, 0.0]) for p in FIT_PARTS], float) / 100.0  # rows parts; columns x, z
    sd = np.sqrt((fit ** 2).sum(axis=0) + sd_map ** 2)
    plan = bm.plan
    x_fh = plan.from_forehand(float(xz[0]))
    call, edge, d, s, sig = decide(x_fh, float(xz[1]), float(sd[0]), float(sd[1]), plan.lo_m, plan.hi_m,
                                   plan.near_m, plan.far_m, plan.on_wall)
    why = {"IN": f"inside, {sig:.1f} sd from the {edge}",
           "OUT": f"outside ({edge}), {abs(sig):.1f} sd from the box",
           "UNSURE": f"too close to call: the 2 SD region crosses the {edge if d >= 0 else 'box edge'} "
                     f"({sig:+.1f} sd)"}[call]
    pc = {p: [round(100 * float(v), 2) for v in fit[i]] for i, p in enumerate(FIT_PARTS)}
    pc["box_map"] = [round(100 * float(v), 2) for v in sd_map]
    return BallCall(ball, b.hit_id, t_wall_s, call, why, [round(float(v), 1) for v in px], b.frame, b.t_bounce_s,
                    round(x_fh, 4), round(float(xz[1]), 4), round(float(sd[0]), 4), round(float(sd[1]), 4), edge,
                    round(d, 4), round(s, 4), round(sig, 2), pc,
                    None if b.court_xz is None else [round(float(v), 3) for v in b.court_xz])


def set_line(calls: list[BallCall]) -> dict[str, Any]:
    """The set's count, its words and its RANGE [IN, IN + UNSURE + NOT SEEN] (BOXCOUNT_BARS.md)."""
    n = len(calls)
    k = {c: sum(1 for x in calls if x.call == c) for c in CALLS}
    words = f"IN {k['IN']} of {n} ({k['UNSURE']} too close to call, {k['NOT SEEN']} not seen)"
    return {"balls": n, "in": k["IN"], "out": k["OUT"], "unsure": k["UNSURE"], "not_seen": k["NOT SEEN"],
            "words": words, "range": [k["IN"], k["IN"] + k["UNSURE"] + k["NOT SEEN"]],
            "decided": k["IN"] + k["OUT"]}
