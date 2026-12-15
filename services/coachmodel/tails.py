"""The physics tails: launch (speed, elevation, direction) to outcome, vectorised, toy physics. Owner: aryan.

No drag and no spin (ASSUMED). "wall": the ball flies from contact height y0 to a vertical plane at distance D.
"box": the ball flies from height y0 to the floor and must clear a net and land in a box. Angles are in degrees,
speeds in m/s, lengths in m, scores in pts. Every input may be a numpy array of any shape (they broadcast).
Floor (a departure from the spec's formulas, stated in the doc): heights are above the floor, so a ball whose
parabola would be below the floor at the wall (or at the net) has landed first, and its height there is taken as
0. Without this, a very slow shot's "height at the wall" diverges to minus infinity and one shot can cost 1e8 pts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from coachmodel.params import BOX_A_BRACKET, FLOOR_M, G_ACC, WALL_IN_MISS_M


@dataclass(frozen=True)
class TailOut:
    score: np.ndarray
    miss_u: np.ndarray
    miss_v: np.ndarray
    inn: np.ndarray  # bool


def wall(v, a, b, geom: dict) -> TailOut:
    """Wall tail: lateral x = D tan b, t = D / (v cos a cos b), height y = max(y0 + v sin(a) t - g t^2 / 2, 0)."""
    ar, br = np.radians(a), np.radians(b)
    d = geom["D"]
    x = d * np.tan(br)
    t = d / (v * np.cos(ar) * np.cos(br))
    y = np.maximum(geom["y0"] + v * np.sin(ar) * t - 0.5 * G_ACC * t * t, FLOOR_M)
    mu, mv = x - geom["x_t"], y - geom["y_t"]
    miss = np.hypot(mu, mv)
    score = v - geom["penalty"] * miss
    inn = miss < WALL_IN_MISS_M
    if geom.get("tin") is not None:
        inn = inn & (y > geom["tin"])
    return TailOut(score, mu, mv, inn)


def _rect_distance(x, z, x_lo, x_hi, z_lo, z_hi):
    dx = np.maximum(np.maximum(x_lo - x, 0.0), x - x_hi)
    dz = np.maximum(np.maximum(z_lo - z, 0.0), z - z_hi)
    return np.hypot(dx, dz)


def box(v, a, b, geom: dict) -> TailOut:
    """Box tail: flight to the floor from y0, net at depth x_n, landing box [x_n, x_s] x [z_lo, z_hi]."""
    ar, br = np.radians(a), np.radians(b)
    vs, vh = v * np.sin(ar), v * np.cos(ar)
    t = (vs + np.sqrt(vs * vs + 2.0 * G_ACC * geom["y0"])) / G_ACC
    depth = vh * t * np.cos(br)
    lateral = vh * t * np.sin(br)
    t_n = geom["x_n"] / (vh * np.cos(br))
    h_n = np.maximum(geom["y0"] + vs * t_n - 0.5 * G_ACC * t_n * t_n, FLOOR_M)
    d_net = np.maximum(0.0, geom["net_h"] - h_n)
    d_out = _rect_distance(depth, lateral, geom["x_n"], geom["x_s"], geom["z_lo"], geom["z_hi"])
    score = v - geom["c_out"] * d_out - geom["c_net"] * d_net
    return TailOut(score, lateral - geom["z_t"], depth - geom["x_t"], (d_out == 0.0) & (d_net == 0.0))


def run(physics: str, geom: dict, v, a, b) -> TailOut:
    if physics == "wall":
        return wall(v, a, b, geom)
    if physics == "box":
        return box(v, a, b, geom)
    raise ValueError(f"unknown physics tail {physics!r}; use 'wall' or 'box'")


def score_only(physics: str, geom: dict, v, a, b) -> np.ndarray:
    return run(physics, geom, v, a, b).score


def aim_angles(physics: str, geom: dict, v: float) -> tuple[float, float] | None:
    """(a0, b0) in deg that hit the pack's target at speed v; None when no angle does.

    wall: closed form, the flatter of the two roots. box: bisection on [-15, 30] deg for the horizontal range.
    """
    if physics == "wall":
        b0 = float(np.degrees(np.arctan2(geom["x_t"], geom["D"])))
        dd = geom["D"] / np.cos(np.radians(b0))  # horizontal path length to the plane
        k = G_ACC * dd * dd / (2.0 * v * v)
        disc = dd * dd - 4.0 * k * (geom["y_t"] - geom["y0"] + k)
        if not np.isfinite(disc) or disc < 0.0:
            return None
        tan_a = (dd - np.sqrt(disc)) / (2.0 * k)
        return float(np.degrees(np.arctan(tan_a))), b0
    if physics == "box":
        b0 = float(np.degrees(np.arctan2(geom["z_t"], geom["x_t"])))
        target = float(np.hypot(geom["x_t"], geom["z_t"]))

        def reach(a_deg: float) -> float:
            ar = np.radians(a_deg)
            vs = v * np.sin(ar)
            t = (vs + np.sqrt(vs * vs + 2.0 * G_ACC * geom["y0"])) / G_ACC
            return float(v * np.cos(ar) * t) - target

        lo, hi = BOX_A_BRACKET
        f_lo, f_hi = reach(lo), reach(hi)
        if not (np.isfinite(f_lo) and np.isfinite(f_hi)) or f_lo * f_hi > 0.0:
            return None
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            f_mid = reach(mid)
            if f_lo * f_mid <= 0.0:
                hi = mid
            else:
                lo, f_lo = mid, f_mid
        return 0.5 * (lo + hi), b0
    raise ValueError(f"unknown physics tail {physics!r}; use 'wall' or 'box'")
