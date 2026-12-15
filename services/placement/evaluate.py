"""One phone placement judged against what mapclick, bounce and the wall finder need. Owner: aryan.

For a placement (lens, position, aim) it says which front wall marks and floor points are in frame (at least
MARGIN_PX inside every edge), whether mapclick's wall map and bounce's floor map can be solved (rules.py), whether
the landing zone (5 to 9 m from the front wall, full width) and the player's whole body at the forehand contact
spots are in view, and how wide the ball is in pixels at the front wall. Every number is the geometric model's
output for a planned placement: PREDICTED, from ASSUMED inputs (lenses.ASSUMPTIONS).

A requirement's margin is its spare pixels beyond MARGIN_PX: for the wall, the second best mark on the worse side;
for the floor, the fourth best floor point; for the zone and the body, the worst point. A placement passes when
every margin is 0 or more. Aim slack is the smallest margin turned into degrees at the lens's focal length.
zone="forehand-half" makes the landing zone's forehand half (the middle line to the forehand wall) the requirement
instead of the full width, for a session of forehand straight drives only; the default is the full width.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from placement import court, rules
from placement.camera import OUTSIDE, Camera, camera, insets, vfov_deg
from placement.lenses import BALL_GOOD_PX, BALL_MIN_PX, LENSES, MARGIN_PX

LABEL = "PREDICTED"
FPS = (240, 60)
ZONES = {"full": "full width", "forehand-half": "forehand half"}  # the landing zone requirement, in plain words


class PlacementError(ValueError):
    """A placement that cannot be judged: say what is wrong and what to give instead."""


@dataclass(frozen=True)
class Placement:
    lens: str
    hfov_deg: float
    x: float  # court x of the lens, from the left wall
    z: float  # court z of the lens, from the front wall (more than 9.75 is behind the back wall glass)
    height_m: float
    yaw_deg: float  # right of square to the front wall
    pitch_deg: float  # up; tilted down is negative
    width: int = 1920
    height: int = 1080
    hand: str = "right"

    def cam(self) -> Camera:
        return camera(np.array([self.x, self.height_m, self.z]), self.yaw_deg, self.pitch_deg, self.hfov_deg,
                      self.width, self.height)

    @property
    def from_forehand_m(self) -> float:
        return court.W - self.x if self.hand == "right" else self.x

    @property
    def behind_glass_m(self) -> float | None:
        return self.z - court.L if self.z > court.L else None

    @property
    def where(self) -> str:
        return "behind the back wall glass" if self.z > court.L else "on court"


def make(lens: str = "1x", *, from_forehand_m: float, height_m: float, yaw_deg: float = 0.0, pitch_deg: float = 0.0,
         from_front_m: float | None = None, behind_glass_m: float | None = None, hfov_deg: float | None = None,
         width: int = 1920, height: int = 1080, hand: str = "right") -> Placement:
    """A placement from the measurements aryan takes on court (distances from the walls, lens height, aim)."""
    if lens not in LENSES and hfov_deg is None:
        raise PlacementError(f"unknown lens {lens!r}: use one of {', '.join(LENSES)}, or give --hfov")
    if (from_front_m is None) == (behind_glass_m is None):
        raise PlacementError("give the phone's distance from the front wall OR behind the back wall glass, not both")
    if width < height or width < 64 or height < 64:
        raise PlacementError(f"the frame must be landscape and at least 64 px: got {width} x {height}")
    if not 0.0 <= from_forehand_m <= court.W:
        raise PlacementError(f"the phone must be between the side walls (0 to {court.W} m from the forehand wall), "
                             f"got {from_forehand_m}")
    z = float(from_front_m) if from_front_m is not None else court.L + float(behind_glass_m)  # type: ignore[arg-type]
    if not 0.5 < z < 30.0 or (behind_glass_m is not None and behind_glass_m < 0):
        raise PlacementError(f"the phone must be 0.5 to 30 m from the front wall, got {z:.2f} m")
    if not 0.05 <= height_m <= 4.0:
        raise PlacementError(f"the lens height must be 0.05 to 4 m, got {height_m}")
    if not (-80.0 <= pitch_deg <= 80.0 and -90.0 <= yaw_deg <= 90.0):
        raise PlacementError("aim the phone at the front wall: yaw within 90 deg, pitch within 80 deg")
    hf = float(hfov_deg) if hfov_deg is not None else LENSES[lens].hfov_deg
    return Placement(lens, hf, court.forehand_x(from_forehand_m, hand), z, float(height_m), float(yaw_deg),
                     float(pitch_deg), int(width), int(height), hand)


def sets(hand: str = "right", player_height_m: float = court.PLAYER_HEIGHT_M) -> dict[str, np.ndarray]:
    """The point sets every placement is judged on, in court coordinates."""
    zone = court.zone_points()
    half = HALF_ZONE if hand == "right" else np.array([x <= court.HALF_X + 1e-9 for z in court.ZONE_Z
                                                       for x in court.ZONE_X])
    return {"wall": np.array([court.WALL_POINTS[n] for n in WALL_NAMES], float),
            "floor": np.array([court.FLOOR_POINTS[n] for n in FLOOR_NAMES], float),
            "zone": zone, "zone_half": zone[half], "body": court.body_points(hand, player_height_m),
            "target": court.target_point(hand)[None, :]}


WALL_NAMES = tuple(court.WALL_POINTS)
FLOOR_NAMES = tuple(court.FLOOR_POINTS)
WALL_SIDE_IDX = {s: [WALL_NAMES.index(n) for n in ms] for s, ms in rules.WALL_SIDES.items()}


HALF_ZONE = np.array([x >= court.HALF_X - 1e-9 for z in court.ZONE_Z for x in court.ZONE_X])  # right-hander's half


def margins(ins: dict[str, np.ndarray], margin_px: float = MARGIN_PX) -> dict[str, np.ndarray]:
    """Each requirement's spare pixels (n_cams,) from the insets (n_cams, n_pts) of each point set. zone_half is the
    landing zone's forehand half only (a context number, not a requirement)."""
    k = rules.WALL_PER_SIDE
    wall = np.min(np.stack([np.sort(ins["wall"][:, idx], axis=1)[:, -k] for idx in WALL_SIDE_IDX.values()]), axis=0)
    m = rules.MIN_FLOOR_POINTS
    floor = -np.partition(-ins["floor"], m - 1, axis=1)[:, m - 1]
    out = {"wall": wall, "floor": floor, "zone": ins["zone"].min(axis=1), "body": ins["body"].min(axis=1)}
    out = {key: val - margin_px for key, val in out.items()}
    out["all"] = np.min(np.stack(list(out.values())), axis=0)
    half = ins.get("zone_half")
    if half is not None:
        out["all_half"] = np.minimum(np.minimum(out["wall"], out["floor"]), np.minimum(out["body"],
                                                                                       half.min(axis=1) - margin_px))
    return out


def _clip(m: float) -> float:
    """A margin for the record: pixels, with anything behind the lens or far outside shown as -9999."""
    return round(max(float(m), -9999.0), 1)


def hidden_share(lens_xyz: np.ndarray, hand: str = "right", player_height_m: float = court.PLAYER_HEIGHT_M) -> float:
    """Share of the front wall strike area whose line of sight passes through the player's body at the middle
    contact spot (a vertical cylinder BODY_HALF_WIDTH_M in radius, player_height_m tall). ASSUMED body shape."""
    c = court.contact_centre(hand)
    T = court.target_grid(hand)
    P = np.asarray(lens_xyz, float)[None, :]
    d = T - P
    dxz = d[:, [0, 2]]
    rel = (c[[0, 2]] - P[0, [0, 2]])[None, :]
    s = np.clip(np.sum(dxz * rel, axis=1) / np.maximum(np.sum(dxz * dxz, axis=1), 1e-12), 0.0, 1.0)
    gap = np.hypot(*(rel - s[:, None] * dxz).T)
    y = P[0, 1] + s * d[:, 1]
    hidden = (gap <= court.BODY_HALF_WIDTH_M) & (y <= player_height_m) & (s > 0.0) & (s < 1.0)
    return float(hidden.mean())


def _aim_point(cam: Camera) -> dict[str, Any]:
    """Where the middle of the picture lands: the floor or the front wall, named after the nearest court mark."""
    fwd = cam.R[2]
    C = cam.C
    s_floor = -C[1] / fwd[1] if fwd[1] < -1e-9 else math.inf
    s_wall = -C[2] / fwd[2] if fwd[2] < -1e-9 else math.inf
    if not math.isfinite(min(s_floor, s_wall)):
        return {"surface": "none", "text": "the middle of the picture sees no court surface"}
    if s_floor < s_wall:
        p = C + s_floor * fwd
        pts = court.FLOOR_POINTS
        best = min(pts, key=lambda k: float(np.hypot(pts[k][0] - p[0], pts[k][2] - p[2])))
        dist = float(np.hypot(pts[best][0] - p[0], pts[best][2] - p[2]))
        text = ("aim at the T" if best == "t_point" and dist <= 0.6 else
                f"aim at the floor {p[2]:.1f} m from the front wall, {court.W - p[0]:.1f} m from the right wall")
        return {"surface": "floor", "court_xyz_m": [round(float(v), 2) for v in p], "nearest": best,
                "nearest_m": round(dist, 2), "text": text}
    p = C + s_wall * fwd
    return {"surface": "front wall", "court_xyz_m": [round(float(v), 2) for v in p],
            "text": f"aim at the front wall {p[1]:.1f} m up, {court.W - p[0]:.1f} m from the right wall"}


def required(zone: str) -> str:
    """The margins() key a placement must keep at 0 or more for this landing zone requirement."""
    if zone not in ZONES:
        raise PlacementError(f"the landing zone requirement is one of {', '.join(ZONES)}, got {zone!r}")
    return "all_half" if zone == "forehand-half" else "all"


def evaluate(pl: Placement, *, player_height_m: float = court.PLAYER_HEIGHT_M,
             margin_px: float = MARGIN_PX, zone: str = "full") -> dict[str, Any]:
    """Every check for one placement, as a JSON-ready record (PREDICTED; report only)."""
    key = required(zone)
    cam = pl.cam()
    pts = sets(pl.hand, player_height_m)
    ins = {k: insets(v - cam.C, cam.R[None], cam.f, cam.width, cam.height) for k, v in pts.items()}
    mg = {k: float(v[0]) for k, v in margins(ins, margin_px).items()}
    half_ok = ins["zone_half"][0] >= margin_px
    half_margin = float(ins["zone_half"][0].min()) - margin_px
    wall_in = [n for n, i in zip(WALL_NAMES, ins["wall"][0]) if i >= margin_px]
    floor_in = [n for n, i in zip(FLOOR_NAMES, ins["floor"][0]) if i >= margin_px]

    def marks(names: tuple[str, ...], X: np.ndarray, iv: np.ndarray) -> dict[str, Any]:
        uv = cam.project(X)
        return {n: {"px": None if not np.all(np.isfinite(p)) else [round(float(p[0]), 1), round(float(p[1]), 1)],
                    "inset_px": None if i <= OUTSIDE / 2 else round(float(i), 1), "in_frame": bool(i >= margin_px)}
                for n, p, i in zip(names, uv, iv)}

    zone_ok = ins["zone"][0] >= margin_px
    body_ok = ins["body"][0] >= margin_px
    tgt = pts["target"]
    depth_t = float(cam.depth(tgt)[0])
    ball_px = cam.f * court.BALL_D_M / depth_t if depth_t > 0 else 0.0
    span = court.target_grid(pl.hand)
    dep = cam.depth(span)
    ball_span = cam.f * court.BALL_D_M / dep[dep > 0] if np.any(dep > 0) else np.array([0.0])
    zdep = cam.depth(pts["zone"])
    zone_ball = cam.f * court.BALL_D_M / zdep[zdep > 0] if np.any(zdep > 0) else np.array([0.0])
    step = {str(fps): round(court.DRIVE_SPEED_AT_WALL_MPS / fps * cam.f / depth_t, 1) if depth_t > 0 else None
            for fps in FPS}
    verdict = "good" if ball_px >= BALL_GOOD_PX else "usable" if ball_px >= BALL_MIN_PX else "too small"
    seen = cam.floor_seen_to_z()
    slack = math.degrees(math.atan(max(mg[key], 0.0) / cam.f))
    return {
        "label": LABEL, "report_only": True,
        "placement": {**asdict(pl), "from_forehand_wall_m": round(pl.from_forehand_m, 2),
                      "from_front_wall_m": round(pl.z, 2),
                      "behind_back_glass_m": None if pl.behind_glass_m is None else round(pl.behind_glass_m, 2),
                      "where": pl.where, "vfov_deg": round(vfov_deg(pl.width, pl.height, pl.hfov_deg), 1),
                      "focal_px": round(cam.f, 1),
                      "lens_name": LENSES[pl.lens].name if pl.lens in LENSES else pl.lens},
        "margin_px": _clip(mg[key]), "passes_all": bool(mg[key] >= 0.0), "aim_slack_deg": round(slack, 1),
        "wall": {"solvable": rules.wall_solvable(wall_in), "missing": rules.wall_missing(wall_in),
                 "in_frame": wall_in, "n_in_frame": len(wall_in), "self_check": len(wall_in) >= 5,
                 "margin_px": _clip(mg["wall"]), "marks": marks(WALL_NAMES, pts["wall"], ins["wall"][0])},
        "floor": {"solvable": rules.floor_solvable(floor_in + wall_in), "missing": rules.floor_missing(
                  floor_in + wall_in), "in_frame": floor_in, "n_in_frame": len(floor_in),
                  "margin_px": _clip(mg["floor"]),
                  "floor_seen_to_z_m": None if seen is None else round(seen, 2),
                  "marks": marks(FLOOR_NAMES, pts["floor"], ins["floor"][0])},
        "zone": {"all_in_view": bool(zone_ok.all()), "n_in_view": int(zone_ok.sum()), "n_points": int(len(zone_ok)),
                 "margin_px": _clip(mg["zone"]), "forehand_half_in_view": bool(half_ok.all()),
                 "ball_px": {"min": round(float(zone_ball.min()), 1), "max": round(float(zone_ball.max()), 1)},
                 "requirement": ZONES[zone], "n_half_in_view": int(half_ok.sum()), "n_half_points": int(len(half_ok)),
                 "forehand_half_margin_px": _clip(half_margin),
                 "required_in_view": bool(half_ok.all() if zone == "forehand-half" else zone_ok.all())},
        "body": {"all_in_view": bool(body_ok.all()), "n_in_view": int(body_ok.sum()), "n_points": int(len(body_ok)),
                 "margin_px": _clip(mg["body"]), "player_height_m": player_height_m,
                 "target_hidden_share": round(hidden_share(cam.C, pl.hand, player_height_m), 2)},
        "ball": {"px_at_target": round(ball_px, 2), "px_over_strike_area": {
                 "min": round(float(ball_span.min()), 2), "max": round(float(ball_span.max()), 2)},
                 "verdict": verdict, "good_px": BALL_GOOD_PX, "min_px": BALL_MIN_PX,
                 "step_px_per_frame": step, "speed_mps": court.DRIVE_SPEED_AT_WALL_MPS,
                 "lens_240fps": LENSES[pl.lens].slomo_240 if pl.lens in LENSES else "check"},
        "aim": _aim_point(cam),
    }
