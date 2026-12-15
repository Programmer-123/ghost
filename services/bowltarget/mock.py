"""A MOCK net session to try bowling target mode on: three blocks, three targets. Owner: aryan.

Every number here is made up (MOCK), drawn from a seeded generator, and every file it writes says MOCK. The made-up
world: a right-arm seamer bowling over the wicket, filmed by the MOCK phone behind the bowler (camera.py). Three
blocks, each with its own target:

- good-length: a good length (6.00 to 8.00 m) in the off-stump channel, to a right-hand batter, 24 deliveries. The
  in-zone deliveries are made with a firmer front knee (KNEE_PLANT_DEG straighter) than the misses, so the block has
  enough deliveries on both sides for the test to run and one measure to find.
- yorkers: a yorker length on the stumps to a LEFT-hand batter (the per-block batter), 16 deliveries: too few in
  the zone for the test, and yorker lengths seen from behind the bowler are coarse, so some are too close to call.
- short: a short length in the off-stump channel, 10 deliveries.

Each delivery's true pitching point is drawn for its planned kind (in, too full, too short, wide of off, down leg,
on the edge, or a full toss with no pitching point), then "clicked" the way the table's error model says a click is
taken (deliveries.py): on the ground, within half a frame of travel along the ball's path, with MOCK click noise of
the table's own ASSUMED size (PITCH_CLICK_SD_PX), so the stated uncertainty is honest here. The crease corners are
the MOCK camera's projections with MOCK click noise, plus two optional tape marks. The radar was MOCK-read for most
deliveries and typed on the page; the body and watch measures go in measures.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bowltarget import camera as cm
from bowltarget import io
from bowltarget import pitch as pt
from bowltarget.deliveries import PITCH_CLICK_SD_PX, PITCH_SPEED_SHARE
from bowltarget.targets import plan as make_plan

NAME = "mock-2026-12-20-nets"
CLIP = "MOCK (no clip)"
BOWLING = {"bowler_arm": "right", "bowling_side": "over", "batter": "right",
           "targets": {"good-length": {"length": "good", "line": "off"},
                       "yorkers": {"length": "yorker", "line": "middle", "batter": "left"},
                       "short": {"length": "short", "line": "off"}}}
# Planned kind per delivery, in bowling order: in, full, short, off (wide of the zone's off edge), leg (down leg),
# edge (on the length band's edge: too close to call), toss (a full toss: no pitching point).
KINDS = {"good-length": ["in", "short", "in", "in", "full", "in", "off", "in", "short", "leg", "in", "edge", "full",
                         "in", "in", "short", "off", "in", "toss", "in", "leg", "full", "edge", "in"],
         "yorkers": ["in", "short", "short", "in", "edge", "short", "in", "off", "short", "in", "toss", "short",
                     "in", "leg", "short", "in"],
         "short": ["in", "in", "full", "in", "off", "in", "short", "in", "full", "in"]}
CORNER_CLICK_SD_PX = 1.0  # MOCK
MOCK_MARKS = ("mark_4m_left", "mark_4m_right", "mark_8m_left", "mark_8m_right")
GAP_S = 25.0
FLIGHT_S = 0.62  # MOCK: release to pitch
RADAR_SHARE = 0.85  # MOCK: radar readings given for about this share of deliveries
KNEE_PLANT_DEG = 9.0  # MOCK: in-zone good-length balls had a front knee this much straighter
BODY = {"front_knee_deg": (162.0, 4.0), "release_height_m": (2.12, 0.03), "trunk_tilt_deg": (32.0, 4.0),
        "run_up_mps": (5.4, 0.25), "peak_arm_dps": (1900.0, 120.0)}  # MOCK mean and SD
PACE_KPH = (118.0, 2.5)  # MOCK


@dataclass
class Session:
    meta: dict[str, Any]
    camera: cm.Camera
    pitch_points: dict[str, list[float] | None]
    deliveries: list[dict[str, Any]]  # the label records
    truth: list[dict[str, Any]]
    measures: dict[str, dict[str, float]]
    session_yaml: dict[str, Any]


def _true_point(kind: str, t: Any, rng: np.random.Generator) -> tuple[float, float] | None:
    """(off_m, length_m) for a planned kind, against the block's zone t."""
    if kind == "toss":
        return None
    lf, lt, nf, nt = t.length_from_m, t.length_to_m, t.line_from_m, t.line_to_m
    ln, wd = lt - lf, nt - nf
    y = float(rng.uniform(lf + 0.3 * ln, lt - 0.3 * ln))
    off = float(rng.uniform(nf + 0.35 * wd, nt - 0.35 * wd))
    if kind == "full":
        y = lf - float(rng.uniform(0.7, 1.5))
    elif kind == "short":
        y = lt + float(rng.uniform(0.7, 1.6))
    elif kind == "off":
        off = nt + float(rng.uniform(0.15, 0.35))
    elif kind == "leg":
        off = -pt.WICKET_HALF_M - float(rng.uniform(0.1, 0.3))
    elif kind == "edge":
        y = lt - 0.02
    return off, y


def make(seed: int = 3) -> Session:
    """The whole MOCK session in memory."""
    rng = np.random.default_rng(seed)
    cam = cm.mock_camera()
    plan = make_plan({"bowling": BOWLING})
    fps = cm.MOCK_FPS
    names = [n for n in pt.POINT_ORDER if not n.startswith("mark_")] + list(MOCK_MARKS)
    pts: dict[str, list[float] | None] = {}
    for n in names:
        x, y = pt.POINTS[n]
        uv = cam.project(np.array([[x, y, 0.0]]))[0]
        ok = np.isfinite(uv).all() and 0 <= uv[0] < cam.width and 0 <= uv[1] < cam.height
        pts[n] = (uv + rng.normal(0, CORNER_CLICK_SD_PX, 2)).round(2).tolist() if ok else None
    release = np.array(pt.release_xy(plan.bowler_arm, plan.bowling_side))
    deliveries, truth, measures = [], [], {}
    i, t_s = 0, 6.0
    for block, kinds in KINDS.items():
        tg = plan.targets[block]
        for kind in kinds:
            i += 1
            did = f"d{i:03d}"
            t_s += GAP_S + float(rng.uniform(-3, 3))
            p = _true_point(kind, tg, rng)
            pace = float(rng.normal(*PACE_KPH))
            typed = round(pace, 0) if rng.uniform() < RADAR_SHARE else None
            rec: dict[str, Any] = {"kind": "delivery", "id": did, "block": block, "pace_kph": typed, "note": "MOCK"}
            frame = int(round((t_s + FLIGHT_S) * fps))
            if p is None:
                rec.update(result="full_toss", pitch=None)
                xy = None
            else:
                xy = np.array([float(pt.x_from_off(p[0], tg.batter)), p[1]])
                path = (xy - release) / np.linalg.norm(xy - release)
                v = pace / 3.6 * PITCH_SPEED_SHARE
                seen = xy + path * float(rng.uniform(-0.5, 0.5)) * v / fps  # on the ground, within half a frame
                uv = cam.project(np.array([[seen[0], seen[1], 0.0]]))[0] + rng.normal(0, PITCH_CLICK_SD_PX, 2)
                rec.update(result="pitched", pitch={"frame": frame, "xy": uv.round(2).tolist()})
            deliveries.append(rec)
            truth.append({"delivery_id": did, "block": block, "kind": kind, "t_release_s": round(t_s, 3),
                          "pitch_frame": frame, "pitch_xy_m": None if xy is None else xy.round(4).tolist(),
                          "pace_kph": round(pace, 2)})
            body = {k: float(rng.normal(*v)) for k, v in BODY.items()}
            if block == "good-length" and kind == "in":
                body["front_knee_deg"] += KNEE_PLANT_DEG
            measures[did] = {k: round(v, 4) for k, v in body.items()}
    n_frames = int(np.ceil((t_s + 10.0) * fps))
    meta = {"clip": CLIP, "fps": fps, "size": [cam.width, cam.height], "n_frames": n_frames, "session": NAME,
            "blocks": list(KINDS), "label": "MOCK"}
    sy = {"session": NAME, "mock": True, "note": "MOCK: made up by bowltarget/mock.py", "bowling": BOWLING}
    return Session(meta, cam, pts, deliveries, truth, measures, sy)


def log_records(s: Session) -> list[dict[str, Any]]:
    """The session as the label page would have logged it."""
    recs: list[dict[str, Any]] = [dict(s.meta, kind="meta")]
    recs += [{"kind": "pitch", "name": k, "xy": v, "frame": 0} for k, v in s.pitch_points.items()]
    return recs + s.deliveries


def write(folder: Path, seed: int = 3) -> dict[str, Path]:
    """Write the session's files into a NEW folder (refused if it exists): raw/<name>/session.yaml, the click log
    labels/<name>.jsonl, measures.json and truth.json."""
    import yaml

    folder = io.check_out(folder)
    if folder.exists():
        raise FileExistsError(str(folder))
    s = make(seed)
    raw = folder / "raw" / NAME
    paths = {"session": raw, "labels": folder / "labels" / f"{NAME}.jsonl", "measures": folder / "measures.json",
             "truth": folder / "truth.json"}
    io.write_text(raw / "session.yaml", "# MOCK session: every number is made up (bowltarget/mock.py)\n"
                  + yaml.safe_dump(s.session_yaml, sort_keys=False))
    io.write_text(paths["labels"], "".join(json.dumps(io.plain(r)) + "\n" for r in log_records(s)))
    io.write_json(paths["measures"], io.stamp({"kind": "bowl_measures", "source": "MOCK", "deliveries": s.measures},
                                              "MOCK"))
    io.write_json(paths["truth"], io.stamp({"kind": "bowl_mock_truth", "seed": seed, "deliveries": s.truth}, "MOCK"))
    return paths


class MockFrames:
    """MOCK frames for the label page: the pitch, the stumps and each delivery's ball, drawn on demand."""

    def __init__(self, s: Session, scale: float = 0.5):
        self.s = s
        self.cam = s.camera.scaled(scale)
        self.info = {"fps": s.meta["fps"], "n_frames": s.meta["n_frames"], "size": [self.cam.width, self.cam.height],
                     "clip": CLIP}
        rel = pt.release_xy("right", "over")
        self._release = np.array([rel[0], rel[1], 2.1])

    def _ball(self, t: float) -> np.ndarray | None:
        fps = self.info["fps"]
        for tr in self.s.truth:
            tp = tr["pitch_frame"] / fps
            if not tp - FLIGHT_S <= t <= tp + 0.3:
                continue
            end = np.array([*(tr["pitch_xy_m"] or [0.0, -1.0]), 0.0])
            u = (t - (tp - FLIGHT_S)) / FLIGHT_S
            if u <= 1.0:
                p = self._release + u * (end - self._release)
            else:
                d = end - self._release
                p = end + (u - 1.0) * d * 0.8
                p[2] = (u - 1.0) * 2.5
            p[2] = max(p[2], 0.0) + pt.BALL_RADIUS_M
            return p
        return None

    def frame(self, i: int) -> np.ndarray:
        import cv2

        w, h = self.cam.width, self.cam.height
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = (70, 110, 62)
        for x0, y0, x1, y1 in pt.LINES:
            n = 60
            seg = np.column_stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n), np.zeros(n)])
            uv = self.cam.project(seg)
            ok = np.isfinite(uv).all(axis=1)
            if ok.sum() >= 2:
                cv2.polylines(img, [uv[ok].round().astype(np.int32)], False, (235, 235, 235), 1)
        for sx in (-pt.STUMP_X_M, 0.0, pt.STUMP_X_M):
            seg = self.cam.project(np.array([[sx, 0.0, 0.0], [sx, 0.0, 0.711]]))
            if np.isfinite(seg).all():
                cv2.line(img, tuple(seg[0].round().astype(int)), tuple(seg[1].round().astype(int)), (200, 230, 240), 1)
        p = self._ball(i / self.info["fps"])
        if p is not None:
            uv = self.cam.project(p[None, :])[0]
            if np.isfinite(uv).all():
                cv2.circle(img, (int(round(uv[0])), int(round(uv[1]))), 2, (60, 60, 230), -1)
        cv2.putText(img, f"MOCK frame {i}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return img

    def close(self) -> None:
        pass


__all__ = ["KINDS", "MockFrames", "NAME", "Session", "log_records", "make", "write"]
