"""MOCK sessions with a known truth: outcomes, noise, body measures with a planted link, a test clip. Owner: aryan.

Everything here is MOCK (made up). The generative story, per shot (all settings are module constants, chosen
before the first validation run and never tuned to make a check pass):

- True outcome: front-wall height ~ N(1.85, 0.45) m, distance from the forehand side wall |N(0.80, 0.35)| m,
  bounce from the side wall |N(0.55, 0.35)| m and from the front wall N(6.4, 0.9) m (kept inside 1.5 to 9.6).
- Measured outcome: truth plus a session-wide wall-map error (sd WALL_MAP_UNC_M / 2 per axis, shared by every
  shot) plus per-shot noise at sd = stated uncertainty / 2 (wall) and / 2.5 (bounce, bounce's own convention),
  all times noise_scale. Stated wall_unc_m ~ U(0.015, 0.05) m, bounce unc_x ~ U(0.03, 0.10), unc_y ~ U(0.05, 0.25),
  all times unc_scale (which so scales the noise too; 1 unless a check says otherwise).
  The bounce is found for BOUNCE_FOUND of the shots.
- Body measures (MEASURE_SPECS): mean + sd * (noise + a block offset of sd BLOCK_SD). A planted link of size d
  shifts one measure by d within-group sds in the truly good shots (true label: the rule with no uncertainty).
  BODY_MISSING of the values are missing at random.
- Confounded variant (no direct link): the ball warms through the session (bounce length + WARM_M_PER_MIN per
  minute since warm-up) and every body measure drifts by FATIGUE_SD sds over the session.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from shotq.rule import WALL_MAP_UNC_M, Outcome, Target, true_label, true_score

TARGET = {"from_forehand_wall_m": 0.80, "height_m": 1.78}
MEASURE_SPECS = {"elbow_deg": (120.0, 12.0), "shoulder_turn_deg": (35.0, 10.0), "stance_deg": (30.0, 12.0),
                 "contact_height_m": (0.60, 0.08), "hand_vs_front_foot_m": (0.15, 0.12),
                 "peak_rot_dps": (900.0, 150.0), "forearm_roll_deg": (10.0, 8.0)}
BLOCK_SD = 0.3
BODY_MISSING = 0.05
BOUNCE_FOUND = 0.8
WARM_M_PER_MIN = 0.015
FATIGUE_SD = -0.6
SESSION = "mock-shotq"


def session_yaml(n_blocks: int, clip: str = "MOCK") -> dict[str, Any]:
    return {"session": SESSION, "mock": True, "player": "player1", "hand": "right", "temperature_c": 12.0,
            "feed": "tap", "phone": {"spot": "A", "from_front_wall_m": 9.0, "from_forehand_wall_m": 3.0,
                                     "height_m": 1.3},
            "target": dict(TARGET), "blocks": {f"{clip}-{k + 1}": f"B{k + 1:02d}" for k in range(n_blocks)}}


def make(seed: int, n: int = 150, n_blocks: int = 5, plant: str | None = None, d: float = 1.0,
         confound: bool = False, noise_scale: float = 1.0, t0: float = 2.0, spacing: float = 4.0,
         clip: str = "MOCK.mp4", noise_seed: int = 0, unc_scale: float = 1.0) -> dict[str, Any]:
    """A MOCK session: hit rows, bounces.json, session.yaml and the truth per shot. The truth and the body come
    from seed; the measurement noise from (seed, noise_seed), so one truth can be measured twice."""
    rng = np.random.default_rng(seed)
    nrng = np.random.default_rng([seed, noise_seed, 7])
    target = Target(TARGET["from_forehand_wall_m"], TARGET["height_m"], "MOCK")
    per = int(math.ceil(n / n_blocks))
    block = [f"B{i // per + 1:02d}" for i in range(n)]
    minutes = 2.0 + 0.3 * np.arange(n)
    wy = 1.85 + 0.45 * rng.standard_normal(n)
    wx = np.abs(0.80 + 0.35 * rng.standard_normal(n))
    bx = np.maximum(np.abs(0.55 + 0.35 * rng.standard_normal(n)), 0.02)
    by = 6.4 + 0.9 * rng.standard_normal(n)
    if confound:
        by = by + WARM_M_PER_MIN * (minutes - minutes.mean())
    by = np.clip(by, 1.5, 9.6)
    w_unc = rng.uniform(0.015, 0.05, n) * unc_scale
    ux, uy = rng.uniform(0.03, 0.10, n) * unc_scale, rng.uniform(0.05, 0.25, n) * unc_scale
    found = rng.random(n) < BOUNCE_FOUND
    map_err = nrng.normal(0.0, WALL_MAP_UNC_M / 2.0, 2) * noise_scale
    mwx = wx + map_err[0] + nrng.normal(0.0, 1.0, n) * w_unc / 2.0 * noise_scale
    mwy = wy + map_err[1] + nrng.normal(0.0, 1.0, n) * w_unc / 2.0 * noise_scale
    mbx = bx + nrng.normal(0.0, 1.0, n) * ux / 2.5 * noise_scale
    mby = by + nrng.normal(0.0, 1.0, n) * uy / 2.5 * noise_scale
    truth = []
    for i in range(n):
        o = Outcome(f"{SESSION}-{i + 1:03d}", wx[i], wy[i], 0.0, "MOCK", "", bx[i], by[i], 1e-9, 1e-9, "MOCK")
        truth.append({"hit_id": o.hit_id, "true_label": true_label(o, target, "full"),
                      "true_score": true_score(o, target, "full"),
                      "true_label_wall": true_label(o, target, "wall"),
                      "true_score_wall": true_score(o, target, "wall"),
                      "bounce_found": bool(found[i])})
    good = np.array([t["true_label"] == "good" for t in truth])
    blocks_u = sorted(set(block))
    body: dict[str, np.ndarray] = {}
    for m, (mu, sd) in MEASURE_SPECS.items():
        off = {b: rng.normal(0.0, BLOCK_SD) for b in blocks_u}
        z = rng.standard_normal(n) + np.array([off[b] for b in block])
        if plant == m:
            z = z + d * math.sqrt(1.0 + BLOCK_SD ** 2) * good
        if confound:
            z = z + FATIGUE_SD * (minutes - minutes.min()) / (minutes.max() - minutes.min())
        v = mu + sd * z
        v[rng.random(n) < BODY_MISSING] = np.nan
        body[m] = v
    rows, bounces = [], []
    for i in range(n):
        hid = truth[i]["hit_id"]
        tc = t0 + spacing * i
        row = {"hit_id": hid, "session": SESSION, "player_id": "player1", "block": block[i], "hit_no": i + 1,
               "event": "drive", "clip": clip, "cam_spot": "A", "minutes_since_warmup": float(minutes[i]),
               "t_contact_s": tc, "t_wall_s": tc + 0.1, "flight_time_s": 0.1,
               "speed_launch_mps": float(30.0 + 3.0 * rng.standard_normal()),
               "wall_x_m": float(mwx[i]), "wall_y_m": float(mwy[i]), "wall_unc_m": float(w_unc[i]),
               "src_wall_point": "auto", "src_contact": "auto", "src_wall_time": "auto", "flags": "MOCK"}
        for m in MEASURE_SPECS:
            row[m] = None if not np.isfinite(body[m][i]) else float(body[m][i])
        rows.append(row)
        bounces.append({"hit_id": hid, "found": bool(found[i]), "why": "" if found[i] else "MOCK: ball hidden",
                        "t_bounce_s": tc + 0.45 if found[i] else None,
                        "bounce_x_m": float(mbx[i]) if found[i] else None,
                        "bounce_y_m": float(mby[i]) if found[i] else None,
                        "unc_x_m": float(ux[i]) if found[i] else None, "unc_y_m": float(uy[i]) if found[i] else None,
                        "px": None, "label": "MOCK"})
    floor_map = {"source": "clicks", "label": "clicked floor map", "basis": "MOCK clicks", "n_floor_points": 6,
                 "why_label": "MOCK", "provenance": {"source": "MOCK session", "clicked_by": "MOCK"}}
    return {"rows": rows, "bounces": {"report_only": True, "label": "MOCK", "session": SESSION,
                                      "what": "MOCK bounces, unc = 2.5 sd per axis", "floor_map": floor_map,
                                      "bounces": bounces},
            "session": session_yaml(n_blocks), "truth": truth, "target": target}


# ---- a MOCK clip whose frames say their own number ------------------------------------------------------------

BITS = 12
CELL = 12  # pixels per bit cell (large, so mp4v's compression cannot flip a bit)


def frame_with_number(i: int, w: int, h: int) -> np.ndarray:
    """A grey frame with frame number i written as BITS black or white cells along the middle row."""
    img = np.full((h, w, 3), 128, np.uint8)
    y0 = h // 2 - CELL // 2
    for b in range(BITS):
        x0 = 8 + b * (CELL + 4)
        img[y0:y0 + CELL, x0:x0 + CELL] = 255 if (i >> b) & 1 else 0
    return img


def number_at(img: np.ndarray, frame_h: int, scale: float) -> int:
    """frame_with_number's number from an output frame whose video part is frame_h * scale high (panel below)."""
    yc = int(round((frame_h // 2) * scale))
    v = 0
    for b in range(BITS):
        x = int(round((8 + b * (CELL + 4) + CELL / 2) * scale))
        v |= (1 << b) if img[yc, x].mean() > 128 else 0
    return v


def write_clip(path: Path, n_frames: int, fps: float, size: tuple[int, int] = (320, 180)) -> Path:
    """A MOCK mp4 whose every frame carries its number (tests only write it under pytest's tmp_path)."""
    import cv2

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not w.isOpened():
        raise OSError(f"opencv can't write {path}")
    try:
        for i in range(n_frames):
            w.write(frame_with_number(i, *size))
    finally:
        w.release()
    return path
