"""MOCK sessions with a known truth: outcomes, noise, body measures with a planted link, a test clip. Owner: aryan.

Everything here is MOCK (made up). The generative story, per shot (all settings are module constants, chosen
before the first validation run and never tuned to make a check pass):

- True outcome: front-wall height ~ N(1.85, 0.45) m, distance from the forehand side wall |N(0.80, 0.35)| m,
  bounce from the side wall |N(0.55, 0.35)| m and from the front wall N(6.4, 0.9) m (kept inside 1.5 to 9.6).
- Measured outcome: truth plus a session-wide wall-map error (sd WALL_MAP_UNC_M / 2 per axis, shared by every
  shot) plus per-shot noise at sd = stated uncertainty / 2 (wall) and / 2.5 (bounce, bounce's own convention),
  all times noise_scale. Stated wall_unc_m ~ U(0.015, 0.05) m, bounce unc_x ~ U(0.03, 0.10), unc_y ~ U(0.05, 0.25),
  all times unc_scale (which so scales the noise too; 1 unless a check says otherwise). bounce_noise_scale (added
  14 Dec for L6) multiplies the bounce noise alone, so the real bounce noise can be larger than the stated.
  The bounce is found for BOUNCE_FOUND of the shots. Each found bounce carries parts_cm in bounce's shape: the stated
  sd split into fit, time, registration and map by the variance shares PART_SHARES (MOCK, no random draw).
- A court test (courttest, added 14 Dec for L6): the scales bounce.courttest would write by its contract, from
  hand-marked bounces (Metric A, image parts) and held-out floor points (Metric B, map part), each mark or click off
  by MARK_SD_M per axis.
- A wall court test (wall_courttest, added 15 Dec for L7): the scales mapclick.walltest would write by its contract
  (wall-calibration-v1: wall_unc_m read as 2.5 sd per axis) from hand-clicked wall impacts, each click off by
  WALL_MARK_SD_M per axis. wall_noise_scale (added with it) multiplies the per-shot wall noise alone (not the
  session-wide map error, which a wall court test cannot see: the found point and the click share the map). Note:
  make's wall noise is stated unc / 2, so under the contract's k = 2.5 a court test of make's own sessions reads a
  scale of about 1.25 at wall_noise_scale 1 (the MOCK wall_unc_m is a 2 sd half-width, not 2.5 sd).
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

# 14 Dec (L6): MOCK constants for the parts of a bounce's stated sd and for the simulated court test, set before L6's
# first run and not tuned to it.
PART_SHARES = {"fit": 0.5, "time": 0.2, "registration": 0.1, "map": 0.2}  # shares of the stated variance, per axis
MARK_SD_M = 0.01  # ASSUMED: a person's mark of the ball's floor point (or a floor point's click) is off by this sd
MAD_TO_SD = 0.6745  # median(abs(z)) of a standard normal: the contract's median(abs(err) / sd) / 0.6745
# 15 Dec (L7): set before L7's first run and not tuned to it.
WALL_MARK_SD_M = 0.01  # ASSUMED: a person's click of the ball's centre at the front-wall impact is off by this sd
WALL_COVER_K = 2.5  # wall-calibration-v1's reading of wall_unc_m (2.5 sd per axis)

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
         clip: str = "MOCK.mp4", noise_seed: int = 0, unc_scale: float = 1.0,
         bounce_noise_scale: float = 1.0, wall_noise_scale: float = 1.0) -> dict[str, Any]:
    """A MOCK session: hit rows, bounces.json, session.yaml and the truth per shot. The truth and the body come
    from seed; the measurement noise from (seed, noise_seed), so one truth can be measured twice.
    bounce_noise_scale multiplies the bounce noise only (the same draws, so the stated unc stays as it was);
    wall_noise_scale the per-shot wall noise only (the same draws; the shared map error is left as it is)."""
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
    mwx = wx + map_err[0] + nrng.normal(0.0, 1.0, n) * w_unc / 2.0 * noise_scale * wall_noise_scale
    mwy = wy + map_err[1] + nrng.normal(0.0, 1.0, n) * w_unc / 2.0 * noise_scale * wall_noise_scale
    mbx = bx + nrng.normal(0.0, 1.0, n) * ux / 2.5 * noise_scale * bounce_noise_scale
    mby = by + nrng.normal(0.0, 1.0, n) * uy / 2.5 * noise_scale * bounce_noise_scale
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
                        "parts_cm": parts_cm(float(ux[i]), float(uy[i])) if found[i] else {},
                        "px": None, "label": "MOCK"})
    floor_map = {"source": "clicks", "label": "clicked floor map", "basis": "MOCK clicks", "n_floor_points": 6,
                 "why_label": "MOCK", "provenance": {"source": "MOCK session", "clicked_by": "MOCK"}}
    return {"rows": rows, "bounces": {"report_only": True, "label": "MOCK", "session": SESSION,
                                      "what": "MOCK bounces, unc = 2.5 sd per axis", "floor_map": floor_map,
                                      "bounces": bounces},
            "session": session_yaml(n_blocks), "truth": truth, "target": target}


def parts_cm(unc_x_m: float, unc_y_m: float) -> dict[str, list[float]]:
    """bounce's parts_cm for a stated unc (2.5 sd per axis), split by PART_SHARES: sd parts in cm, [across, along],
    rounded to 0.01 cm as bounce rounds them."""
    return {k: [round(100.0 * math.sqrt(f) * unc_x_m / 2.5, 2), round(100.0 * math.sqrt(f) * unc_y_m / 2.5, 2)]
            for k, f in PART_SHARES.items()}


def _scale(err: np.ndarray, sd: np.ndarray) -> list[float]:
    """The contract's rule per axis: max(1.0, median(abs(err) / sd) / 0.6745)."""
    return [max(1.0, float(np.median(np.abs(err[:, a]) / sd[:, a])) / MAD_TO_SD) for a in (0, 1)]


def courttest(seed: int, noise_scale: float, n_marks: int = 20, n_floor: int = 4) -> dict[str, Any]:
    """MOCK: the scales bounce.courttest would write for a session whose real bounce noise is noise_scale times the
    stated, held out from the session it calibrates (its own seed). Metric A: n_marks bounces a person marks; the found
    point and the mark go through the same floor map, so the map's error cancels and err = the image parts' noise
    minus the mark's own error, scored against sqrt(fit^2 + time^2 + registration^2). Metric B: n_floor held-out floor
    points, err = the map's noise minus the click's error, scored against the map part. Stated uncs are drawn as
    make draws them. map_scale is None when n_floor is 0."""
    rng = np.random.default_rng([seed, 11])
    img_f = math.sqrt(1.0 - PART_SHARES["map"])
    map_f = math.sqrt(PART_SHARES["map"])

    def sds(k: int) -> np.ndarray:  # total stated sd per axis (across, along), as make draws the uncs
        return np.stack([rng.uniform(0.03, 0.10, k), rng.uniform(0.05, 0.25, k)], 1) / 2.5

    sd_img = sds(n_marks) * img_f
    err = rng.standard_normal((n_marks, 2)) * sd_img * noise_scale - rng.standard_normal((n_marks, 2)) * MARK_SD_M
    image = _scale(err, sd_img)
    mp = None
    if n_floor > 0:
        sd_map = sds(n_floor) * map_f
        ferr = rng.standard_normal((n_floor, 2)) * sd_map * noise_scale - rng.standard_normal((n_floor, 2)) * MARK_SD_M
        mp = _scale(ferr, sd_map)
    return {"image_scale": (image[0], image[1]), "map_scale": None if mp is None else (mp[0], mp[1]),
            "n_scored": n_marks, "n_floor_points": n_floor, "label": "MOCK"}


def wall_courttest(seed: int, noise_scale: float, n_marks: int = 20) -> dict[str, Any]:
    """MOCK: the scales mapclick.walltest would write for a session whose real per-shot wall noise is noise_scale
    times make's (sd = wall_unc_m / 2), held out from the session it calibrates (its own seed). The found point and
    the click go through the same wall map, so the map's error cancels: err = the per-shot noise minus the click's
    own error (WALL_MARK_SD_M), scored against sd = wall_unc_m / 2.5 (the contract's k). Stated wall_unc_m drawn as
    make draws it. Axes (across, up)."""
    rng = np.random.default_rng([seed, 13])
    unc = rng.uniform(0.015, 0.05, n_marks)
    noise = rng.standard_normal((n_marks, 2)) * (unc / 2.0 * noise_scale)[:, None]
    err = noise - rng.standard_normal((n_marks, 2)) * WALL_MARK_SD_M
    sd = np.stack([unc, unc], 1) / WALL_COVER_K
    image = _scale(err, sd)
    return {"image_scale": (image[0], image[1]), "n_scored": n_marks, "label": "MOCK", "spot": "A"}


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
