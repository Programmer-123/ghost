"""A MOCK session folder for the real scorer's own test: a 240 fps clip on disk with MOCK court clicks, MOCK ball
marks and a MOCK SwingVision bounce table. Owner: aryan.

Everything here is MOCK. The ball's path is one planted rally of synth.py's verdict world (its draw rules, on the
tests' seed family), drawn as a plain picture: a blue court with white lines and a yellow ball with a rolling shutter
and a short exposure, with no noise; no players, no net, no sound and no watch. The frame is small (960 x 540
by default, the verdict camera scaled down), and the clip is FFV1 (lossless, every frame a key frame) in a .mov.
The clicks are the scaled camera's exact named points and design line clicks plus click noise. The marks are the
planted ball's exposure-mean centre on every frame within 0.055 s of each first bounce in the clip, plus click
noise, with the planted in or out as mark_call. Every file says MOCK in its source and clicked_by, so validate --real
labels every line MOCK and never reads it as a verdict.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import camera as cm
from . import core
from . import court as ct
from . import events as evm
from . import handfiles as hf
from . import io as rio
from . import realscore as rs
from . import synth as sy

COURT_BGR = (150.0, 110.0, 70.0)  # ball channel (R + G) / 2 - B = -60
LINE_BGR = (235.0, 235.0, 235.0)  # 0: 60 above the court
BALL_BGR = (90.0, 190.0, 185.0)  # 97.5: about 158 above the court
NOISE_SD = 0.0  # grey levels per channel: none, so the lossless clip stays small and only the ball moves
EXPOSURE_S = 0.001
SUBS = 5
NOISE_BANK = 31  # noise pictures, cycled; a prime, so the tracker's every 4th frame meets all of them
MARK_WITHIN_S = 0.055
REC_FPS = 240.0


def scaled_camera(cam: cm.Camera, width: int, height: int) -> cm.Camera:
    s = width / cam.width
    return cm.Camera(cam.R.copy(), cam.C.copy(), cam.f * s, int(width), int(height))


def _base(cam: cm.Camera) -> np.ndarray:
    img = np.empty((cam.height, cam.width, 3), np.float32)
    img[:] = COURT_BGR
    for x0, x1, y0, y1 in ct.PAINT:
        poly = cam.project(np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]]))
        if not np.all(np.isfinite(poly)):
            continue
        m = np.zeros((cam.height * 4, cam.width * 4), np.uint8)
        cv2.fillPoly(m, [np.round(((poly + 0.5) * 4 - 0.5) * 16).astype(np.int32)], 255, shift=4)
        cover = m.reshape(cam.height, 4, cam.width, 4).mean(axis=(1, 3))[..., None] / 255.0
        img = img * (1 - cover) + np.array(LINE_BGR, np.float32) * cover
    return img


def ball_centres(cam: cm.Camera, rally: Any, t0: float, k: int, t_ro: float) -> np.ndarray | None:
    """(SUBS, 2) the ball's sub-exposure pixels on frame k: each at its own row's time (the rolling shutter)."""
    tk = t0 + k / REC_FPS
    t = np.full(SUBS, tk)
    sub = EXPOSURE_S * (np.arange(SUBS) / (SUBS - 1) - 0.5)
    uv = None
    for _ in range(3):
        X = rally.pos(t + sub)
        uv = cam.project(X)
        if not np.all(np.isfinite(uv)):
            return None
        t = tk + t_ro * (uv[:, 1] / cam.height - 0.5)
    return uv


def render_clip(path: Path, cam: cm.Camera, rally: Any, t0: float, n_frames: int, t_ro: float,
                rng: np.random.Generator) -> None:
    base = _base(cam)
    bank = [np.clip(np.rint(base + (rng.normal(0.0, NOISE_SD, base.shape) if NOISE_SD > 0 else 0.0)), 0, 255)
            .astype(np.uint8) for _ in range(NOISE_BANK if NOISE_SD > 0 else 1)]
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), REC_FPS, (cam.width, cam.height))
    if not w.isOpened():
        raise core.RallyError(f"OpenCV cannot write {path.name} (FFV1, lossless, in .mov)")
    ball = np.array(BALL_BGR, np.float32)
    try:
        for k in range(n_frames):
            img = bank[k % len(bank)].copy()
            uv = ball_centres(cam, rally, t0, k, t_ro)
            if uv is not None:
                X = rally.pos(np.array([t0 + k / REC_FPS]))
                rad = float(cam.ball_px(X)[0]) / 2.0
                lo = np.floor(uv.min(0) - rad - 2).astype(int)
                hi = np.ceil(uv.max(0) + rad + 2).astype(int)
                u0, v0 = max(lo[0], 0), max(lo[1], 0)
                u1, v1 = min(hi[0], cam.width - 1), min(hi[1], cam.height - 1)
                if u1 >= u0 and v1 >= v0:
                    yy, xx = np.mgrid[v0:v1 + 1, u0:u1 + 1]
                    cov = np.zeros(xx.shape, np.float32)
                    for c in uv:
                        cov += np.clip(rad - np.hypot(xx - c[0], yy - c[1]) + 0.5, 0.0, 1.0)
                    cov = (cov / len(uv))[..., None]
                    patch = img[v0:v1 + 1, u0:u1 + 1].astype(np.float32)
                    img[v0:v1 + 1, u0:u1 + 1] = np.clip(np.rint(patch * (1 - cov) + ball * cov), 0, 255)
            w.write(img)
    finally:
        w.release()


def make_session(folder: str | Path, seed: int = 0, size: tuple[int, int] = (960, 540), seconds: float = 3.0,
                 click_sd_px: float = 1.0, mark_sd_px: float = 0.4) -> dict[str, Any]:
    """A MOCK session folder (it must not exist yet): clip, court_clicks.yaml, rally_marks.yaml and a MOCK
    sv_bounces.csv. Returns the paths and the planted truth of every marked bounce (MOCK, for the tests)."""
    folder = Path(folder)
    rio.check_write(folder / "x.json")  # never under data/raw, data/processed/trials or docs/showcase
    folder.mkdir(parents=True, exist_ok=False)
    inputs, truth = sy.make_sessions(sy.VERDICT, [core.session_seed(core.TEST_BASE, 7, "verdict", int(seed))],
                                     names=[f"mockclip-{int(seed)}"])[0]
    del inputs  # the clip is drawn from the truth alone; the session's own candidates are not used
    cam = scaled_camera(truth.cam, *size)
    rally = truth.rallies[0]
    shots = sorted(rally.shots, key=lambda s: s["t_hit"])
    t0 = float(shots[0]["t_hit"]) + 0.02
    n_frames = int(round(seconds * REC_FPS))
    t_ro = evm.T_RO_PRIOR / REC_FPS  # what the estimator's clock prior expects (the MOCK has no sound to fit it)
    rng = np.random.default_rng(np.random.SeedSequence([core.TEST_BASE, 77, int(seed)]))
    clip = folder / f"MOCK_{int(seed):04d}.mov"
    render_clip(clip, cam, rally, t0, n_frames, t_ro, rng)
    # MOCK court clicks
    ex = cm.exact_clicks(cam, True, margin_px=2.0)
    pts = {n: q + rng.normal(0, click_sd_px, 2) for n, q in ex.points.items()}
    lines = {n: [q + rng.normal(0, click_sd_px, 2) for q in qs] for n, qs in ex.lines.items()}
    text = hf.clicks_text(clicked_by="MOCK", clip=clip.name, frame=0, size=size, points=pts, lines=lines,
                          net_tape=[], source=f"MOCK: the planted camera's exact clicks plus {click_sd_px} px noise",
                          note="MOCK: made by code, not a person.")
    cpath = hf.target_beside(clip, rio.CLICKS_FILE)
    hf.write_hand_file(cpath, text, replace=False, before=None, verify=rio.read_clicks)
    # MOCK marks: every first bounce of the clip whose frames within MARK_WITHIN_S are all in frame
    planted, bounces = [], []
    t_end = n_frames / REC_FPS
    for s in shots:
        if s.get("B") is None or s.get("tb") is None:
            continue
        B = np.asarray(s["B"], float)
        uvb = cam.project(B[None, :])[0]
        if not np.all(np.isfinite(uvb)):
            continue
        tau_b = float(s["tb"]) - t0 - t_ro * (uvb[1] / cam.height - 0.5)
        if not (MARK_WITHIN_S + 0.01 <= tau_b <= t_end - MARK_WITHIN_S - 0.01):
            continue
        ks = [k for k in range(n_frames) if abs(k / REC_FPS - tau_b) <= MARK_WITHIN_S]
        ball = []
        for k in ks:
            uv = ball_centres(cam, rally, t0, k, t_ro)
            if uv is None:
                break
            c = uv.mean(axis=0) + rng.normal(0, mark_sd_px, 2)
            if not (0 <= c[0] <= cam.width - 1 and 0 <= c[1] <= cam.height - 1):
                break
            ball.append((k, float(c[0]), float(c[1])))
        if len(ball) < len(ks):
            continue
        a = ct.AREAS[s["area"]]
        in_true = bool(ct.is_in(B[None, :2], a)[0])
        bid = f"b{len(bounces) + 1:02d}"
        bounces.append({"id": bid, "seen": True, "frame": int(round(tau_b * REC_FPS)), "ball": ball,
                        "mark_call": "in" if in_true else "out"})
        dist, _ = ct.painted_edge_distance(B[None, :2], a)
        planted.append({"id": bid, "t_video": tau_b, "x": float(B[0]), "y": float(B[1]), "in_true": in_true,
                        "area": s["area"], "edge_dist_m": float(dist[0])})
    text = hf.marks_text(clicked_by="MOCK", clip=clip.name, fps=REC_FPS, spans=[(0.02, t_end - 0.02)],
                         bounces=bounces, source=f"MOCK: the planted ball's centres plus {mark_sd_px} px noise",
                         note="MOCK: made by code from a planted truth, not by a person.")
    mpath = hf.target_beside(clip, rio.MARKS_FILE)
    hf.write_hand_file(mpath, text, replace=False, before=None, verify=rs.read_marks_file)
    # a MOCK SwingVision table: each shot's hit at Video Time = clip time + 12.5 s, calls flipped on every third
    sv = folder / "sv_bounces.csv"
    with open(sv, "x", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["bounce_id", "shot_id", "source", "label", "hitter", "stroke", "t_bounce_s", "t_shot_s",
                     "landing_x_m", "landing_y_m", "court_x_m", "court_y_m", "sv_call", "hit_side", "missing"])
        for k, s in enumerate(shots):
            th = float(s["t_hit"]) - t0
            if s.get("B") is None or not (0.0 <= th <= t_end):
                continue
            B = np.asarray(s["B"], float)
            in_true = bool(ct.is_in(B[None, :2], ct.AREAS[s["area"]])[0])
            call = ("in" if in_true else "out") if k % 3 else ("out" if in_true else "in")
            wr.writerow([k, k, "swingvision", "IMPORTED (MOCK)", "player", "forehand", "", f"{th + 12.5:.3f}",
                         f"{B[0]:.3f}", f"{B[1]:.3f}", f"{B[0]:.3f}", f"{B[1]:.3f}", call, s["end"],
                         "t_bounce_s: MOCK"])
    return {"folder": folder, "clip": clip, "clicks": cpath, "marks": mpath, "sv": sv, "planted": planted,
            "camera": cam, "n_frames": n_frames, "t_ro_s": t_ro, "label": core.MOCK,
            "shots_in_clip": sum(1 for s in shots if 0.0 <= float(s["t_hit"]) - t0 <= t_end),
            "seconds": seconds, "mark_sd_px": mark_sd_px, "click_sd_px": click_sd_px,
            "hit_times": [float(s["t_hit"]) - t0 for s in shots if 0.0 <= float(s["t_hit"]) - t0 <= t_end],
            "sv_offset_s": -12.5, "exposure_s": EXPOSURE_S, "frame_size": size}
