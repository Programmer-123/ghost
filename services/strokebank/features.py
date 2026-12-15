"""Sport-neutral stroke features from MediaPipe world landmarks.

Input: world (T, 33, 3) metres, hip-centred (MediaPipe world landmarks), vis (T, 33),
and the frame rate. Every length is divided by the person's own size (nose to mid-ankle,
median over the clip) so a tall and a short player compare. Every angle is in degrees.

The stroke's key frame is the hitting wrist's peak speed ("peak frame"). With no ball
this is a proxy for contact, never a measured contact. At 17-18 fps one frame is about
57 ms, so timing features are coarse and flagged in `quality`.

Rotation angles use the horizontal plane (x, z). MediaPipe's depth (z) from one camera is
its weakest axis, so turn and separation numbers are the least trustworthy here.
"""

from __future__ import annotations

import numpy as np

NOSE = 0
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28
KEY = (L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN)
WINDOW_S = 1.0          # features use frames within this of the peak frame
MIN_POSED_SHARE = 0.6   # fewer posed frames than this: features are not computed
COARSE_FPS = 30.0
RULER = "Ghost MediaPipe pose (pipeline.pose)"       # below this, timing features are flagged coarse

FEATURES = (
    "wrist_speed_peak", "elbow_angle_at_peak", "arm_reach_at_peak", "wrist_height_at_peak",
    "knee_flex_at_peak", "knee_flex_range", "stance_width_at_peak", "trunk_lean_at_peak",
    "shoulder_turn_range", "hip_turn_range", "separation_max", "hip_to_wrist_lag",
    "sequence_in_order", "swing_duration",
)


def _fill(x: np.ndarray) -> np.ndarray:
    """Linear fill of NaN gaps along time, per column; ends held."""
    x = x.copy()
    t = np.arange(len(x))
    flat = x.reshape(len(x), -1)
    for j in range(flat.shape[1]):
        col = flat[:, j]
        ok = np.isfinite(col)
        if ok.sum() >= 2:
            col[~ok] = np.interp(t[~ok], t[ok], col[ok])
    return flat.reshape(x.shape)


def _smooth(x: np.ndarray, win: int = 3) -> np.ndarray:
    if win <= 1 or len(x) < win:
        return x
    k = np.ones(win) / win
    pad = win // 2
    xp = np.concatenate([np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], pad, 0)], 0)
    flat = xp.reshape(len(xp), -1)
    out = np.stack([np.convolve(flat[:, j], k, mode="valid") for j in range(flat.shape[1])], 1)
    return out.reshape(x.shape)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle at b, degrees, for (T, 3) arrays."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _yaw(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Heading of the left-to-right line in the horizontal plane, unwrapped, degrees."""
    d = right - left
    return np.degrees(np.unwrap(np.arctan2(d[:, 2], d[:, 0])))


def stroke_features(world: np.ndarray, vis: np.ndarray, fps: float,
                    family: str = "", side: str | None = None) -> tuple[dict, dict]:
    """Return (features, quality). Features are None when the clip can't support them.

    side: "L" or "R", the hitting hand when known (e.g. from the person's forehands). If not
    given, the wrist that travels further is taken, which can pick the free arm on a
    one-handed backhand.
    """
    if side not in (None, "L", "R"):
        raise ValueError("side must be 'L', 'R' or None")
    world = np.asarray(world, dtype=float)
    vis = np.asarray(vis, dtype=float)
    if world.ndim != 3 or world.shape[1:] != (33, 3) or len(world) != len(vis):
        raise ValueError("world must be (T, 33, 3) with vis (T, 33)")
    n = len(world)
    posed = np.isfinite(world[:, KEY, 0]).all(1)
    quality = {
        "frames": int(n),
        "posed_share": float(posed.mean()) if n else 0.0,
        "key_visibility": float(np.nanmean(np.where(posed[:, None], vis[:, KEY], np.nan)))
        if posed.any() else 0.0,
        "timing": "coarse" if fps < COARSE_FPS else "ok",
        "peak": "hitting wrist peak speed (contact proxy, no ball)",
        "ruler": RULER,
    }
    empty = {k: None for k in FEATURES}
    if n < 8 or quality["posed_share"] < MIN_POSED_SHARE or not np.isfinite(fps) or fps <= 0:
        quality["usable"] = False
        return empty, quality

    p = _smooth(_fill(world))
    mid_ank = (p[:, L_AN] + p[:, R_AN]) / 2
    size = float(np.median(np.linalg.norm(p[:, NOSE] - mid_ank, axis=1)))
    if not np.isfinite(size) or size < 0.5:
        quality["usable"] = False
        return empty, quality

    dt = 1.0 / fps
    speed = {s: np.linalg.norm(np.gradient(p[:, w], dt, axis=0), axis=1) for s, w in (("L", L_WR), ("R", R_WR))}
    path = {s: speed[s].sum() for s in speed}
    side_source = "given" if side else "longer wrist path"
    if side is None:
        side = "R" if path["R"] >= path["L"] else "L"
    sh, el, wr = (R_SH, R_EL, R_WR) if side == "R" else (L_SH, L_EL, L_WR)
    sp = speed[side]
    k = int(np.argmax(sp))
    w = int(round(WINDOW_S * fps))
    a, b = max(0, k - w), min(n, k + w + 1)
    quality.update(hitting_side=side, side_source=side_source, peak_frame=k, size_m=round(size, 3),
                   peak_at_edge=bool(k < 2 or k > n - 3))

    knee = (_angle(p[:, L_HIP], p[:, L_KN], p[:, L_AN]) + _angle(p[:, R_HIP], p[:, R_KN], p[:, R_AN])) / 2
    knee_flex = 180.0 - knee
    mid_hip = (p[:, L_HIP] + p[:, R_HIP]) / 2
    mid_sh = (p[:, L_SH] + p[:, R_SH]) / 2
    trunk = mid_sh - mid_hip
    lean = np.degrees(np.arctan2(np.linalg.norm(trunk[:, [0, 2]], axis=1), -trunk[:, 1]))  # y down
    sh_yaw = _yaw(p[:, L_SH], p[:, R_SH])
    hip_yaw = _yaw(p[:, L_HIP], p[:, R_HIP])
    sep = sh_yaw - hip_yaw
    hip_rate = np.abs(np.gradient(hip_yaw, dt))
    sh_rate = np.abs(np.gradient(sh_yaw, dt))
    hp = a + int(np.argmax(hip_rate[a:b]))
    shp = a + int(np.argmax(sh_rate[a:b]))
    moving = np.where(sp[a:b] > 0.25 * sp[k])[0]

    feats = {
        "wrist_speed_peak": float(sp[k] / size),                       # body sizes per second
        "elbow_angle_at_peak": float(_angle(p[k:k + 1, sh], p[k:k + 1, el], p[k:k + 1, wr])[0]),
        "arm_reach_at_peak": float(np.linalg.norm(p[k, wr] - p[k, sh]) / size),
        "wrist_height_at_peak": float((p[k, sh, 1] - p[k, wr, 1]) / size),  # + = above shoulder
        "knee_flex_at_peak": float(knee_flex[k]),
        "knee_flex_range": float(knee_flex[a:b].max() - knee_flex[a:b].min()),
        "stance_width_at_peak": float(np.linalg.norm((p[k, L_AN] - p[k, R_AN])[[0, 2]]) / size),
        "trunk_lean_at_peak": float(lean[k]),
        "shoulder_turn_range": float(sh_yaw[a:b].max() - sh_yaw[a:b].min()),
        "hip_turn_range": float(hip_yaw[a:b].max() - hip_yaw[a:b].min()),
        "separation_max": float(np.abs(sep[a:b] - np.median(sep)).max()),
        "hip_to_wrist_lag": float((k - hp) * dt),
        "sequence_in_order": float(hp <= shp <= k),
        "swing_duration": float(len(moving) * dt) if len(moving) else None,
    }
    quality["usable"] = True
    return feats, quality
