"""No knocks to match? Line up the watch's turning speed with the forearm's, as the camera saw it.

This is the fallback for shadow swings or a session where the knocks were missed. It is
coarser than matching knocks, and every output says so.

- Video side: the elbow-to-wrist direction from the pose world landmarks (MediaPipe 14 to
  16 for a right-hander, 13 to 15 for a left-hander), smoothed over about 20 ms, and how
  fast that direction turns, in deg/s.
- Watch side: how fast the watch turns, |gyro| in deg/s.

The camera cannot see the forearm rolling about its own length, and the watch can, so the
two speeds differ in size but rise and fall together in a swing. Both go onto a 200 Hz
grid in phone time and are correlated (Pearson) at every lag within guess +- window.
The best lag is refined with a parabola through the peak.

The uncertainty comes from agreement: the recording is cut into up to six parts with
motion in them, the lag is found again in each, and their spread over sqrt(parts) is the
uncertainty (never below half a video frame). With fewer than three parts it is half the
width of the correlation peak at 90% of its height, which is much more cautious.
The drift is not fitted here; it is held at the given value.
"""

from __future__ import annotations

from typing import Any

import numpy as np

ELBOW = {"right": 14, "left": 13}
WRIST = {"right": 16, "left": 15}
GRID_HZ = 200.0
SMOOTH_S = 0.02
MAX_GAP_S = 0.1  # pose gaps longer than this stay gaps
MIN_OVERLAP = 0.5  # a lag needs this share of the video's motion inside the watch recording
PARTS = 6
PART_SEARCH_S = 0.2


class FallbackError(ValueError):
    """The motion did not line up well enough to give an offset."""


def _fill_short_gaps(t: np.ndarray, x: np.ndarray, max_gap_s: float = MAX_GAP_S) -> np.ndarray:
    x = x.copy()
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return x
    filled = np.interp(t, t[ok], x[ok])
    # Only fill gaps shorter than max_gap_s.
    idx = np.flatnonzero(ok)
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > 1 and t[b] - t[a] <= max_gap_s:
            x[a + 1:b] = filled[a + 1:b]
    return x


def _smooth(t: np.ndarray, x: np.ndarray, window_s: float) -> np.ndarray:
    dt = float(np.median(np.diff(t)))
    w = max(1, int(round(window_s / dt)))
    if w <= 1:
        return x
    k = np.ones(w) / w
    ok = np.isfinite(x)
    num = np.convolve(np.where(ok, x, 0.0), k, mode="same")
    den = np.convolve(ok.astype(float), k, mode="same")
    out = num / np.where(den > 0, den, np.nan)
    out[den < 0.6] = np.nan
    return out


def forearm_speed_dps(t: np.ndarray, world: np.ndarray, hand: str = "right") -> np.ndarray:
    """How fast the elbow-to-wrist direction turns, deg/s, at each pose frame (NaN where unseen)."""
    u = world[:, WRIST[hand]] - world[:, ELBOW[hand]]
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    u = np.column_stack([_smooth(t, _fill_short_gaps(t, u[:, k]), SMOOTH_S) for k in range(3)])
    du = np.gradient(u, t, axis=0)
    return np.degrees(np.linalg.norm(du, axis=1))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def _scan(tg: np.ndarray, v: np.ndarray, watch_t: np.ndarray, watch_speed: np.ndarray,
          lags: np.ndarray) -> np.ndarray:
    need = MIN_OVERLAP * np.isfinite(v).sum()
    out = np.full(lags.size, np.nan)
    for i, lag in enumerate(lags):
        w = np.interp(tg + lag, watch_t, watch_speed, left=np.nan, right=np.nan)
        if (np.isfinite(w) & np.isfinite(v)).sum() >= need:
            out[i] = _pearson(v, w)
    return out


def _refine(lags: np.ndarray, r: np.ndarray, i: int) -> float:
    if 0 < i < lags.size - 1 and np.isfinite(r[i - 1:i + 2]).all():
        y0, y1, y2 = r[i - 1], r[i], r[i + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            return float(lags[i] + 0.5 * (y0 - y2) / den * (lags[1] - lags[0]))
    return float(lags[i])


def motion_offset(phone_t: np.ndarray, phone_speed_dps: np.ndarray, watch_t: np.ndarray,
                  watch_speed_dps: np.ndarray, guess: float = 0.0, window: float = 3.0,
                  frame_s: float = 1 / 240, grid_hz: float = GRID_HZ) -> dict[str, Any]:
    """Offset (watch - phone, s) where the two turning speeds line up best, searched on a grid_hz grid."""
    ok = np.isfinite(phone_speed_dps)
    if ok.sum() < 20:
        raise FallbackError("the camera saw too little of the forearm to compare its motion")
    tg = np.arange(phone_t[ok].min(), phone_t[ok].max(), 1.0 / grid_hz)
    v = np.interp(tg, phone_t[ok], phone_speed_dps[ok])
    # Keep grid points that sit inside a real stretch of pose frames.
    near = np.searchsorted(phone_t[ok], tg)
    gap = np.minimum(np.abs(tg - phone_t[ok][np.clip(near - 1, 0, ok.sum() - 1)]),
                     np.abs(phone_t[ok][np.clip(near, 0, ok.sum() - 1)] - tg))
    v[gap > MAX_GAP_S / 2] = np.nan
    lags = np.arange(guess - window, guess + window + 0.5 / grid_hz, 1.0 / grid_hz)
    r = _scan(tg, v, watch_t, watch_speed_dps, lags)
    if not np.isfinite(r).any():
        raise FallbackError("the watch recording does not overlap the video at any lag in the search")
    i = int(np.nanargmax(r))
    best = _refine(lags, r, i)
    peak = float(r[i])
    # Agreement between parts of the recording.
    active = np.isfinite(v) & (v > np.nanpercentile(v, 75))
    edges = np.linspace(tg[0], tg[-1], PARTS + 1)
    part_lags = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (tg >= a) & (tg < b)
        if (m & active).sum() < 0.1 * grid_hz:  # under 0.1 s of motion: nothing to line up
            continue
        sub_lags = np.arange(best - PART_SEARCH_S, best + PART_SEARCH_S, 1.0 / grid_hz)
        rr = _scan(tg[m], v[m], watch_t, watch_speed_dps, sub_lags)
        if np.isfinite(rr).any():
            j = int(np.nanargmax(rr))
            part_lags.append(_refine(sub_lags, rr, j))
    if len(part_lags) >= 3:
        unc = max(float(np.std(part_lags, ddof=1) / np.sqrt(len(part_lags))), frame_s / 2)
        basis = f"spread of the lag over {len(part_lags)} parts of the recording"
    else:
        above = np.flatnonzero(np.nan_to_num(r, nan=-1) >= peak - 0.1 * abs(peak))
        unc = max(0.5 * float(lags[above[-1]] - lags[above[0]]), frame_s / 2)
        basis = "half the width of the correlation peak (fewer than 3 parts had motion)"
    if peak < 0.3:
        raise FallbackError(f"the motion barely lines up (best correlation {peak:.2f})")
    return {"offset_s": best, "unc_s": unc, "unc_basis": basis, "peak_r": peak, "parts": len(part_lags),
            "part_lags_s": [round(x, 4) for x in part_lags], "guess_s": guess, "window_s": window}
