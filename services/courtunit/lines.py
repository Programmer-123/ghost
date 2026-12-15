"""Find the court's painted lines and wall edges in one frame, and judge if the frame can be used. Owner: aryan.

The method is autocal's (services/autocal/lines.py, copied in part, not imported: autocal refuses outside
importers). Painted lines are red on white walls and on a wooden floor, so in a "line grey" image (grey less a share
of the redness) they are thin dark bands. A black-hat filter (a morphological closing less the image) keeps exactly
the dark structures narrower than its window, whatever the background's brightness. Wall and floor edges have no
paint: they are brightness steps, found by Canny. For each of 6 image directions a distance transform says how far
each pixel is from the nearest line (or edge) pixel running that way; the camera fit (fit.py) reads those.
Every threshold here is ASSUMED, set on MOCK frames before the tests were written.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from courtunit.errors import BadFrameError, InputError

RED_SHARE = 0.6  # line grey = grey - RED_SHARE x redness (autocal). ASSUMED
BLACKHAT_PX = 41  # black-hat window at 1920 wide (autocal). ASSUMED
RIDGE_REL, RIDGE_MIN, RIDGE_NOISE_K = 0.25, 6.0, 6.0  # line pixel thresholds (autocal). ASSUMED
CANNY = (12, 30)  # edge thresholds (autocal, at quarter size). ASSUMED
N_BINS = 6
DARK_MEDIAN = 35.0  # a frame whose median grey is under this is too dark. ASSUMED
BRIGHT_MEDIAN = 240.0  # over this, burnt out. ASSUMED
FLAT_RANGE = 25.0  # the 5th to 95th percentile grey range under this: no contrast (fog, lens cap, a wall). ASSUMED
SHARP_MIN = 0.35  # the line response's sharpness (peak over local mean, see below) under this: blurred. ASSUMED
MIN_LINE_SHARE = 0.002  # fewer line pixels than this share of the frame: no court lines found. ASSUMED
MAX_LINE_SHARE = 0.15  # more than this: noise or a busy scene, not court lines (autocal). ASSUMED
WORK_WIDTH = 960  # the fine level's width; the coarse level is half that. ASSUMED


@dataclass(frozen=True)
class Level:
    scale: float  # level pixels per frame pixel
    w: int
    h: int
    dt_ridge: np.ndarray  # (N_BINS * h, w) distance to the nearest line pixel running in each bin's direction
    dt_step: np.ndarray
    ridge_mask: np.ndarray  # (h, w) uint8: 1 where a painted line was found


@dataclass(frozen=True)
class Features:
    width: int
    height: int
    coarse: Level
    fine: Level
    line_share: float
    quality: dict


def line_grey(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float32)
    if f.ndim == 2:
        return f
    grey = 0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]
    red = np.clip(f[..., 2] - np.maximum(f[..., 0], f[..., 1]), 0, None)
    return grey - RED_SHARE * red


def direction_bin(du: np.ndarray, dv: np.ndarray) -> np.ndarray:
    ang = np.nan_to_num(np.mod(np.arctan2(dv, du), np.pi))
    return np.mod(np.round(ang / (np.pi / N_BINS)).astype(np.int64), N_BINS)


def _binned_dt(mask: np.ndarray, theta: np.ndarray) -> np.ndarray:
    out = []
    for b in range(N_BINS):
        dang = np.abs(np.mod(theta - b * np.pi / N_BINS + np.pi / 2, np.pi) - np.pi / 2)
        m = (mask > 0) & (dang <= np.pi / N_BINS)
        out.append(cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3))
    return np.concatenate(out, axis=0)


def _ridge_direction(r: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 1.5)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), 1.5)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), 1.5)
    return np.mod(0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2, np.pi)


def quality(img: np.ndarray) -> dict:
    """Brightness and contrast of the whole frame (MEASURED on this frame)."""
    grey = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sub = grey[::4, ::4].astype(np.float32)
    p5, p50, p95 = (float(v) for v in np.percentile(sub, [5, 50, 95]))
    return {"median_grey": round(p50, 1), "grey_range_5_95": round(p95 - p5, 1)}


def _level(lg: np.ndarray, grey: np.ndarray, w0: int, width: int, thr_ref: list[float]) -> tuple[Level, float, float]:
    s = width / w0
    size = (width, int(round(lg.shape[0] * s)))
    small = cv2.resize(lg, size, interpolation=cv2.INTER_AREA)
    k = max(5, int(round(BLACKHAT_PX * width / 1920.0)) | 1)
    ridge = cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    ridge = cv2.GaussianBlur(ridge, (0, 0), 0.8)
    if not thr_ref:
        med = float(np.median(ridge))
        mad = 1.4826 * float(np.median(np.abs(ridge - med)))
        thr_ref.append(max(RIDGE_MIN, med + RIDGE_NOISE_K * mad, RIDGE_REL * float(np.percentile(ridge, 99.5))))
    thr = thr_ref[0]
    m_r = (ridge > thr * 0.7).astype(np.uint8)
    # sharpness: a sharp band's peak stands well above the response one window away; a blurred one spreads out
    on = ridge > thr
    sharp = 0.0
    if on.any():
        wide = cv2.blur(ridge, (k, k))
        sharp = float(np.median((ridge[on] - wide[on]) / np.maximum(ridge[on], 1e-6)))
    g = cv2.GaussianBlur(cv2.resize(grey, size, interpolation=cv2.INTER_AREA), (0, 0), 1.0)
    m_s = cv2.Canny(np.clip(g, 0, 255).astype(np.uint8), CANNY[0], CANNY[1])
    th_s = np.mod(np.arctan2(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3), cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
                  + np.pi / 2, np.pi)
    lv = Level(s, size[0], size[1], _binned_dt(m_r, _ridge_direction(ridge)), _binned_dt(m_s, th_s), m_r)
    return lv, float(m_r.mean()), sharp


def features(img: np.ndarray) -> Features:
    """The fit's images for one BGR (or grey) frame. Raises BadFrameError, in plain words, if it cannot be used."""
    if img is None or img.ndim not in (2, 3) or min(img.shape[:2]) < 120:
        raise InputError(f"a frame of shape {None if img is None else img.shape} is too small to judge: "
                         "use a full-size frame from the phone")
    h, w = img.shape[:2]
    q = quality(img)
    if q["median_grey"] < DARK_MEDIAN:
        raise BadFrameError(f"the frame is too dark (median grey {q['median_grey']} of 255, MEASURED; needs "
                            f"{DARK_MEDIAN:.0f} or more): turn the court lights on or lock the exposure brighter")
    if q["median_grey"] > BRIGHT_MEDIAN:
        raise BadFrameError(f"the frame is burnt out (median grey {q['median_grey']} of 255, MEASURED): lock the "
                            "exposure darker")
    if q["grey_range_5_95"] < FLAT_RANGE:
        raise BadFrameError(f"the frame has almost no contrast (grey range {q['grey_range_5_95']}, MEASURED; needs "
                            f"{FLAT_RANGE:.0f} or more): is the lens covered or fogged?")
    grey = (img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    lg = line_grey(img)
    thr: list[float] = []
    fine, share, sharp = _level(lg, grey, w, min(WORK_WIDTH, w), thr)
    coarse, _, _ = _level(lg, grey, w, min(WORK_WIDTH, w) // 2, [thr[0]])
    q = {**q, "line_share": round(share, 4), "line_sharpness": round(sharp, 3), "label": "MEASURED"}
    if share < MIN_LINE_SHARE:
        raise BadFrameError(f"no court lines found ({100 * share:.2f}% of the frame looks like a painted line, "
                            f"MEASURED; needs {100 * MIN_LINE_SHARE:.1f}%): is the phone facing the court, and is the "
                            "frame in focus and lit?")
    if share > MAX_LINE_SHARE:
        raise BadFrameError(f"{100 * share:.0f}% of the frame looks like line (MEASURED): too noisy or busy to "
                            "judge. Lock the exposure, clean the lens, or use --clicks")
    if sharp < SHARP_MIN:
        raise BadFrameError(f"the frame is blurred (line sharpness {sharp:.2f}, MEASURED; needs {SHARP_MIN}): tap to "
                            "focus on the front wall, lock focus, and take a frame with nobody moving")
    return Features(w, h, coarse, fine, share, q)


def distance(lv: Level, kind: np.ndarray, b: np.ndarray, uv: np.ndarray, bilinear: bool = False) -> np.ndarray:
    """Distance (level px) from each point uv (level px) to the nearest found pixel of its kind in its direction
    bin. Outside the level's frame: nan."""
    u, v = uv[..., 0], uv[..., 1]
    with np.errstate(invalid="ignore"):
        inside = (u >= 0) & (u <= lv.w - 1) & (v >= 0) & (v <= lv.h - 1)
    vv = np.clip(np.nan_to_num(v), 0, lv.h - 1) + b * lv.h
    uu = np.clip(np.nan_to_num(u), 0, lv.w - 1)
    if bilinear:
        d = np.where(kind == 0, _bilinear(lv.dt_ridge, uu, vv), _bilinear(lv.dt_step, uu, vv))
    else:
        vi, ui = np.rint(vv).astype(np.int64), np.rint(uu).astype(np.int64)
        vi = np.minimum(vi, lv.dt_ridge.shape[0] - 1)
        d = np.where(kind == 0, lv.dt_ridge[vi, ui], lv.dt_step[vi, ui])
    return np.where(inside, d, np.nan)


def _bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u0 = np.clip(np.floor(u).astype(np.int64), 0, img.shape[1] - 2)
    v0 = np.clip(np.floor(v).astype(np.int64), 0, img.shape[0] - 2)
    fu, fv = u - u0, v - v0
    return ((1 - fu) * (1 - fv) * img[v0, u0] + fu * (1 - fv) * img[v0, u0 + 1]
            + (1 - fu) * fv * img[v0 + 1, u0] + fu * fv * img[v0 + 1, u0 + 1])
