"""The line finder: where the court's painted lines and wall corners are in a frame (cv2 only). Owner: aryan.

Painted lines are red on white walls and on a wooden floor, so in a "line grey" image (the grey level less a
share of the redness, R - max(G, B)) they are thin dark bands. A black-hat filter (a morphological closing less
the image) keeps exactly the dark structures narrower than its window, whatever the background's brightness,
so a red band on a white wall and on a brown floor both light up, and the walls' slow shading and a wide body do
not. Wall corners have no paint: they are where the brightness steps from one surface to the next, found as
the largest change of the smoothed grey across the corner.

Two uses:
- coarse matching: quarter and half size masks of line pixels and of edge pixels, and their distance
  transforms (how far each pixel is from the nearest found line), for autocal/solve.py's search;
- fine matching: given where the court model says a line should be, `search` looks along the line's normal
  in the full-size images for the band's centre (the centroid of its black-hat response) or the corner's
  step (the peak of the grey's derivative), to a tenth of a pixel.

Several frames of a clip are combined by their per-pixel median first, which removes a moving player.
Every threshold below is ASSUMED, chosen before any check was run.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from autocal.errors import InputError

RED_SHARE = 0.6  # line grey = grey - RED_SHARE x redness. ASSUMED
BLACKHAT_PX = 41  # black-hat window at full size (wider than any band the phone sees from 2 m). ASSUMED
SMOOTH_SD_PX = 1.5  # smoothing before the profile search. ASSUMED
RIDGE_REL = 0.25  # a line pixel holds at least this share of the frame's 99.5th percentile black-hat. ASSUMED
RIDGE_MIN = 6.0  # and at least this many grey levels. ASSUMED
STEP_MIN = 1.5  # a corner's step is at least this many grey levels per pixel. ASSUMED
CANNY = (12, 30)  # edge thresholds at quarter size. ASSUMED


@dataclass(frozen=True)
class Level:
    """One coarse level: the frame scaled by `scale`, distance transforms to line and edge pixels."""

    scale: float
    dt_ridge: np.ndarray
    dt_step: np.ndarray


@dataclass(frozen=True)
class Features:
    """What the line finder made of a frame: full-size response images and coarse levels."""

    width: int
    height: int
    ridge: np.ndarray  # full-size black-hat of the line grey, smoothed (float32)
    grey: np.ndarray  # full-size smoothed grey (float32)
    ridge_thr: float
    levels: tuple[Level, ...]
    line_share: float  # share of quarter-size pixels marked as line


def combine(frames: list[np.ndarray]) -> np.ndarray:
    """One frame from several of the same clip: the per-pixel median, which removes what moves (the player)."""
    if not frames:
        raise InputError("no frames were given: pass at least one frame of the clip")
    shapes = {f.shape for f in frames}
    if len(shapes) != 1:
        raise InputError(f"the frames are not all the same size ({sorted(shapes)}): use frames of one clip")
    if len(frames) == 1:
        return frames[0]
    return np.median(np.stack(frames), axis=0).astype(frames[0].dtype)


def line_grey(img: np.ndarray) -> np.ndarray:
    """Grey less a share of the redness for a BGR frame, or the grey frame itself (float32, 0..255)."""
    if img.ndim == 2:
        return img.astype(np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise InputError(f"a frame must be grey (h, w) or BGR (h, w, 3), not shape {img.shape}")
    f = img.astype(np.float32)
    grey = 0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]
    red = np.clip(f[..., 2] - np.maximum(f[..., 0], f[..., 1]), 0, None)
    return grey - RED_SHARE * red


def features(img: np.ndarray) -> Features:
    """The line finder's images for one frame (BGR or grey, any size; 1920 x 1080 is what it was built for)."""
    if img.ndim not in (2, 3) or min(img.shape[:2]) < 64:
        raise InputError(f"a frame of shape {img.shape} is too small to find court lines in")
    h, w = img.shape[:2]
    lg = line_grey(img)
    k = max(9, int(round(BLACKHAT_PX * w / 1920.0)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    ridge = cv2.morphologyEx(lg, cv2.MORPH_BLACKHAT, kernel)
    ridge = cv2.GaussianBlur(ridge, (0, 0), SMOOTH_SD_PX)
    grey = img.astype(np.float32) if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grey = cv2.GaussianBlur(grey, (0, 0), SMOOTH_SD_PX)
    thr = max(RIDGE_MIN, RIDGE_REL * float(np.percentile(ridge[::4, ::4], 99.5)))
    levels = []
    share = 0.0
    for s in (0.25, 0.5):
        size = (int(round(w * s)), int(round(h * s)))
        r = cv2.resize(ridge, size, interpolation=cv2.INTER_AREA)
        m_r = (r > thr * 0.7).astype(np.uint8)
        g = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
        lo, hi = (CANNY[0], CANNY[1]) if s == 0.25 else (CANNY[0] * 0.8, CANNY[1] * 0.8)
        m_s = cv2.Canny(np.clip(g, 0, 255).astype(np.uint8), lo, hi)
        dt_r = cv2.distanceTransform(1 - m_r, cv2.DIST_L2, 3)
        dt_s = cv2.distanceTransform((m_s == 0).astype(np.uint8), cv2.DIST_L2, 3)
        levels.append(Level(s, dt_r, dt_s))
        if s == 0.25:
            share = float(m_r.mean())
    return Features(w, h, ridge, grey, thr, tuple(levels), share)


def sample_image(img: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinear samples of a float32 image at pixel positions xy (..., 2); outside the frame gives nan."""
    shp = xy.shape[:-1]
    flat = xy.reshape(-1, 2).astype(np.float32)
    mx, my = flat[:, 0].reshape(1, -1), flat[:, 1].reshape(1, -1)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    return out.reshape(shp)


@dataclass(frozen=True)
class Found:
    """For each looked-for point: the signed offset along its normal to the line (px), strength, and ok."""

    offset: np.ndarray
    strength: np.ndarray
    ok: np.ndarray


def search(feat: Features, uv: np.ndarray, normal: np.ndarray, kind: np.ndarray, half_width_px: np.ndarray,
           radius: float, step: float = 0.5) -> Found:
    """Look along each point's image normal, within +-radius px, for the band centre (kind 0) or the step (1)."""
    s = np.arange(-radius, radius + step / 2, step, dtype=np.float32)
    xy = uv[:, None, :] + s[None, :, None] * normal[:, None, :]
    n = len(uv)
    off = np.full(n, np.nan)
    strength = np.zeros(n)
    ok = np.zeros(n, bool)
    ridge = kind == 0
    if ridge.any():
        prof = sample_image(feat.ridge, xy[ridge])
        good = np.all(np.isfinite(prof), axis=1)
        prof = np.where(np.isfinite(prof), prof, 0.0)
        i = np.argmax(prof, axis=1)
        peak = prof[np.arange(len(i)), i]
        hw = np.clip(half_width_px[ridge], 1.0, 30.0)[:, None] + 2.0
        win = np.abs(s[None, :] - s[i][:, None]) <= hw
        wts = np.clip(prof - 0.5 * peak[:, None], 0, None) * win
        cen = (wts * s[None, :]).sum(1) / np.maximum(wts.sum(1), 1e-9)
        edge = (i == 0) | (i == len(s) - 1)
        good &= (peak >= feat.ridge_thr) & ~edge
        off[ridge] = np.where(good, cen, np.nan)
        strength[ridge] = peak
        ok[ridge] = good
    st = ~ridge
    if st.any():
        prof = sample_image(feat.grey, xy[st])
        good = np.all(np.isfinite(prof), axis=1)
        prof = np.where(np.isfinite(prof), prof, 0.0)
        der = np.abs(np.gradient(prof, step, axis=1))
        der[:, :2] = 0.0
        der[:, -2:] = 0.0
        i = np.argmax(der, axis=1)
        j = np.arange(len(i))
        peak = der[j, i]
        lo, hi = der[j, np.clip(i - 1, 0, len(s) - 1)], der[j, np.clip(i + 1, 0, len(s) - 1)]
        den = lo - 2 * peak + hi
        frac = np.where(np.abs(den) > 1e-9, 0.5 * (lo - hi) / den, 0.0)
        good &= (peak >= STEP_MIN) & (np.abs(frac) <= 1.0)
        off[st] = np.where(good, s[i] + frac * step, np.nan)
        strength[st] = peak
        ok[st] = good
    return Found(off, strength, ok)
