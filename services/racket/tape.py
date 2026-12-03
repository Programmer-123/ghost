"""Tape markers: bright squares of tape on the frame, found as colour blobs with sub-pixel centres. Owner: aryan.

Each pixel is scored by how much of it is tape (its colour, between the local background's and the tape's).
Blobs of tape are found, each blob's centre is the tape-weighted mean of its pixels, and its covariance knows
about motion blur: a streak's centre is well known across the streak and poorly known along it.

    covariance = s0^2 I + (0.15 * streak length)^2 t t^T      t: the streak's direction

with s0 from the pixel noise and the blob's size, and the streak's length from the blob's own shape (its
second moments). Names are given by matching blobs to rough predicted positions (from the last frame or the
swing estimate): the match must also keep the markers' layout, which is what rejects a distractor of the same
colour. A marker with no blob near its prediction is returned unseen (hidden by the body).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import ndimage

BLUR_SHARE = 0.15  # ASSUMED: how much of a streak's length its centre is uncertain by
LAYOUT_SD_PX = 8.0  # ASSUMED: how far a predicted marker can be off relative to the others (a turn between frames)
MISS_COST = 9.0  # a marker left unseen costs as much as one 3 sd away from its predicted place in the layout
LABEL = "MEASURED from the frame it is given; MOCK when that frame is made up"


class TapeError(ValueError):
    """An image or a prediction the detector cannot use."""


@dataclass(frozen=True)
class Blob:
    centre: np.ndarray  # (x, y) pixels
    cov: np.ndarray  # 2x2 pixels^2
    weight: float
    streak_px: float


def tape_fraction(image: np.ndarray, colour: np.ndarray, window: int = 21) -> tuple[np.ndarray, float]:
    """How much of each pixel is tape (0..1), and the size of the tape-minus-background colour step.

    A fast marker smears into a dim streak: each pixel is part tape, part background. So the pixel is not
    compared with the tape's pure colour. It is placed on the line from the local background (a median over
    `window` pixels) to the tape colour, and pixels that sit off that line (other colours) are dropped.
    """
    image = np.asarray(image, float)
    if image.ndim != 3 or image.shape[2] != 3:
        raise TapeError(f"the frame must be height x width x 3 colours; got shape {image.shape}")
    # the background is smooth: its median is taken on every third pixel (a window of the same size in the frame)
    k = 3
    small = np.stack([ndimage.median_filter(image[::k, ::k, c], size=max(3, window // k), mode="nearest")
                      for c in range(3)], axis=2)
    back = np.repeat(np.repeat(small, k, axis=0), k, axis=1)[:image.shape[0], :image.shape[1]]
    step = np.asarray(colour, float) - back
    size2 = np.sum(step * step, axis=2)
    diff = image - back
    alpha = np.sum(diff * step, axis=2) / np.maximum(size2, 1e-6)
    off = np.linalg.norm(diff - alpha[:, :, None] * step, axis=2)
    alpha = np.where(off < 0.12 + 0.25 * np.clip(alpha, 0.0, 1.0), alpha, 0.0)
    return np.clip(alpha, 0.0, 1.0), float(np.sqrt(np.median(size2)))


def find_blobs(image: np.ndarray, colour: np.ndarray, noise: float = 0.02, min_weight: float = 2.0,
               threshold: float | None = None) -> list[Blob]:
    """Every blob of tape-like colour, with a sub-pixel centre and a blur-aware covariance."""
    alpha, step = tape_fraction(image, colour)
    sd_alpha = noise / max(step, 1e-6)
    threshold = max(5.0 * sd_alpha, 0.08) if threshold is None else threshold
    labels, _ = ndimage.label(alpha > threshold, structure=np.ones((3, 3)))
    blobs = []
    for idx, sl in enumerate(ndimage.find_objects(labels), start=1):
        ys, xs = np.mgrid[sl[0], sl[1]]
        w = np.where(labels[sl] == idx, alpha[sl], 0.0)
        total = float(w.sum())
        if total < min_weight:
            continue
        cx, cy = float((w * xs).sum() / total), float((w * ys).sum() / total)
        dx, dy = xs - cx, ys - cy
        sxy = (w * dx * dy).sum()
        second = np.array([[(w * dx * dx).sum(), sxy], [sxy, (w * dy * dy).sum()]]) / total
        vals, vecs = np.linalg.eigh(second + 1e-9 * np.eye(2))
        # a uniform streak of length L has variance L^2/12 along it
        streak = float(np.sqrt(max(12.0 * (vals[1] - vals[0]), 0.0)))
        # weights with independent noise sd_alpha: the centre's variance per axis is sd_alpha^2 * sum(r^2) / total^2
        r2 = float(((w > 0) * (dx * dx + dy * dy)).sum()) / 2.0
        s0 = max(sd_alpha * np.sqrt(r2) / total, 0.15)  # the soft-edge model is itself good to about 0.15 px
        t = vecs[:, 1]
        cov = s0 ** 2 * np.eye(2) + (BLUR_SHARE * streak) ** 2 * np.outer(t, t)
        blobs.append(Blob(centre=np.array([cx, cy]), cov=cov, weight=total, streak_px=streak))
    return blobs


def detect(image: np.ndarray, colour: np.ndarray, predicted: np.ndarray, search_px: float = 25.0,
           noise: float = 0.02, layout_sd_px: float = LAYOUT_SD_PX) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Named markers in one frame: xy (P, 2), cov (P, 2, 2) and seen (P,).

    predicted: (P, 2) rough positions, one per marker name, good to about `search_px` as a whole and to about
    `layout_sd_px` relative to each other. The blobs chosen are the ones that sit near their predictions AND keep
    the predicted layout. The cost is a chi-square: each marker's offset from the common shift over layout_sd_px,
    squared, plus the common shift over search_px; a marker left unseen costs MISS_COST (about 3 sd).
    """
    predicted = np.asarray(predicted, float)
    P = len(predicted)
    blobs = find_blobs(image, colour, noise)
    options = []
    for p in predicted:
        near = sorted((float(np.linalg.norm(b.centre - p)), i) for i, b in enumerate(blobs))
        options.append([i for d, i in near if d <= search_px][:4] + [-1])
    best, best_cost = None, np.inf
    for pick in product(*options):
        used = [i for i in pick if i >= 0]
        if len(set(used)) != len(used):
            continue
        offs = np.array([blobs[i].centre - predicted[k] for k, i in enumerate(pick) if i >= 0])
        missing = P - len(used)
        if len(used) == 0:
            cost = MISS_COST * P
        else:
            spread = float(np.sum((offs - offs.mean(axis=0)) ** 2)) / layout_sd_px ** 2  # the layout moves as one
            shift = len(used) * float(np.sum(offs.mean(axis=0) ** 2)) / search_px ** 2
            cost = spread + shift + MISS_COST * missing
        if cost < best_cost:
            best, best_cost = pick, cost
    xy, cov, seen = np.zeros((P, 2)), np.tile(np.eye(2) * 1e6, (P, 1, 1)), np.zeros(P, bool)
    for k, i in enumerate(best):
        if i >= 0:
            xy[k], cov[k], seen[k] = blobs[i].centre, blobs[i].cov, True
    return xy, cov, seen


__all__ = ["BLUR_SHARE", "Blob", "LAYOUT_SD_PX", "MISS_COST", "TapeError", "detect", "find_blobs", "tape_fraction"]
