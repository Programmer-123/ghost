"""V3's naive baseline for the wrist point, stated before the first validate run. Owner: aryan.

The spec's baseline: the blurred frame's brightest moving blob nearest the previous wrist point.

    blob_baseline(prev_frame, frame, prev_point) -> (u, v)

1. The absolute grey difference between the frame and the previous frame, smoothed by a 5 x 5 Gaussian.
2. Moving pixels: difference above max(12, 3 x 1.4826 x the frame's median difference) grey levels.
3. Blobs: 8-connected regions of moving pixels with at least 4 pixels.
4. The blob nearest the previous wrist point (by its nearest pixel); the answer is its centroid weighted by the
   difference ("brightest"). With no blob the answer is the previous wrist point.

The previous wrist point it is given is the TRUE wrist point one frame earlier, which favours the baseline (the
heads never see any truth from a test clip). validate also prints, as a REPORT row, the error of simply carrying
that true previous point forward.
"""

from __future__ import annotations

import cv2
import numpy as np

MIN_THRESHOLD = 12.0
NOISE_K = 3.0
MIN_AREA = 4


def blob_baseline(prev_frame: np.ndarray, frame: np.ndarray, prev_point: np.ndarray) -> np.ndarray:
    """The baseline's wrist point (u, v) in the frame's pixels."""
    g0 = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    d = cv2.GaussianBlur(np.abs(g1 - g0), (5, 5), 0)
    thr = max(MIN_THRESHOLD, NOISE_K * 1.4826 * float(np.median(d)))
    mask = (d > thr).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    p = np.asarray(prev_point, dtype=float)
    best, best_dist = None, np.inf
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < MIN_AREA:
            continue
        x, y, w, h = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH],
                      stats[i, cv2.CC_STAT_HEIGHT])
        box_gap = np.hypot(max(x - p[0], 0.0, p[0] - (x + w - 1)), max(y - p[1], 0.0, p[1] - (y + h - 1)))
        if box_gap > best_dist:
            continue
        ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
        dist = float(np.min(np.hypot(xs + x - p[0], ys + y - p[1])))
        if dist < best_dist:
            best, best_dist = i, dist
    if best is None:
        return p.copy()
    ys, xs = np.nonzero(labels == best)
    wts = d[ys, xs]
    return np.array([float(np.sum(xs * wts) / np.sum(wts)), float(np.sum(ys * wts) / np.sum(wts))])


__all__ = ["MIN_AREA", "MIN_THRESHOLD", "NOISE_K", "blob_baseline"]
