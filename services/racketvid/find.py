"""Find the racket by its strings: a patch a little darker and greener than the empty court behind it."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Patch:
    centre_px: tuple[float, float]
    length_px: float
    width_px: float
    axis: tuple[float, float]  # along the patch, either way round
    area_px: int
    touches_edge: bool

    @property
    def ratio(self) -> float:
        return self.width_px / self.length_px


def empty_court(frames: list[np.ndarray]) -> np.ndarray:
    """The court with nobody on it: the middle value of each pixel over frames in which the player moves about."""
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def find_strings(image: np.ndarray, court: np.ndarray, min_area_px: int = 350) -> Patch | None:
    """The biggest string-like patch, or None. Colours are OpenCV's blue, green, red."""
    now = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 2)
    change = now - cv2.GaussianBlur(court.astype(np.float32), (0, 0), 2)
    greener = change[..., 1] - change[..., 2] > 2.6
    yellow = now[..., 1] - now[..., 0] > 30  # a yellow or lime shirt is greener too
    mask = (greener & ~yellow & (now.max(2) > 80) & (change.mean(2) < -1)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    j = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    x, y, w, h, area = stats[j]
    if area < min_area_px:
        return None
    rows, cols = np.nonzero(labels == j)
    points = np.c_[cols, rows].astype(float)
    centre = points.mean(0)
    spread, axes = np.linalg.eigh(np.cov((points - centre).T))
    edge = x < 3 or y < 3 or x + w > image.shape[1] - 3 or y + h > image.shape[0] - 3
    return Patch(tuple(centre), 4 * spread[1] ** 0.5, 4 * max(spread[0], 0) ** 0.5, tuple(axes[:, 1]), int(area), bool(edge))
