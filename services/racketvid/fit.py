"""Place and angles of the racket: draw it, compare with the pictures, move it, repeat.

Needs sharp slow motion (240 pictures a second, a shutter near 1/1000 s) and a mapped court. One picture often fits two
quite different poses equally well, so only poses that could have sent a right-hander's forehand to the front wall are
kept, and the runner-up is returned with the answer.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from racketvid.model import Camera, Motion, Shape, coverage, face_angles, outline, to_court

PRIOR_SD = np.r_[[9.0] * 3, [0.6] * 3, [0.25] * 3, [9.0] * 3, [0.4] * 3, [0.08] * 3]
_STEP = np.r_[[0.004] * 3, [0.0006] * 3]
_NOISE = 5.5  # grey levels


@dataclass
class Picture:
    camera: Camera
    t: float  # seconds from the hit
    image: np.ndarray
    court: np.ndarray
    origin: tuple[int, int] = (0, 0)  # where the crop starts in the full frame
    exposure_s: float = 0.001


class _Region:
    """One picture cut down to the part around the racket. Fixed for a whole fit, so that costs compare."""

    def __init__(self, picture: Picture, pose, shape: Shape, margin: int = 30):
        self.camera, self.t, self.exposure = picture.camera, picture.t, picture.exposure_s
        x, y = picture.origin
        height, width = picture.image.shape[:2]
        rotation, position = pose(picture.t)
        edge = self.camera.project(to_court(rotation, position, np.r_[outline(shape), [[0.18, 0.0]]]))
        low = np.maximum(np.floor(edge.min(0) - margin), [x, y]).astype(int)
        high = np.minimum(np.ceil(edge.max(0) + margin), [x + width, y + height]).astype(int)
        if (high - low < 12).any():
            raise ValueError("the racket is outside the picture")
        self.box = (low[0], low[1], high[0] - low[0], high[1] - low[1])
        cut = (slice(low[1] - y, high[1] - y), slice(low[0] - x, high[0] - x))
        now = cv2.GaussianBlur(picture.image[cut].astype(np.float32), (0, 0), 0.7)
        self.court = cv2.GaussianBlur(picture.court[cut].astype(np.float32), (0, 0), 0.7)
        self.change = now - self.court
        self.keep = self._keep(now, rotation, position)

    def _keep(self, now, rotation, position) -> np.ndarray:
        """Leave out the hand side of the grip, the ball and dark clothing."""
        x, y, w, h = self.box
        grip, tip = self.camera.project(to_court(rotation, position, np.array([[0.20, 0.0], [0.60, 0.0]])))
        rows, cols = np.mgrid[y : y + h, x : x + w]
        along = tip - grip
        keep = np.ones((h, w), bool)
        if np.linalg.norm(along) > 10:
            keep = (cols - grip[0]) * along[0] + (rows - grip[1]) * along[1] > 0
        dark = (now.max(2) < 62).astype(np.uint8)
        clothes = cv2.dilate(cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((13, 13), np.uint8)), np.ones((9, 9)))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
        ball = np.zeros((h, w), np.uint8)
        for i in range(1, count):
            _, _, bw, bh, area = stats[i]
            if 14 < area < 250 and 0.55 < bw / bh < 1.8 and area > 0.55 * bw * bh:
                ball |= (labels == i).astype(np.uint8)
        return (keep & (clothes == 0) & (cv2.dilate(ball, np.ones((7, 7))) == 0)).astype(np.float32)

    def residual(self, pose, shape: Shape) -> np.ndarray:
        strings, frame = coverage(self.camera, pose, self.t, self.exposure, shape, self.box)
        covered = sum(frame)
        weight = self.keep.ravel()
        mean = np.r_[15.0, 0.0, np.full(len(frame), 110.0)]
        ridge = np.r_[3.0, 0.05, np.full(len(frame), 2.0)]
        total = np.zeros(strings.shape, np.float32)
        for c in range(3):  # the best colours for this drawing are a small linear solve
            court = self.court[..., c]
            columns = np.stack([strings * (court.mean() - court) / 60, strings, *frame], -1).reshape(-1, len(mean))
            target = (self.change[..., c] + covered * court).ravel()
            weighted = columns * weight[:, None]
            colours = np.linalg.solve(columns.T @ weighted + np.diag(ridge), weighted.T @ target + ridge * mean)
            total += ((target - columns @ colours).reshape(strings.shape) / _NOISE) ** 2
        miss = np.sqrt(total / 3) * self.keep
        return (0.7 * np.sqrt(2 * (np.sqrt(1 + miss * miss / 4) - 1))).ravel()


def _nudged(pose, step):
    turn, shift = Rotation.from_rotvec(step[:3]).as_matrix(), step[3:]

    def moved(t):
        rotation, position = pose(t)
        return turn @ rotation, position + shift

    return moved


def _optimise(regions, motion: Motion, shape: Shape, free, rounds: int, tolerance: float) -> tuple[Motion, float]:
    free = np.asarray(free)

    def cost(residuals, q):
        return sum(float(r @ r) for r in residuals) + float(np.sum((q / PRIOR_SD) ** 2))

    residuals = [r.residual(motion.pose, shape) for r in regions]
    best, damping = cost(residuals, motion.q), 1e-2
    for _ in range(rounds):
        normal, slope = np.diag(1 / PRIOR_SD**2), -motion.q / PRIOR_SD**2
        for region, now in zip(regions, residuals):
            by_pose = np.stack(
                [
                    (region.residual(_nudged(motion.pose, s * e), shape) - region.residual(_nudged(motion.pose, -s * e), shape)) / (2 * s)
                    for s, e in zip(_STEP, np.eye(6))
                ],
                1,
            )
            rotation, position = motion.pose(region.t)
            chain = np.zeros((6, 18))
            for k in free:
                q = motion.q.copy()
                q[k] += 1e-4
                turned, shifted = Motion(motion.base, q).pose(region.t)
                chain[:3, k] = Rotation.from_matrix(turned @ rotation.T).as_rotvec() / 1e-4
                chain[3:, k] = (shifted - position) / 1e-4
            normal += chain.T @ (by_pose.T @ by_pose) @ chain
            slope -= chain.T @ (by_pose.T @ now)
        inner, right = normal[np.ix_(free, free)], slope[free]
        for _ in range(5):
            q = motion.q.copy()
            q[free] += np.linalg.solve(inner + damping * np.diag(np.diag(inner)), right)
            tried = Motion(motion.base, q)
            after = [r.residual(tried.pose, shape) for r in regions]
            new = cost(after, q)
            if new < best:
                break
            damping *= 8
        else:
            break
        gain, motion, residuals, best = best - new, tried, after, new
        damping = max(damping / 6, 1e-5)
        if gain < tolerance * best:
            break
    return motion, best


def plausible(rotation: np.ndarray, slack_deg: float = 0.0) -> bool:
    """Could this face have sent a right-hander's forehand to the front wall?"""
    up, side = face_angles(rotation)
    return -30 - slack_deg < up < 60 + slack_deg and abs(side) < 50 + slack_deg and rotation[0, 0] > 0


def starts(camera: Camera, position: np.ndarray, shaft_px) -> list[np.ndarray]:
    """Racket angles that agree with where the shaft points in the picture, and are plausible."""
    view = position - np.asarray(camera.centre_m)
    view /= np.linalg.norm(view)
    shaft = np.r_[np.asarray(shaft_px, float), 0.0] @ camera.rotation
    shaft -= view * (shaft @ view)
    shaft /= np.linalg.norm(shaft)
    found = []
    for lean in np.radians((-50, -25, 0, 25, 50)):
        along = np.cos(lean) * shaft + np.sin(lean) * view
        side = np.cross(along, view)
        side /= np.linalg.norm(side)
        for roll in np.radians(np.arange(0, 360, 30)):
            across = np.cos(roll) * side + np.sin(roll) * np.cross(along, side)
            rotation = np.stack([along, across, np.cross(along, across)], 1)
            if rotation[1, 2] > 0 and plausible(rotation, 8):
                found.append(rotation)
    return found


@dataclass(frozen=True)
class Fit:
    motion: Motion
    cost: float
    open_deg: float
    sideways_deg: float


def fit(pictures: list[Picture], centre_px, axis_px, depth_m: float, shape: Shape = Shape(), keep: int = 2) -> list[Fit]:
    """Best fit first, then the runner-up. `centre_px` and `axis_px` come from `find_strings` on the picture nearest the
    hit; `depth_m` is how far the racket is from that phone, to about 25 cm (the player's feet on the mapped floor)."""
    ordered = sorted(pictures, key=lambda p: abs(p.t))
    camera = ordered[0].camera
    position = np.asarray(camera.centre_m) + camera.ray(centre_px) * depth_m
    across_view = [s * np.asarray(axis_px, float) for s in (1, -1)]
    options = [r for axis in across_view for r in starts(camera, position, axis)]
    if not options:
        return []

    def here(_t, rotation=options[0]):
        return rotation, position

    regions = [_Region(p, here, shape, margin=45) for p in ordered]
    still = np.r_[0:3, 9:12]
    first = []
    for rotation in options:
        q = np.zeros(18)
        q[9:12] = position
        found, cost = _optimise(regions[:1], Motion(rotation, q), shape, still, 10, 3e-3)
        if plausible(found.pose(0)[0], 5):
            first.append((cost, found))
    first.sort(key=lambda f: f[0])
    chosen: list[tuple[float, Motion]] = []
    for cost, found in first:
        normal = found.pose(0)[0][:, 2]
        if all(abs(normal @ other.pose(0)[0][:, 2]) < np.cos(np.radians(6)) for _, other in chosen):
            chosen.append((cost, found))
        if len(chosen) == keep:
            break
    done = []
    for _, found in chosen:
        for count in sorted({min(3, len(regions)), len(regions)}):
            found, cost = _optimise(regions[:count], found, shape, np.arange(18), 12, 2e-3)
        if plausible(found.pose(0)[0]):
            done.append(Fit(found, cost, *face_angles(found.pose(0)[0])))
    return sorted(done, key=lambda f: f.cost)
