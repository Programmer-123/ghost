"""The racket as a drawing: outline, movement and exposure smear."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

LENGTH_M = 0.686  # the longest a squash racket may be, and what almost all adult rackets are
CENTRE_M = 0.50  # the point a pose refers to: the middle of the strings, this far from the butt
STEP_S = 0.010  # turn rates and speeds are per 10 ms


@dataclass(frozen=True)
class Shape:
    """Throat distance from the butt, half widths up the hoop, and where the throat bridge crosses, in metres."""

    throat: float = 0.265
    half_widths: tuple[float, float, float, float] = (0.055, 0.090, 0.092, 0.060)
    bridge: float = 0.345


@dataclass(frozen=True)
class Camera:
    """A pinhole phone. `rotvec` turns court axes into camera axes (x right, y down, z forward)."""

    focal_px: float
    rotvec: tuple[float, float, float]
    centre_m: tuple[float, float, float]
    principal_px: tuple[float, float] = (960.0, 540.0)

    @property
    def rotation(self) -> np.ndarray:
        return Rotation.from_rotvec(self.rotvec).as_matrix()

    def project(self, points: np.ndarray) -> np.ndarray:
        local = (np.asarray(points, float) - self.centre_m) @ self.rotation.T
        return self.focal_px * local[..., :2] / local[..., 2:] + np.asarray(self.principal_px)

    def ray(self, pixel) -> np.ndarray:
        """Direction from the phone through a pixel, scaled so that one unit is one metre of depth."""
        return np.r_[(np.asarray(pixel, float) - self.principal_px) / self.focal_px, 1.0] @ self.rotation

    @classmethod
    def look_at(cls, centre, target, focal_px: float) -> Camera:
        forward = np.asarray(target, float) - centre
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        turn = np.stack([right, np.cross(forward, right), forward])
        return cls(focal_px, tuple(Rotation.from_matrix(turn).as_rotvec()), tuple(centre))


def outline(shape: Shape, inset: float = 0.0, count: int = 48) -> np.ndarray:
    """The hoop in the racket's own plane: x from the butt to the tip, y across."""
    head = LENGTH_M - shape.throat
    along = np.r_[shape.throat, shape.throat + head * np.array([0.22, 0.48, 0.74, 0.93]), LENGTH_M]
    across = np.r_[0.007, shape.half_widths, 0.0]
    points = np.c_[np.r_[along, along[-2::-1]], np.r_[across, -across[-2::-1]]]
    knots = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(points, axis=0), axis=1)))]
    curve = CubicSpline(knots, points)(np.linspace(0, knots[-1], count))
    if inset:
        tangent = np.gradient(curve, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None] + 1e-9
        curve = curve + np.c_[tangent[:, 1], -tangent[:, 0]] * inset
    return curve


def to_court(rotation: np.ndarray, position: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Points in the racket's plane, placed on court. Columns of `rotation`: shaft, across, face normal."""
    return np.c_[points[:, 0] - CENTRE_M, points[:, 1]] @ rotation[:, :2].T + position


@dataclass
class Motion:
    """A racket near one hit. `q`: small turn, turn rate and its change, position, speed and its change (3 each)."""

    base: np.ndarray
    q: np.ndarray = field(default_factory=lambda: np.zeros(18))

    def pose(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        u, q = t / STEP_S, self.q
        turn = Rotation.from_rotvec(q[3:6] * u + q[6:9] * u * u / 2) * Rotation.from_rotvec(q[:3])
        return turn.as_matrix() @ self.base, q[9:12] + q[12:15] * u + q[15:18] * u * u / 2


def face_angles(rotation: np.ndarray) -> tuple[float, float]:
    """(open, sideways) in degrees. Open is the face tilted up; sideways is it turned towards the right wall."""
    normal = rotation[:, 2] * (-1.0 if rotation[1, 2] < 0 else 1.0)
    return float(np.degrees(np.arcsin(np.clip(normal[2], -1, 1)))), float(np.degrees(np.arctan2(normal[0], normal[1])))


ARCS = ((0, 9), (9, 20), (20, 28), (28, 39), (39, 47))  # the hoop in five pieces, each with its own colour
_SUB = 16  # sub-pixel steps used when drawing


def coverage(camera: Camera, pose, t: float, exposure_s: float, shape: Shape, box) -> tuple[np.ndarray, list[np.ndarray]]:
    """How much of each pixel the strings and each frame piece cover, averaged over the exposure."""
    x0, y0, w, h = box
    steps = 2 if exposure_s < 0.002 else 6
    outer, inner = outline(shape), outline(shape, 0.010)
    half = len(inner) // 2
    first = int(np.argmax(inner[:half, 0] > shape.bridge))
    last = len(inner) - 1 - int(np.argmax(inner[::-1][:half, 0] > shape.bridge))
    u = np.linspace(-1, 1, 9)
    bridge = np.c_[shape.bridge - 0.022 * (1 - u * u), -inner[first, 1] * u][::-1]
    bed = np.r_[inner[first : last + 1], bridge]
    bridge_bar = np.r_[bridge, (bridge - [0.010, 0])[::-1]]
    top = shape.throat + 0.012
    shaft = np.array([[0.17, 0.0065], [top, 0.0085], [top, -0.0085], [0.17, -0.0065]])
    pieces = [np.r_[outer[a : b + 1], inner[a : b + 1][::-1]] for a, b in ARCS] + [bridge_bar, shaft]
    strings = np.zeros((h, w), np.float32)
    frame = np.zeros((len(pieces), h, w), np.float32)
    for k in range(steps):
        rotation, position = pose(t + exposure_s * ((k + 0.5) / steps - 0.5))

        def drawn(points):
            pixels = camera.project(to_court(rotation, position, points)) - [x0, y0]
            layer = np.zeros((h, w), np.uint8)
            cv2.fillPoly(layer, [np.round(pixels * _SUB).astype(np.int32)], 255, cv2.LINE_AA, 4)
            return layer.astype(np.float32)

        taken = np.zeros((h, w), np.float32)
        for j, points in enumerate(pieces):
            layer = np.minimum(drawn(points), 255 - taken)
            frame[j] += layer
            taken += layer
        strings += np.minimum(drawn(bed), 255 - taken)

    def soft(layer):
        return cv2.GaussianBlur(layer / (255 * steps), (0, 0), 1.1)

    return soft(strings), [soft(f) for f in frame]
