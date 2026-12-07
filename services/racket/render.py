"""Made-up frames: tape markers with motion blur, noise and a distractor, and a stick racket. MOCK. Owner: aryan.

Used to test the tape detector (bar R9) and the label page (bar R11). Images are float arrays in 0..1,
height x width x 3, red-green-blue. Nothing here reads a file.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LABEL = "MOCK"
TAPE_RGB = np.array([0.20, 1.00, 0.25])  # ASSUMED: bright green tape
DISTRACTOR_RGB = np.array([0.35, 0.90, 0.30])  # a similar green elsewhere in the picture (a shirt, a line)


@dataclass(frozen=True)
class TapeFrame:
    image: np.ndarray
    centres: np.ndarray  # (P, 2) true marker centres in pixels (x, y), at the middle of the exposure
    hidden: np.ndarray  # (P,) True where the marker was not drawn (hidden by the body)
    blur: np.ndarray  # (2,) the streak in pixels
    distractor: np.ndarray  # (2,) its centre
    label: str = LABEL


def _square(shape: tuple[int, int], centre: np.ndarray, half: float) -> np.ndarray:
    """Coverage (0..1) of each pixel by a square of half-side `half` at `centre`, with soft edges."""
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
    cx = np.clip(half + 0.5 - np.abs(xs - centre[0]), 0.0, 1.0)
    cy = np.clip(half + 0.5 - np.abs(ys - centre[1]), 0.0, 1.0)
    return cx * cy


def streak(shape: tuple[int, int], centre: np.ndarray, half: float, blur: np.ndarray) -> np.ndarray:
    """A square smeared along `blur` (pixels moved during the exposure): the mean of the square over the move."""
    n = int(np.ceil(np.linalg.norm(blur))) * 2 + 1
    out = np.zeros(shape)
    for s in np.linspace(-0.5, 0.5, n):
        out += _square(shape, centre + s * np.asarray(blur, float), half)
    return out / n


def tape_frame(rng: np.random.Generator, size: int = 160, n_markers: int = 3, side_px: float = 3.0,
               blur_px: float = 0.0, noise: float = 0.02, hide: int | None = None) -> TapeFrame:
    """One made-up crop around the racket hand: dark court, tape squares, a distractor, sensor noise.

    side_px: the tape square's side in the image (a 1 cm square is about 2.8 px at 5 m with the phone).
    blur_px: length of the motion streak. hide: index of a marker to leave out (hidden by the body).
    """
    shape = (size, size)
    ys, xs = np.mgrid[0:size, 0:size]
    image = np.repeat((0.18 + 0.10 * xs / size + 0.05 * ys / size)[:, :, None], 3, axis=2) * np.array([1.0, 0.95, 0.9])
    angle = rng.uniform(0, 2 * np.pi)
    blur = blur_px * np.array([np.cos(angle), np.sin(angle)])
    base = np.array([size / 2, size / 2]) + rng.uniform(-12, 12, 2)
    spin = rng.uniform(0, 2 * np.pi)
    rot = np.array([[np.cos(spin), -np.sin(spin)], [np.sin(spin), np.cos(spin)]])
    layout = np.array([[38.0, 0.0], [0.0, -24.0], [0.0, 24.0], [-30.0, 0.0]])[:n_markers]  # tip, hoop sides, throat
    centres = base + layout @ rot.T
    hidden = np.zeros(n_markers, bool)
    if hide is not None:
        hidden[hide] = True
    for c, h in zip(centres, hidden):
        if not h:
            a = np.clip(streak(shape, c, side_px / 2, blur) * 1.0, 0.0, 1.0)[:, :, None]
            image = image * (1 - a) + TAPE_RGB * a
    for _ in range(200):
        distractor = rng.uniform(18, size - 18, 2)
        if np.min(np.linalg.norm(centres - distractor, axis=1)) > 16:
            break
    a = np.clip(streak(shape, distractor, 2.5, np.zeros(2)), 0.0, 1.0)[:, :, None]
    image = image * (1 - a) + DISTRACTOR_RGB * a
    image = np.clip(image + rng.normal(0.0, noise, image.shape), 0.0, 1.0)
    return TapeFrame(image=image, centres=centres, hidden=hidden, blur=blur, distractor=distractor)


def stick_racket(points: dict[str, tuple[float, float]], size: tuple[int, int] = (360, 480),
                 seed: int = 0) -> np.ndarray:
    """A made-up frame for the label page's tests: a grey racket drawn as lines through the named points."""
    rng = np.random.default_rng(seed)
    h, w = size
    ys, xs = np.mgrid[0:h, 0:w]
    image = np.repeat((0.15 + 0.1 * ys / h)[:, :, None], 3, axis=2)

    def line(a: tuple[float, float], b: tuple[float, float], width: float = 2.0) -> None:
        nonlocal image
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        t = np.clip(((xs - a[0]) * d[0] + (ys - a[1]) * d[1]) / max(float(d @ d), 1e-9), 0.0, 1.0)
        dist = np.hypot(xs - (a[0] + t * d[0]), ys - (a[1] + t * d[1]))
        cover = np.clip(width - dist, 0.0, 1.0)[:, :, None]
        image = image * (1 - cover) + 0.8 * cover

    order = ("butt", "grip_top", "throat", "hoop_left", "tip", "hoop_right", "throat")
    have = [points[n] for n in order if n in points]
    for a, b in zip(have[:-1], have[1:]):
        line(a, b)
    return np.clip(image + rng.normal(0.0, 0.01, image.shape), 0.0, 1.0)


__all__ = ["DISTRACTOR_RGB", "TAPE_RGB", "TapeFrame", "stick_racket", "streak", "tape_frame"]
