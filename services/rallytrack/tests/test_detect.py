"""The detector on pixel windows (SPEC 4.2, 6.3): centroids, streaks, lines, empty windows, player boxes.
Owner: aryan."""

from __future__ import annotations

import numpy as np

from rallytrack import camera as cm
from rallytrack import detect as dt
from rallytrack import synth as sy

D_PX = 4.0
LEVEL = 30.0


def _width(_u: np.ndarray, _v: np.ndarray) -> np.ndarray:
    return np.full(len(_u), D_PX)


def _ball(shape: tuple[int, int], centres: np.ndarray, level: float = LEVEL) -> np.ndarray:
    return level * sy._disc_cover(shape, np.atleast_2d(centres), D_PX / 2)


def _ppm(_u: np.ndarray, _v: np.ndarray) -> np.ndarray:
    return np.full(len(_u), 60.0)  # px per metre: a fast ball may streak 75 m/s x 1/60 s x 60 px/m = 75 px


def _found(diff: np.ndarray, noise: np.ndarray | None = None) -> dt.Found:
    if noise is None:
        noise = dt.row_noise(diff)
    return dt.detect(diff, noise, _width, 1.0 / 60.0, _ppm)


def test_a_noise_free_ball_is_found_within_five_hundredths_of_a_pixel():
    for c in ([50.3, 40.7], [61.75, 33.2], [20.0, 70.5]):
        got = _found(_ball((100, 120), np.array(c)))
        assert len(got.u) == 1
        assert abs(got.u[0] - c[0]) < 0.05 and abs(got.v[0] - c[1]) < 0.05


def test_a_streak_s_centroid_is_the_middle_of_the_exposure():
    a, b = np.array([30.0, 40.0]), np.array([42.0, 45.0])
    sub = a + (b - a) * np.linspace(0.0, 1.0, sy.WIN_SUBS)[:, None]
    got = _found(_ball((100, 120), sub))
    assert len(got.u) == 1
    mid = 0.5 * (a + b)
    assert np.hypot(got.u[0] - mid[0], got.v[0] - mid[1]) < 0.1
    assert got.length[0] > np.hypot(*(b - a))


def test_a_ball_over_a_painted_line_is_found():
    rng = np.random.default_rng(3)
    H, W = 90, 140
    base = np.zeros((H, W))
    base[:, 60:66] += sy.LINE_LEVEL  # a line, as the background median keeps it
    path = [np.array([40.0 + 4 * k, 45.0]) for k in range(9)]
    stack = [base + _ball((H, W), p, LEVEL * 0.6) + rng.normal(0, 1.0, (H, W)) for p in path]
    bg = dt.background(np.stack(stack))
    k = 5  # the ball sits on the line (u 60)
    diff = stack[k] - bg
    got = _found(diff)
    assert len(got.u) >= 1
    j = int(np.argmin(np.hypot(got.u - path[k][0], got.v - path[k][1])))
    assert np.hypot(got.u[j] - path[k][0], got.v[j] - path[k][1]) < 0.5


def test_an_empty_window_gives_nothing():
    rng = np.random.default_rng(5)
    diff = rng.normal(0.0, 1.5, (120, 160))
    got = _found(diff)
    assert len(got.u) == 0 and len(got.boxes) == 0


def test_a_player_box_swallows_a_ball_beside_it():
    cam = cm.design_camera()
    H, W = cam.height, cam.width
    u0, v0 = int(W * 0.30), int(H * 0.70)
    diff = np.zeros((220, 200))
    diff[20:200, 40:110] = 30.0  # a player's blob, far larger than a ball
    got = dt.detect(diff, dt.row_noise(diff) + 1.0, _width, 1.0 / 60.0, origin=(float(u0), float(v0)))
    assert len(got.boxes) == 1
    box = got.boxes[0]
    beside = np.array([box[2] + 2.0, 0.5 * (box[1] + box[3])])  # 2 px to the right of the box: within a ball width
    far = np.array([box[2] + 60.0, 0.5 * (box[1] + box[3])])
    keep, counts = dt.drop_rule(cam, np.array([0, 0]), np.array([beside[0], far[0]]), np.array([beside[1], far[1]]),
                                np.array([0]), got.boxes)
    assert list(keep) == [False, True]
    assert counts["player"] == 1
