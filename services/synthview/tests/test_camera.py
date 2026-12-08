"""V1's fast version and the camera's geometry. Owner: aryan."""

from __future__ import annotations

import cv2
import numpy as np

from synthview.camera import Camera, clip_frustum, look_at


def _cam(k1: float = 0.03) -> Camera:
    R, t = look_at(np.array([3.0, 1.3, 9.4]), np.array([5.2, 1.0, 5.5]), roll_rad=0.02)
    return Camera(fx=470.0, fy=468.0, cx=321.0, cy=179.0, R=R, t=t, k1=k1, k2=-0.01)


def test_project_agrees_with_opencv():
    cam = _cam()
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.uniform(4, 6.4, 400), rng.uniform(0, 2.2, 400), rng.uniform(4, 7, 400)])
    ref, _ = cv2.projectPoints(X, cam.rvec(), cam.t.astype(np.float64), cam.K, cam.dist)
    assert np.max(np.abs(ref.reshape(-1, 2) - cam.project(X))) < 1e-6


def test_a_wrong_convention_would_be_caught():
    cam = _cam()
    X = np.array([[5.0, 1.2, 5.0], [6.0, 0.3, 6.5]])
    bad = Camera(fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy, R=cam.R.T, t=cam.t, k1=cam.k1, k2=cam.k2)
    ref, _ = cv2.projectPoints(X, cam.rvec(), cam.t.astype(np.float64), cam.K, cam.dist)
    with np.errstate(all="ignore"):
        try:
            err = np.max(np.abs(ref.reshape(-1, 2) - bad.project(X)))
        except ValueError:
            err = np.inf
    assert err > 0.5
    nodist = Camera(fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy, R=cam.R, t=cam.t)
    corner = cam.centre + 5.0 * (cam.R.T @ np.array([0.6, 0.35, 1.0]))  # towards the image's corner
    ref, _ = cv2.projectPoints(corner[None], cam.rvec(), cam.t.astype(np.float64), cam.K, cam.dist)
    assert np.max(np.abs(ref.reshape(-1, 2) - nodist.project(corner[None]))) > 0.5


def test_look_at_puts_the_target_in_the_middle():
    target = np.array([5.2, 1.0, 5.5])
    R, t = look_at(np.array([3.0, 1.3, 9.4]), target)
    cam = Camera(fx=470.0, fy=470.0, cx=320.0, cy=180.0, R=R, t=t)
    assert np.allclose(cam.project(target), [320.0, 180.0], atol=1e-9)
    assert np.isclose(np.linalg.det(R), 1.0)
    up = cam.project(target + np.array([0.0, 0.5, 0.0]))
    assert up[1] < 180.0  # world up is image up


def test_clip_frustum_keeps_vertices_where_distortion_is_one_to_one():
    cam = _cam(k1=-0.04)
    floor = np.array([[0, 0, 0], [6.4, 0, 0], [6.4, 0, 9.75], [0, 0, 9.75]], float)
    P = clip_frustum(cam, cam.to_camera(floor))
    assert len(P) >= 3
    assert np.all(P[:, 2] >= 0.05 - 1e-9)
    assert np.all(np.abs(P[:, 0] / P[:, 2]) <= 1.15 * 321.0 / 470.0 + 1e-9)
