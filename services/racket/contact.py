"""Where on the strings the ball met the racket: from the camera, and (weakly) from the watch. Owner: aryan.

Camera. The ball's image position is fitted before contact (a straight line in time) and after it (a
parabola, the ball is fast and close) and both are read at the contact instant. That pixel's ray is cut with
the string plane from the swing estimator, one ball radius in front of the strings. The answer is (u, v) in
metres from the string centre: u along the shaft towards the tip, v across. Seen nearly flat-on this is a
well-posed measurement, which is why the back camera is good here and poor for the face angle.

Watch. An off-centre hit twists the racket about its shaft and jolts the forearm's roll rate. The step in
roll rate across contact, divided by the ball's change of momentum, is calibrated against the camera's v
with blocks held out. At 100 samples a second this is a blunt tool (see services/wrist/impact.py's caveats):
the numbers say how blunt.

Everything here is PREDICTED for a real swing (it rests on the estimated pose) and MOCK in simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from racket import ball as ballmod
from racket import so3
from racket.camera import Camera
from racket.keypoints import BallTrack, GyroData
from racket.model import RacketModel

LABEL = "PREDICTED"


class ContactError(ValueError):
    """The ball or the pose cannot give a contact point."""


@dataclass(frozen=True)
class ContactPoint:
    uv: np.ndarray  # (u, v) metres from the string centre
    cov: np.ndarray  # 2x2
    ball_px: np.ndarray  # the ball's image position at contact
    ball_px_cov: np.ndarray
    n_before: int
    n_after: int
    label: str = LABEL
    report_only: bool = True


def _fit_at(t: np.ndarray, xy: np.ndarray, var: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Weighted polynomial fit of image position against time (t = 0 is contact): the value at 0 and its 2x2
    covariance (the same for both image axes, from each point's mean variance)."""
    A = np.vander(t, degree + 1, increasing=True)
    w = 1.0 / var
    N = np.linalg.inv(A.T @ (A * w[:, None]))
    coef = N @ (A.T @ (xy * w[:, None]))
    return coef[0], N[0, 0] * np.eye(2)


def ball_at_contact(ball: BallTrack, t_contact: float) -> tuple[np.ndarray, np.ndarray, int, int]:
    """The ball's pixel at the contact instant and its covariance, from the frames either side."""
    tau = ball.times - t_contact
    var = 0.5 * np.trace(ball.cov, axis1=-2, axis2=-1)
    parts = []
    before = ball.seen & (tau < -1e-4) & (tau > -0.06)
    after = np.nonzero(ball.seen & (tau > 1e-4))[0][:6]
    if before.sum() >= 3:
        parts.append(_fit_at(tau[before], ball.xy[before], var[before], 1))
    if len(after) >= 4:
        parts.append(_fit_at(tau[after], ball.xy[after], var[after], 2))
    if not parts:
        raise ContactError("the ball is seen in too few frames around contact (3 before or 4 after are needed)")
    info = sum(np.linalg.inv(c) for _, c in parts)
    cov = np.linalg.inv(info)
    mean = cov @ sum(np.linalg.inv(c) @ m for m, c in parts)
    return mean, cov, int(before.sum()), int(len(after))


def _uv_from(px: np.ndarray, R: np.ndarray, centre: np.ndarray, cam: Camera) -> np.ndarray:
    n = R[:, 2] if R[2, 2] < 0 else -R[:, 2]  # the hitting side looks at the front wall
    d = cam.ray(px)
    lam = ((centre + ballmod.BALL_RADIUS_M * n - cam.C) @ n) / (d @ n)
    m = R.T @ (cam.C + lam * d - ballmod.BALL_RADIUS_M * n - centre)
    return m[:2]


def camera_contact_point(ball: BallTrack, readoff, cam: Camera, t_contact: float, sd_contact_s: float = 0.0005,
                         v_in: np.ndarray | None = None) -> ContactPoint:
    """(u, v) on the strings with its covariance, from the ball's pixels and the estimator's pose at contact.

    readoff: a racket.swing.ReadOff (R, centre, pose_cov, v_head). The covariance carries the ball's pixel
    noise, the pose's covariance and the contact time's doubt (the ball and the strings slide past each other).
    """
    px, px_cov, nb, na = ball_at_contact(ball, t_contact)
    R, centre = readoff.R, readoff.centre
    uv = _uv_from(px, R, centre, cam)
    J = np.zeros((2, 8))
    for i in range(8):
        h = 1e-5 if i >= 2 else 1e-3
        d = np.zeros(8)
        d[i] = h
        plus = _uv_from(px + d[:2], R @ so3.exp(d[2:5]), centre + d[5:8], cam)
        minus = _uv_from(px - d[:2], R @ so3.exp(-d[2:5]), centre - d[5:8], cam)
        J[:, i] = (plus - minus) / (2 * h)
    S = np.zeros((8, 8))
    S[:2, :2], S[2:, 2:] = px_cov, readoff.pose_cov
    v_in = ballmod.DEFAULT_V_IN if v_in is None else np.asarray(v_in, float)
    slide = (R.T @ (v_in - readoff.v_head))[:2]
    cov = J @ S @ J.T + sd_contact_s ** 2 * np.outer(slide, slide)
    return ContactPoint(uv=uv, cov=cov, ball_px=px, ball_px_cov=px_cov, n_before=nb, n_after=na)


def roll_step(gyro: GyroData, t_contact: float, clock_offset: float = 0.0, span_s: float = 0.045,
              guard_s: float = 0.005) -> tuple[float, float]:
    """The jump in the watch's roll rate (about watch x, rad/s) across contact, and a rough sd for it.

    A straight line is fitted to the samples before contact and another to those after; both are read at the
    contact instant. Returns (nan, nan) when a side has fewer than 3 unclipped samples.
    """
    t = gyro.t - clock_offset - t_contact
    x = gyro.omega[:, 0]
    good = np.abs(x) < 0.98 * gyro.full_scale
    out, var = [], 0.0
    for pick in (good & (t < -guard_s) & (t > -span_s), good & (t > guard_s) & (t < span_s)):
        if pick.sum() < 3:
            return float("nan"), float("nan")
        A = np.vander(t[pick], 2, increasing=True)
        coef, res, *_ = np.linalg.lstsq(A, x[pick], rcond=None)
        dof = max(int(pick.sum()) - 2, 1)
        s2 = float(np.sum((A @ coef - x[pick]) ** 2)) / dof
        var += s2 * float(np.linalg.inv(A.T @ A)[0, 0])
        out.append(coef[0])
    return float(out[1] - out[0]), float(np.sqrt(var))


def impulse(launch: np.ndarray, normal: np.ndarray, v_in: np.ndarray | None = None) -> float:
    """The ball's change of momentum along the face normal (newton seconds), from the measured launch."""
    v_in = ballmod.DEFAULT_V_IN if v_in is None else np.asarray(v_in, float)
    return float(ballmod.BALL_MASS_KG * abs((ballmod.velocity_of(launch) - v_in) @ normal))


def watch_v(steps: np.ndarray, impulses: np.ndarray, v_camera: np.ndarray,
            blocks: np.ndarray) -> tuple[np.ndarray, float]:
    """The watch's own estimate of v (metres across the strings) for every hit, calibrated on OTHER blocks.

    x = roll step / impulse. A zero and a gain are fitted against the camera's v on the other blocks.
    Returns the estimates and the calibration's residual sd (which still holds the camera's own noise).
    """
    x = np.asarray(steps, float) / np.asarray(impulses, float)
    est, fits = ballmod.held_out(x, v_camera, blocks, fit_gain=True)
    return est, float(np.mean([f.resid_sd for f in fits]))


def fuse(v_cam: np.ndarray, var_cam: np.ndarray, v_watch: np.ndarray, var_watch: float) -> np.ndarray:
    """Inverse-variance mix of the camera's and the watch's v. Hits with no watch value keep the camera's."""
    wc, ww = 1.0 / np.asarray(var_cam, float), 1.0 / max(var_watch, 1e-12)
    mix = (wc * v_cam + ww * np.where(np.isfinite(v_watch), v_watch, 0.0)) / (wc + ww)
    return np.where(np.isfinite(v_watch), mix, v_cam)


__all__ = ["ContactError", "ContactPoint", "ball_at_contact", "camera_contact_point", "fuse", "impulse", "roll_step",
           "watch_v"]
