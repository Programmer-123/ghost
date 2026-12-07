"""Calibrate one camera from clicked court landmarks. Owner: aryan.

Given six or more named court points (court.LANDMARKS) clicked in one frame, find the camera's
focal length, principal point, two distortion terms, rotation and position. A direct linear
solution starts it; scipy.optimize.least_squares refines it with a soft-L1 loss so one bad click
cannot drag the answer. Gentle priors keep the weakly seen numbers sensible: the principal point
near the frame's middle, distortion near zero, and the focal length near the value the device
reports (the GhostCapture sidecar's video.field_of_view_deg when there is one). A tape-measured
lens position can be given as one more prior; the result then also says how far the court lines
alone put the camera from that tape reading, so a wrong reading or a mis-clicked landmark shows up
instead of being averaged in.

The covariance is the inverse of J'J at the answer, J being the derivative of the whitened
residuals (clicks at their stated sd, plus the priors) by the camera's 11 numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.linalg import rq
from scipy.optimize import least_squares

from twoview.camera import N_CAM_PARAMS, Camera, look_at, Device
from twoview.court import L, LANDMARKS, LINE_WIDTH_M, SOLID_LANDMARKS, W, landmark_array, line_normal
from twoview.errors import CalibrationError

CLICK_SD_PX = 2.0
MIN_LINE_PX = 1.0  # a painted line must look at least this thick in the picture before it can be clicked. ASSUMED


@dataclass(frozen=True)
class CalibPrior:
    """How far the weakly seen numbers may stray. ASSUMED."""

    focal_rel_sd: float = 0.15  # no sidecar: the device's nominal field of view is only a rough guide
    centre_sd_px: float = 25.0
    k1_sd: float = 0.02
    k2_sd: float = 0.02

    def info(self, focal_px: float, position_sd_m: float | None = None) -> np.ndarray:
        """The priors as a diagonal information matrix over the camera's 11 numbers."""
        d = np.zeros(N_CAM_PARAMS)
        d[0] = 1.0 / (self.focal_rel_sd * focal_px) ** 2
        d[1] = d[2] = 1.0 / self.centre_sd_px ** 2
        d[3], d[4] = 1.0 / self.k1_sd ** 2, 1.0 / self.k2_sd ** 2
        if position_sd_m is not None:
            d[8:11] = 1.0 / position_sd_m ** 2
        return np.diag(d)


SIDECAR_PRIOR = CalibPrior(focal_rel_sd=0.03)  # the sidecar reports the field of view of the format in use. ASSUMED 3%
TAPE_SD_M = 0.03  # how well a tape measure places a lens in the court. ASSUMED


def focal_from_fov(width: int, height: int, fov_deg: float) -> float:
    """Focal length in pixels from the sidecar's field of view: f = (long side / 2) / tan(fov / 2).

    The sidecar's video.field_of_view_deg is the active format's horizontal field of view, which runs along
    the frame's long side however the device is held."""
    return 0.5 * max(width, height) / np.tan(np.radians(fov_deg) / 2.0)


@dataclass
class Calibration:
    """A calibrated camera with its covariance over [f, cx, cy, k1, k2, rotation (3), position (3)]."""

    cam: Camera
    cov: np.ndarray
    rms_px: float
    names: list[str]
    residuals_px: np.ndarray = field(repr=False, default=None)
    converged: bool = True
    lines_only_gap_cm: float | None = None  # how far the court lines alone put the lens from the tape reading
    report_only: bool = True

    @property
    def position_sd_m(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov)[8:11])

    @property
    def focal_sd_px(self) -> float:
        return float(np.sqrt(self.cov[0, 0]))


def design_cov(cam: Camera, X: np.ndarray, click_sd: float = CLICK_SD_PX, prior: CalibPrior = SIDECAR_PRIOR,
               position_sd_m: float | None = None) -> np.ndarray:
    """The covariance a calibration from landmarks X (n, 3) would have, by error propagation."""
    _, _, Jp = cam.project_jac(X, True)
    J = Jp.reshape(-1, N_CAM_PARAMS) / click_sd
    return np.linalg.inv(J.T @ J + prior.info(cam.f, position_sd_m))


def line_thickness_px(cam: Camera, names: list[str], X: np.ndarray) -> np.ndarray:
    """How thick each landmark's 50 mm line looks from the camera, in pixels (inf for the building's own corners).

    A line seen at a grazing angle is thin: from a lens 10 cm above the floor the short line, 5 m away, is a
    third of a pixel thick and cannot be clicked. thickness = 50 mm x |normal . sight line| x f / distance.
    """
    to = cam.C - X
    dist = np.linalg.norm(to, axis=1)
    cosang = np.abs(np.einsum("ni,ni->n", to, np.array([line_normal(x) for x in X]))) / np.maximum(dist, 1e-9)
    thick = LINE_WIDTH_M * cosang * cam.f / np.maximum(dist, 1e-9)
    return np.where([n in SOLID_LANDMARKS for n in names], np.inf, thick)


def visible_landmarks(cam: Camera, margin: float = 0.02, min_line_px: float = MIN_LINE_PX) -> list[str]:
    """The court landmarks a person could click in this camera: inside the frame, and painted lines thick enough."""
    names, X = landmark_array()
    ok = cam.in_frame(X, margin) & (line_thickness_px(cam, names, X) >= min_line_px)
    return [n for n, k in zip(names, ok) if k]


def _dlt(X: np.ndarray, uv: np.ndarray, width: int, height: int) -> Camera | None:
    """A first camera by the direct linear transform, or None when the points do not fix one."""
    if len(X) < 6 or np.linalg.svd(X - X.mean(0), compute_uv=False)[2] < 0.05:
        return None
    mx, sx = X.mean(0), X.std()
    mu, su = uv.mean(0), uv.std()
    Xn, un = (X - mx) / sx, (uv - mu) / su
    A = np.zeros((2 * len(X), 12))
    Xh = np.hstack([Xn, np.ones((len(X), 1))])
    A[0::2, 0:4], A[0::2, 8:12] = Xh, -un[:, :1] * Xh
    A[1::2, 4:8], A[1::2, 8:12] = Xh, -un[:, 1:] * Xh
    Pn = np.linalg.svd(A)[2][-1].reshape(3, 4)
    Tu = np.array([[su, 0, mu[0]], [0, su, mu[1]], [0, 0, 1.0]])
    Tx = np.eye(4)
    Tx[:3, :3], Tx[:3, 3] = np.eye(3) / sx, -mx / sx
    P = Tu @ Pn @ Tx
    K, R = rq(P[:, :3])
    S = np.diag(np.sign(np.diag(K)))
    K, R = K @ S, S @ R
    if np.linalg.det(R) < 0:
        R, P = -R, -P
    C = -np.linalg.solve(P[:, :3], P[:, 3])
    K = K / K[2, 2]
    f = 0.5 * (K[0, 0] + K[1, 1])
    if not np.isfinite(f) or f <= 0:
        return None
    return Camera(f=float(f), cx=float(K[0, 2]), cy=float(K[1, 2]), k1=0.0, k2=0.0, R=R, C=C, width=width,
                  height=height)


def _refine(cam0: Camera, X: np.ndarray, uv: np.ndarray, click_sd: float, prior: CalibPrior, focal_px: float,
            position: tuple[np.ndarray, float] | None = None) -> tuple[Camera, float, bool]:
    """Least squares from a first camera, in three short stages so the rotation step stays small in each."""
    base = replace(cam0, f=float(np.clip(cam0.f, 0.5 * focal_px, 2.0 * focal_px)),
                   cx=float(np.clip(cam0.cx, 0.3 * cam0.width, 0.7 * cam0.width)),
                   cy=float(np.clip(cam0.cy, 0.3 * cam0.height, 0.7 * cam0.height)))
    psd = np.array([prior.focal_rel_sd * focal_px, prior.centre_sd_px, prior.centre_sd_px, prior.k1_sd, prior.k2_sd])
    centre = np.array([focal_px, cam0.width / 2.0, cam0.height / 2.0, 0.0, 0.0])
    n_prior = 5 if position is None else 8
    Jprior = np.zeros((n_prior, N_CAM_PARAMS))
    Jprior[np.arange(5), np.arange(5)] = 1.0 / psd
    if position is not None:
        Jprior[5:8, 8:11] = np.eye(3) / position[1]
    scale = np.array([10.0, 10.0, 10.0, 0.01, 0.01, 0.01, 0.01, 0.01, 0.05, 0.05, 0.05])
    cost, ok = np.inf, False
    for _ in range(3):
        def resid(x: np.ndarray, base: Camera = base) -> np.ndarray:
            cam = base.shifted(x)
            now = np.array([cam.f, cam.cx, cam.cy, cam.k1, cam.k2])
            parts = [((cam.project(X) - uv) / click_sd).ravel(), (now - centre) / psd]
            if position is not None:
                parts.append((cam.C - position[0]) / position[1])
            return np.concatenate(parts)

        def jac(x: np.ndarray, base: Camera = base) -> np.ndarray:
            return np.vstack([base.shifted(x).project_jac(X, True)[2].reshape(-1, N_CAM_PARAMS) / click_sd, Jprior])

        with np.errstate(over="ignore", invalid="ignore"):  # scipy's step search can overflow far from the answer
            sol = least_squares(resid, np.zeros(N_CAM_PARAMS), jac=jac, method="trf", loss="soft_l1", f_scale=3.0,
                                x_scale=scale, max_nfev=40)
        base, cost, ok = base.shifted(sol.x), float(sol.cost), bool(sol.success)
        if np.max(np.abs(sol.x / scale)) < 1e-3:
            break
    if np.any(base.depth(X) < 0.05):
        cost = np.inf  # a camera with landmarks behind the lens is no answer
    return base, cost, ok


def _best_camera(X: np.ndarray, uv: np.ndarray, width: int, height: int, focal_px: float, prior: CalibPrior,
                 click_sd: float, starts: list[Camera], position: tuple[np.ndarray, float] | None) -> tuple:
    best: tuple[Camera, float, bool] | None = None
    for c in starts:
        got = _refine(c, X, uv, click_sd, prior, focal_px, position)
        if best is None or got[1] < best[1]:
            best = got
    if best is None or best[1] > 25.0 * len(X):
        dev = Device("guess", width=max(width, height), height=min(width, height),
                     fov_deg=float(np.degrees(2 * np.arctan(0.5 * max(width, height) / focal_px))))
        for x in (0.3, W / 2, W - 0.3):
            for z in (0.3, L / 2, L - 0.3):
                for h in (0.3, 1.3):
                    c = look_at([x, h, z], X.mean(0), dev, portrait=height > width)
                    got = _refine(c, X, uv, click_sd, prior, focal_px, position)
                    if best is None or got[1] < best[1]:
                        best = got
    return best


def calibrate(clicks: dict[str, tuple[float, float]], width: int, height: int, focal_prior_px: float,
              prior: CalibPrior = CalibPrior(), click_sd: float = CLICK_SD_PX, start: Camera | None = None,
              like: Camera | None = None, position_prior: tuple[np.ndarray, float] | None = None) -> Calibration:
    """Calibrate a camera from clicked landmarks {name: (u, v)}.

    focal_prior_px is the focal length the device reports (focal_from_fov of the sidecar's field of view,
    with prior=SIDECAR_PRIOR) or a nominal one. position_prior = (court xyz of the lens, sd in metres) is a
    tape-measured position; with it the result's lines_only_gap_cm says how far the court lines alone put the
    lens from that reading. start is an optional first guess of the camera. like gives the frame rate, readout
    and exposure to copy into the result.
    """
    if len(clicks) < 6:
        raise CalibrationError(f"{len(clicks)} court points were clicked; a calibration needs at least 6. "
                               f"Click more of: {', '.join(LANDMARKS)}.")
    names, X = landmark_array(list(clicks))
    uv = np.array([clicks[n] for n in names], float)
    starts = [c for c in (start, _dlt(X, uv, width, height)) if c is not None]
    if position_prior is not None:
        dev = Device("guess", width=max(width, height), height=min(width, height),
                     fov_deg=float(np.degrees(2 * np.arctan(0.5 * max(width, height) / focal_prior_px))))
        starts.insert(0, look_at(position_prior[0], X.mean(0), dev, portrait=height > width))
    lines_only = _best_camera(X, uv, width, height, focal_prior_px, prior, click_sd, starts, None)
    gap = None
    best = lines_only
    if position_prior is not None:
        gap = float(100.0 * np.linalg.norm(lines_only[0].C - np.asarray(position_prior[0], float)))
        best = _best_camera(X, uv, width, height, focal_prior_px, prior, click_sd, starts + [lines_only[0]],
                            (np.asarray(position_prior[0], float), float(position_prior[1])))
    cam, _, ok = best
    res = cam.project(X) - uv
    rms = float(np.sqrt(np.mean(res ** 2)))
    if rms > 10.0 * click_sd:
        raise CalibrationError(f"the clicked points do not fit any camera (reprojection error {rms:.1f} px). Check "
                               "that each click sits on the landmark it is named after"
                               + ("." if gap is None else f", and the tape reading (the lines alone put the lens "
                                                          f"{gap:.0f} cm from it)."))
    if like is not None:
        cam = replace(cam, fps=like.fps, readout_s=like.readout_s, exposure_s=like.exposure_s)
    _, _, Jp = cam.project_jac(X, True)
    J = Jp.reshape(-1, N_CAM_PARAMS) / click_sd
    cov = np.linalg.inv(J.T @ J + prior.info(focal_prior_px, None if position_prior is None else position_prior[1]))
    return Calibration(cam=cam, cov=cov, rms_px=rms, names=names, residuals_px=res, converged=ok,
                       lines_only_gap_cm=gap)
