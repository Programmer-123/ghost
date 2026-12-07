"""One frame, one camera: the racket's pose from named points, with both mirror solutions. Owner: aryan.

The pose is X = R m + t: m a point in the racket frame, R the racket's axes in court coordinates, t the
butt's position. It is found by Gauss-Newton (with Levenberg-Marquardt damping) on SO(3) x R3. The 6x6
covariance is ordered [rotation (a small turn in the racket's own frame, radians), translation (metres)].

A flat object seen from far away has two poses that look almost the same: the true one and its mirror in
the plane across the line of sight (the Necker cube effect). Only perspective tells them apart, so both are
always returned, each with its cost.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from racket import so3
from racket.camera import Camera
from racket.model import face_angles_jacobian


class PoseError(ValueError):
    """Too few points, or points that cannot fix a pose."""


@dataclass(frozen=True)
class Pose:
    R: np.ndarray
    t: np.ndarray
    cov: np.ndarray
    cost: float
    iterations: int
    converged: bool

    @property
    def normal(self) -> np.ndarray:
        return self.R[:, 2]

    def face_cov_deg(self, hand: str = "right") -> np.ndarray:
        """2x2 covariance of (face_open_deg, face_side_deg)."""
        J = face_angles_jacobian(self.normal, hand) @ (-self.R @ so3.hat(np.array([0.0, 0.0, 1.0])))
        return J @ self.cov[:3, :3] @ J.T


def whiten(cov: np.ndarray | None, n: int, sigma: float = 1.0) -> np.ndarray:
    """(n, 2, 2) matrices L^T with L L^T = inverse covariance, so |L^T r|^2 is the squared Mahalanobis length."""
    if cov is None:
        return np.broadcast_to(np.eye(2) / sigma, (n, 2, 2)).copy()
    L = np.linalg.cholesky(np.linalg.inv(np.asarray(cov, float)))
    return np.swapaxes(L, -1, -2)


def residual_jac(cam: Camera, R: np.ndarray, t: np.ndarray, pts: np.ndarray, uv: np.ndarray,
                 Wt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Whitened residuals (2n,) and their Jacobian (2n, 6) with respect to [rotation, translation]."""
    X = pts @ R.T + t
    proj, Jx = cam.project_jac(X)
    J = np.concatenate([Jx @ (-R @ so3.hat(pts)), Jx], axis=-1)
    r = np.einsum("nij,nj->ni", Wt, proj - uv)
    J = np.einsum("nij,njk->nik", Wt, J)
    return r.reshape(-1), J.reshape(-1, 6)


def refine(cam: Camera, R: np.ndarray, t: np.ndarray, pts: np.ndarray, uv: np.ndarray, cov: np.ndarray | None = None,
           max_iter: int = 40, tol: float = 1e-10) -> Pose:
    """Polish a starting pose. pts (n, 3) racket-frame points, uv (n, 2) their pixels, cov (n, 2, 2)."""
    Wt = whiten(cov, len(pts))
    lam, it, converged = 1e-4, 0, False
    r, J = residual_jac(cam, R, t, pts, uv, Wt)
    cost = float(r @ r)
    for it in range(1, max_iter + 1):
        H, g = J.T @ J, J.T @ r
        step = np.linalg.solve(H + lam * np.diag(np.diag(H)) + 1e-12 * np.eye(6), -g)
        R2, t2 = R @ so3.exp(step[:3]), t + step[3:]
        if np.any(cam.depth(pts @ R2.T + t2) <= 0.05):
            lam *= 10.0
            continue
        r2, J2 = residual_jac(cam, R2, t2, pts, uv, Wt)
        cost2 = float(r2 @ r2)
        if cost2 <= cost:
            done = cost - cost2 <= tol * (1.0 + cost) and np.linalg.norm(step) < 1e-7
            R, t, r, J, cost, lam = R2, t2, r2, J2, cost2, max(lam / 5.0, 1e-9)
            if done:
                converged = True
                break
        else:
            lam *= 10.0
            if lam > 1e9:
                break
    H = J.T @ J
    cov6 = np.linalg.pinv(H, hermitian=True)
    return Pose(R=R, t=t, cov=cov6, cost=cost, iterations=it, converged=converged)


def planar_start(cam: Camera, pts: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A first guess from the plane-to-image map (a homography) of points that lie in the string plane."""
    if len(pts) < 4:
        raise PoseError("a pose needs at least 4 seen points in one frame; click or detect more points")
    xn = np.column_stack([(uv[:, 0] - cam.cx) / cam.f, (uv[:, 1] - cam.cy) / cam.f])
    scale = np.max(np.abs(pts[:, :2])) or 1.0
    m = pts[:, :2] / scale
    rows = []
    for (a, b), (x, y) in zip(m, xn):
        rows.append([a, b, 1, 0, 0, 0, -x * a, -x * b, -x])
        rows.append([0, 0, 0, a, b, 1, -y * a, -y * b, -y])
    _, sv, Vt = np.linalg.svd(np.asarray(rows))
    if sv[-2] < 1e-9 * sv[0]:
        raise PoseError("the seen points lie on one line, which cannot fix the racket's pose; add a hoop point")
    Hm = Vt[-1].reshape(3, 3)
    Hm[:, :2] /= scale
    norm = 0.5 * (np.linalg.norm(Hm[:, 0]) + np.linalg.norm(Hm[:, 1]))
    Hm = Hm / norm
    if Hm[2, 2] < 0:
        Hm = -Hm
    r1, r2, tc = Hm[:, 0], Hm[:, 1], Hm[:, 2]
    U, _, Vt2 = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
    Rc = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt2)]) @ Vt2
    return cam.R.T @ Rc, cam.R.T @ tc + cam.C


def mirror(cam: Camera, R: np.ndarray, t: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The pose's mirror twin: reflect the racket in the plane across the line of sight through its centre."""
    centre = pts.mean(axis=0)
    c_world = R @ centre + t
    v = c_world - cam.C
    v = v / np.linalg.norm(v)
    R2 = (np.eye(3) - 2.0 * np.outer(v, v)) @ R @ np.diag([1.0, 1.0, -1.0])
    return R2, c_world - R2 @ centre


def solve_pose(cam: Camera, pts: np.ndarray, uv: np.ndarray, cov: np.ndarray | None = None,
               seen: np.ndarray | None = None, start: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[Pose, Pose]:
    """Both mirror solutions, lower cost first. Points must lie in the string plane (z = 0) unless `start` is given."""
    pts, uv = np.asarray(pts, float), np.asarray(uv, float)
    if seen is not None:
        keep = np.asarray(seen, bool)
        pts, uv = pts[keep], uv[keep]
        cov = None if cov is None else np.asarray(cov, float)[keep]
    if len(pts) < 4:
        raise PoseError(f"only {len(pts)} points were seen in this frame; a pose needs at least 4")
    R0, t0 = start if start is not None else planar_start(cam, pts, uv)
    first = refine(cam, R0, t0, pts, uv, cov)
    Rm, tm = mirror(cam, first.R, first.t, pts)
    second = refine(cam, Rm, tm, pts, uv, cov)
    return (first, second) if first.cost <= second.cost else (second, first)


def tilt_sensitivity(R: np.ndarray, view: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """First-order change of the points' image, seen from far away along `view`, when the face tilts.

    Returns (n, 2): metres of image movement per radian of tilt about the shaft (x) and about the hoop's
    width (y), for each racket point. Seen flat-on (view along the face normal) every entry is exactly zero:
    a tilt moves string-plane points along the line of sight, so the outline only changes at second order,
    by 1 - cos(tilt).
    """
    v = np.asarray(view, float) / np.linalg.norm(view)
    P = np.eye(3) - np.outer(v, v)
    out = np.zeros((len(pts), 2))
    for k, axis in enumerate(np.eye(3)[:2]):
        move = np.cross(axis, pts) @ R.T  # d(R exp(d) m)/dd along this axis
        out[:, k] = np.linalg.norm(move @ P.T, axis=1)
    return out


__all__ = ["Pose", "PoseError", "mirror", "planar_start", "refine", "residual_jac", "solve_pose", "tilt_sensitivity",
           "whiten"]
