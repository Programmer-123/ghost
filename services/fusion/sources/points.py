"""Two more sensors, ready for the day there is one: 3D points and ranges. Owner: aryan.

    Points3D   3D positions of joints with a full 3 x 3 covariance each, on their own time stamps: what a
               second camera's triangulation, or a body-tracking kit, would give.
    Range      the distance from a known point to a joint: what one depth pixel gives.

Their time stamps need not be frame times. The motion prior says where a joint is between two frames (a cubic
through the two frames' positions and velocities, fusion/sources/motion.py) and how unsure that is, and the
factor's noise grows by that much. Both are tested in simulation only: no such sensor has been on court.
"""

from __future__ import annotations

import numpy as np

from fusion.config import SLOT, FusionError
from fusion.layout import Factor, FactorSource, Layout
from fusion.sources.motion import bridge_covariance, hermite

N_SOLVED = 12


def _place(layout: Layout, times: np.ndarray, joints: np.ndarray, what: str
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Where each measurement falls among the frames: (kept, first element, weights (4, n), gap, bridge variance)."""
    t = layout.times
    times = np.asarray(times, dtype=float)
    joints = np.asarray(joints)
    bad = [int(j) for j in np.unique(joints) if int(j) not in SLOT]
    if bad:
        raise FusionError(f"{what}: joints {bad} are not among the 12 the estimator solves ({sorted(SLOT)})")
    kept = np.flatnonzero((times >= t[0]) & (times <= t[-1]))
    k = np.clip(np.searchsorted(t, times[kept], side="right") - 1, 0, layout.K - 2)
    dt = t[k + 1] - t[k]
    tau = times[kept] - t[k]
    slot = np.array([SLOT[int(j)] for j in joints[kept]], dtype=np.int64)
    weights = np.stack(hermite(tau / dt))
    weights[1] *= dt
    weights[3] *= dt
    q = np.asarray(layout.context.get("q", np.zeros(N_SOLVED)), dtype=float)
    between = q[slot] * bridge_covariance(tau, dt)[:, 0, 0]  # what the prior leaves unknown between two frames
    return kept, k * N_SOLVED + slot, weights, dt, between, slot


class Points3D(FactorSource):
    """3D joint positions with a full covariance each, at any times inside the swing."""

    name = "points3d"

    def __init__(self, times: np.ndarray, joints: np.ndarray, points: np.ndarray, cov: np.ndarray,
                 huber: float | None = None) -> None:
        """times: (n,) s on the frames' clock. joints: (n,) MediaPipe joint numbers. points: (n, 3) m, in the swing
        file's frame. cov: (n, 3, 3) or (3, 3) covariance in m^2."""
        self.times, self.joints = np.asarray(times, dtype=float), np.asarray(joints)
        self.points = np.asarray(points, dtype=float)
        self.cov = np.broadcast_to(np.asarray(cov, dtype=float), (len(self.times), 3, 3))
        if self.points.shape != (len(self.times), 3) or self.joints.shape != self.times.shape:
            raise FusionError("Points3D needs n times, n joint numbers and (n, 3) points")
        self.huber = huber

    def factors(self, layout: Layout) -> list[Factor]:
        kept, e1, w, _, between, _ = _place(layout, self.times, self.joints, "Points3D")
        y = self.points[kept]
        cov = self.cov[kept] + between[:, None, None] * np.eye(3)
        W = np.linalg.inv(np.linalg.cholesky(cov))  # W^T W = cov^-1
        eye = np.eye(3)
        J = tuple(w[i][:, None, None] * eye for i in range(4))
        return [Factor(self.name, ("p", "v", "p", "v"), (e1, e1, e1 + N_SOLVED, e1 + N_SOLVED),
                       residual=lambda p1, v1, p2, v2: (w[0][:, None] * p1 + w[1][:, None] * v1 + w[2][:, None] * p2
                                                        + w[3][:, None] * v2 - y),
                       jacobian=lambda p1, v1, p2, v2: J, sqrt_info=W, huber=self.huber, linear=True)]


class Range(FactorSource):
    """Distances from known points to joints, at any times inside the swing."""

    name = "range"

    def __init__(self, times: np.ndarray, joints: np.ndarray, origin: np.ndarray, distance: np.ndarray,
                 sd: np.ndarray | float, huber: float | None = None) -> None:
        """times: (n,) s. joints: (n,) MediaPipe joint numbers. origin: (3,) or (n, 3) the known point(s), m.
        distance: (n,) m. sd: the range noise, m."""
        self.times, self.joints = np.asarray(times, dtype=float), np.asarray(joints)
        self.origin = np.broadcast_to(np.asarray(origin, dtype=float), (len(self.times), 3))
        self.distance = np.asarray(distance, dtype=float)
        self.sd = np.broadcast_to(np.asarray(sd, dtype=float), self.times.shape)
        if self.distance.shape != self.times.shape or self.joints.shape != self.times.shape:
            raise FusionError("Range needs n times, n joint numbers and n distances")
        self.huber = huber

    def factors(self, layout: Layout) -> list[Factor]:
        kept, e1, w, _, between, _ = _place(layout, self.times, self.joints, "Range")
        origin, distance = self.origin[kept], self.distance[kept][:, None]
        sd = np.sqrt(self.sd[kept] ** 2 + between)[:, None]

        def point(p1: np.ndarray, v1: np.ndarray, p2: np.ndarray, v2: np.ndarray) -> np.ndarray:
            return w[0][:, None] * p1 + w[1][:, None] * v1 + w[2][:, None] * p2 + w[3][:, None] * v2 - origin

        def residual(p1: np.ndarray, v1: np.ndarray, p2: np.ndarray, v2: np.ndarray) -> np.ndarray:
            return np.linalg.norm(point(p1, v1, p2, v2), axis=1, keepdims=True) - distance

        def jacobian(p1: np.ndarray, v1: np.ndarray, p2: np.ndarray, v2: np.ndarray) -> tuple[np.ndarray, ...]:
            d = point(p1, v1, p2, v2)
            unit = (d / np.linalg.norm(d, axis=1, keepdims=True))[:, None, :]
            return tuple(w[i][:, None, None] * unit for i in range(4))

        return [Factor(self.name, ("p", "v", "p", "v"), (e1, e1, e1 + N_SOLVED, e1 + N_SOLVED), residual=residual,
                       jacobian=jacobian, sd=sd, huber=self.huber)]
