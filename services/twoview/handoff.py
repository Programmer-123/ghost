"""The hand-off record for triangulated 3D points, and the swing files' frame. REPORT ONLY. Owner: aryan.

Points3D is what this package passes on: one row per joint and time, each with a 3x3 covariance.
Times are seconds on camera A's audio clock, joints are MediaPipe's landmark indices, positions are
court metres (physics/ball.py's axes). The fusion solver is built in parallel, so nothing here
imports it: the record is plain arrays.

The swing files (services/measure/hit_files.py) hold joints in a hip-centred, y-up, metre frame whose
axes are the phone's: x to the picture's left, y up, z away from the phone. For a phone that looks
straight down the court at the front wall that is the court's axes with x and z turned round
(physics.skeleton.court_axes): p_swing = M (p_court - hip centre), M = diag(-1, 1, -1). The hip centre
used for each row is kept in the record, so converting there and back loses nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from twoview.errors import InputError

L_HIP, R_HIP = 23, 24
SWING_FROM_COURT = np.diag([-1.0, 1.0, -1.0])


@dataclass
class Points3D:
    """3D points with covariances. frame is "court" or "swing" (hip-centred, y up, as the swing files)."""

    times: np.ndarray  # (n,) seconds on camera A's audio clock
    joints: np.ndarray  # (n,) MediaPipe landmark index of each row
    xyz: np.ndarray  # (n, 3) metres
    cov: np.ndarray  # (n, 3, 3) metres squared
    frame: str = "court"
    origin: np.ndarray | None = None  # (n, 3) court position of the hip centre each row is measured from (swing)
    axes: np.ndarray | None = None  # 3x3 M with p_swing = M (p_court - origin) (swing frame only)
    label: str = "MOCK"
    report_only: bool = True

    def __post_init__(self) -> None:
        self.times, self.joints = np.asarray(self.times, float), np.asarray(self.joints, int)
        self.xyz, self.cov = np.asarray(self.xyz, float), np.asarray(self.cov, float)
        n = len(self.times)
        if self.joints.shape != (n,) or self.xyz.shape != (n, 3) or self.cov.shape != (n, 3, 3):
            raise InputError(f"Points3D needs times (n,), joints (n,), xyz (n, 3) and cov (n, 3, 3); got "
                             f"{self.times.shape}, {self.joints.shape}, {self.xyz.shape}, {self.cov.shape}.")
        if self.frame not in ("court", "swing"):
            raise InputError(f"Points3D.frame must be 'court' or 'swing', not {self.frame!r}.")

    def __len__(self) -> int:
        return len(self.times)

    def joint(self, j: int) -> Points3D:
        """The rows of one joint."""
        k = self.joints == j
        return replace(self, times=self.times[k], joints=self.joints[k], xyz=self.xyz[k], cov=self.cov[k],
                       origin=None if self.origin is None else self.origin[k])


def swing_axes(cam_R: np.ndarray | None = None) -> np.ndarray:
    """M with p_swing = M (p_court - hip centre). cam_R is the phone's rotation (rows right, down, forward);
    None is a phone that looks straight down the court at the front wall."""
    if cam_R is None:
        return SWING_FROM_COURT.copy()
    return np.diag([-1.0, -1.0, 1.0]) @ np.asarray(cam_R, float)


def hip_centres(p: Points3D) -> tuple[np.ndarray, np.ndarray]:
    """Times and court positions of the hip centre: the middle of joints 23 and 24 where both exist."""
    left, right = p.joint(L_HIP), p.joint(R_HIP)
    both, il, ir = np.intersect1d(left.times, right.times, return_indices=True)
    if len(both) == 0:
        raise InputError("the swing files' frame is measured from the hip centre, and these points hold no time at "
                         "which both hips (joints 23 and 24) are present. Pass hip_times and hip_xyz.")
    return both, 0.5 * (left.xyz[il] + right.xyz[ir])


def to_swing_frame(p: Points3D, hip_times: np.ndarray | None = None, hip_xyz: np.ndarray | None = None,
                   axes: np.ndarray | None = None) -> Points3D:
    """Court points in the swing files' frame. The hip centre is read at each row's own time (straight lines
    between the hip times given). Covariances are turned with the axes; the hip centre's own doubt is not added."""
    if p.frame != "court":
        raise InputError("to_swing_frame takes points in court coordinates; these are already in the swing frame.")
    if hip_times is None or hip_xyz is None:
        hip_times, hip_xyz = hip_centres(p)
    hip_times, hip_xyz = np.asarray(hip_times, float), np.asarray(hip_xyz, float)
    order = np.argsort(hip_times)
    origin = np.stack([np.interp(p.times, hip_times[order], hip_xyz[order, a]) for a in range(3)], axis=1)
    M = swing_axes() if axes is None else np.asarray(axes, float)
    return replace(p, xyz=(p.xyz - origin) @ M.T, cov=M @ p.cov @ M.T, frame="swing", origin=origin, axes=M)


def to_court_frame(p: Points3D) -> Points3D:
    """Swing-frame points back in court coordinates, using the hip centres the record carries."""
    if p.frame != "swing" or p.origin is None or p.axes is None:
        raise InputError("to_court_frame takes points made by to_swing_frame (they carry their hip centres).")
    M = p.axes
    return replace(p, xyz=p.xyz @ M + p.origin, cov=M.T @ p.cov @ M, frame="court", origin=None, axes=None)


def from_fits(fits: dict[int, object], times: np.ndarray, label: str = "MOCK") -> Points3D:
    """Points3D read off fitted paths (triangulate.TrackFit by joint index) at the times asked for."""
    times = np.asarray(times, float)
    js = sorted(fits)
    if not js:
        raise InputError("no fitted joint paths were given, so there are no 3D points to hand on.")
    return Points3D(times=np.tile(times, len(js)), joints=np.repeat(js, len(times)),
                    xyz=np.concatenate([fits[j].position(times) for j in js]),
                    cov=np.concatenate([fits[j].position_cov(times) for j in js]), label=label)
