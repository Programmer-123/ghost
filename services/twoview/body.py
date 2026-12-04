"""A made-up forehand drive in court coordinates: body, racket and ball. MOCK. Owner: aryan.

A right-hander stands side-on to the forehand wall. Pelvis and shoulders turn, the upper arm sweeps
round the shoulder, the elbow opens and the forearm rolls, each a smooth step in time. The racket is
rigid in the hand; its face normal at contact is planted. The ball leaves the strings at contact and
flies to the front wall by physics/ball.py's gravity and drag. Nothing here is a recording.

Joints follow MediaPipe's 33 indices (physics/skeleton.py). The racket's model points are the four
ends of the hoop, in the racket's own frame: x along the shaft, z the face normal.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline

from physics.ball import BALL_DIAMETER_M, _rk4, ball_speed_from_racket, launch_direction

R_WRIST, R_ELBOW, R_SHOULDER, L_SHOULDER, L_ELBOW, L_WRIST = 16, 14, 12, 11, 13, 15
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 23, 24, 25, 26, 27, 28
N_JOINTS = 33
HEAD_DIST_M = 0.45  # hand to the middle of the strings (physics/skeleton.py RACKET_HEAD_M)
HOOP_MODEL: dict[str, tuple[float, float, float]] = {
    "hoop_tip": (HEAD_DIST_M + 0.135, 0.0, 0.0),
    "hoop_throat": (HEAD_DIST_M - 0.135, 0.0, 0.0),
    "hoop_left": (HEAD_DIST_M, 0.09, 0.0),
    "hoop_right": (HEAD_DIST_M, -0.09, 0.0),
}
HOOP_NAMES = list(HOOP_MODEL)
# Capsules of the body that can hide the hand, the racket or the ball: (joint a, joint b, radius m).
# -1 is the middle of the hips, -2 the middle of the shoulders, 0 the head (a ball round the nose).
CAPSULES: list[tuple[str, int, int, float]] = [
    ("torso", -1, -2, 0.15), ("head", 0, 0, 0.11),
    ("racket upper arm", R_SHOULDER, R_ELBOW, 0.05), ("racket forearm", R_ELBOW, R_WRIST, 0.04),
    ("other upper arm", L_SHOULDER, L_ELBOW, 0.05), ("other forearm", L_ELBOW, L_WRIST, 0.04),
    ("left thigh", L_HIP, L_KNEE, 0.08), ("right thigh", R_HIP, R_KNEE, 0.08),
    ("left shank", L_KNEE, L_ANKLE, 0.055), ("right shank", R_KNEE, R_ANKLE, 0.055),
]


def _step(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(x))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _perp(v: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """The part of v across the unit vector axis, as a unit vector."""
    return _unit(v - np.sum(v * axis, axis=-1, keepdims=True) * axis)


def face_angles(normal: np.ndarray) -> tuple[float, float]:
    """Tilt (deg, + open, the face looking up) and left or right angle (deg, + towards the right wall) of a
    face normal. The racket has no front or back here, so the normal is first turned to look at the front wall."""
    n = np.asarray(normal, float)
    n = -n if n[2] > 0 else n
    return float(np.degrees(np.arcsin(np.clip(n[1], -1, 1)))), float(np.degrees(np.arctan2(n[0], -n[2])))


def normal_from_angles(tilt_deg: float, lr_deg: float) -> np.ndarray:
    """The unit face normal with the given tilt and left or right angle (the convention of launch_direction)."""
    return launch_direction(tilt_deg, lr_deg)


@dataclass(frozen=True)
class SwingSpec:
    """What is planted in one MOCK swing."""

    contact: tuple[float, float, float] = (5.4, 0.6, 5.0)  # court xyz of the middle of the strings at contact
    t_contact: float = 0.5  # seconds on the master clock
    wrist_speed: float = 10.0  # m/s at contact
    face_tilt_deg: float = 6.0
    face_lr_deg: float = 2.0
    launch_elev_deg: float = 10.0
    launch_dir_deg: float = 2.3
    window: tuple[float, float] = (-0.45, 0.35)  # seconds either side of contact that the truth covers
    label: str = "MOCK"


def _local(tau: np.ndarray, hip_y: float = 0.76) -> dict[str, np.ndarray]:
    """The right-hander's body at times tau from contact (already scaled), origin on the floor under the hips."""
    n = len(tau)
    rad = np.radians
    yp = rad(-25.0 + 60.0 * _step((tau + 0.03) / 0.09))
    ys = rad(-65.0 + 110.0 * _step((tau + 0.02) / 0.09))
    hip_c = np.tile([0.0, hip_y, 0.0], (n, 1))
    lean = rad(34.0)
    trunk = np.stack([np.sin(lean) * np.cos(yp), np.full(n, np.cos(lean)), -np.sin(lean) * np.sin(yp)], 1)
    sh_c = hip_c + 0.50 * trunk
    sh_off = np.stack([0.19 * np.sin(ys), np.zeros(n), 0.19 * np.cos(ys)], 1)
    hip_off = np.stack([0.13 * np.sin(yp), np.zeros(n), 0.13 * np.cos(yp)], 1)
    J = np.zeros((n, N_JOINTS, 3))
    J[:, R_SHOULDER], J[:, L_SHOULDER] = sh_c + sh_off, sh_c - sh_off
    J[:, R_HIP], J[:, L_HIP] = hip_c + hip_off, hip_c - hip_off
    # Racket arm: azimuth a (from the side wall towards the front wall), depression b, elbow angle e.
    a = ys + rad(-70.0 + 150.0 * _step((tau + 0.005) / 0.085))
    b = rad(-20.0 + 68.0 * _step((tau + 0.06) / 0.06) - 50.0 * _step((tau - 0.10) / 0.09))
    e = rad(95.0 + 55.0 * _step((tau + 0.03) / 0.05) - 30.0 * _step((tau - 0.12) / 0.09))
    u = np.stack([np.cos(b) * np.cos(a), -np.sin(b), -np.cos(b) * np.sin(a)], 1)
    lag = np.stack([np.sin(a), np.zeros(n), np.cos(a)], 1)
    trail = 1.0 - 0.9 * _step((tau + 0.02) / 0.03)  # the hand trails the elbow until just before contact
    lift = 0.8 - 1.8 * _step((tau + 0.08) / 0.05) + 1.4 * _step((tau - 0.13) / 0.10)
    w = _perp(trail[:, None] * lag + lift[:, None] * np.array([0.0, 1.0, 0.0]), u)
    f = np.cos(np.pi - e)[:, None] * u + np.sin(np.pi - e)[:, None] * w
    J[:, R_ELBOW] = J[:, R_SHOULDER] + 0.30 * u
    J[:, R_WRIST] = J[:, R_ELBOW] + 0.27 * f
    e2 = _perp(-u, f)
    e3 = np.cross(f, e2)
    roll = rad(70.0 - 130.0 * _step(tau / 0.036))
    h2 = np.cos(roll)[:, None] * e2 + np.sin(roll)[:, None] * e3
    hand = np.stack([f, h2, np.cross(f, h2)], axis=2)  # columns: forearm, across, normal
    grip = J[:, R_WRIST] + 0.08 * f
    J[:, 18], J[:, 20], J[:, 22] = grip + 0.03 * h2, grip + 0.02 * f, grip - 0.03 * h2
    # The other arm, held out for balance, turning with the shoulders.
    cs, sn = np.cos(ys), np.sin(ys)

    def turned(v: tuple[float, float, float]) -> np.ndarray:
        v = np.asarray(v) / np.linalg.norm(v)
        return np.stack([v[0] * cs + v[2] * sn, np.full(n, v[1]), -v[0] * sn + v[2] * cs], 1)

    J[:, L_ELBOW] = J[:, L_SHOULDER] + 0.30 * turned((0.4, -0.7, -0.5))
    J[:, L_WRIST] = J[:, L_ELBOW] + 0.27 * turned((0.7, 0.3, -0.3))
    for k, off in ((17, (0.06, 0.0, -0.03)), (19, (0.08, 0.02, 0.0)), (21, (0.05, 0.03, 0.02))):
        J[:, k] = J[:, L_WRIST] + turned(off) * np.linalg.norm(off)
    # Head: the nose and the face points round it.
    nose = sh_c + 0.20 * trunk + 0.09 * turned((1.0, -0.3, 0.0))
    J[:, 0] = nose
    for k in range(1, 11):
        side = -1.0 if k in (1, 2, 3, 7, 9) else 1.0
        back = -0.08 if k in (7, 8) else (-0.01 if k < 7 else 0.0)
        up = 0.03 if k < 7 else (0.0 if k < 9 else -0.04)
        J[:, k] = nose + turned((back, 0.0, side * (0.07 if k in (7, 8) else 0.03))) * np.hypot(back, 0.05) \
            + np.array([0.0, up, 0.0])
    # Legs: feet planted, knees by two-link reach.
    for hip, knee, ankle, heel, toe, foot in ((L_HIP, L_KNEE, L_ANKLE, 29, 31, (0.40, 0.08, -0.35)),
                                              (R_HIP, R_KNEE, R_ANKLE, 30, 32, (-0.15, 0.08, 0.40))):
        an = np.tile(foot, (n, 1))
        d = an - J[:, hip]
        dist = np.minimum(np.linalg.norm(d, axis=1), 0.87)
        along = (0.45 ** 2 - 0.43 ** 2 + dist ** 2) / (2 * dist)
        out = np.sqrt(np.maximum(0.45 ** 2 - along ** 2, 0.0))
        dn = _unit(d)
        J[:, knee] = J[:, hip] + along[:, None] * dn + out[:, None] * _perp(np.tile([1.0, 0.0, 0.0], (n, 1)), dn)
        J[:, ankle], J[:, heel], J[:, toe] = an, an + [-0.05, -0.05, 0.0], an + [0.15, -0.06, 0.0]
    return {"joints": J, "hand": hand, "grip": grip}


@dataclass
class Swing:
    """One MOCK swing: the truth at any time, plus fast interpolators over the window."""

    spec: SwingSpec
    scale: float  # how much the nominal swing was slowed to reach the planted wrist speed
    R_grip: np.ndarray  # hand frame to racket frame
    hip_y: float  # hip height that puts the strings at the planted contact height with the feet on the floor
    shift: np.ndarray  # local origin in court coordinates
    ball_t: np.ndarray = field(repr=False, default=None)
    ball_xyz: np.ndarray = field(repr=False, default=None)
    ball_v0: np.ndarray = field(repr=False, default=None)
    _joint_spl: CubicSpline = field(repr=False, default=None)
    _hoop_spl: CubicSpline = field(repr=False, default=None)
    _ball_spl: CubicSpline = field(repr=False, default=None)
    _cache: dict = field(repr=False, default_factory=dict)

    @property
    def tc(self) -> float:
        return self.spec.t_contact

    @property
    def model_points(self) -> np.ndarray:
        return np.array([HOOP_MODEL[k] for k in HOOP_NAMES], float)

    def state(self, t: np.ndarray) -> dict[str, np.ndarray]:
        """Exact truth at master times t: joints (n, 33, 3), racket R (n, 3, 3) and origin (n, 3), hoop (n, 4, 3)."""
        t = np.atleast_1d(np.asarray(t, float))
        loc = _local((t - self.tc) / self.scale, self.hip_y)
        R = loc["hand"] @ self.R_grip
        origin = loc["grip"] + self.shift
        hoop = origin[:, None, :] + np.einsum("nij,kj->nki", R, self.model_points)
        return {"joints": loc["joints"] + self.shift, "R": R, "origin": origin, "hoop": hoop}

    def _one(self, key: tuple[str, int]) -> CubicSpline:
        if key not in self._cache:
            src = self._joint_spl if key[0] == "j" else self._hoop_spl
            cols = slice(3 * key[1], 3 * key[1] + 3)
            self._cache[key] = CubicSpline(src.x, src(src.x)[:, cols])
        return self._cache[key]

    def joint_pos(self, j: int, t: np.ndarray, deriv: int = 0) -> np.ndarray:
        return self._one(("j", j))(np.atleast_1d(t), deriv)

    def hoop_pos(self, k: int, t: np.ndarray, deriv: int = 0) -> np.ndarray:
        return self._one(("h", k))(np.atleast_1d(t), deriv)

    def ball_pos(self, t: np.ndarray, deriv: int = 0) -> np.ndarray:
        return self._ball_spl(np.atleast_1d(t), deriv)

    @property
    def ball_window(self) -> tuple[float, float]:
        """Master times between which the ball is in flight from the strings to the front wall."""
        return float(self.ball_t[0]), float(self.ball_t[-1])

    def truth(self) -> dict[str, float]:
        """The planted numbers the estimators are scored against, at contact."""
        s = self.state(np.array([self.tc]))
        tilt, lr = face_angles(s["R"][0][:, 2])
        v = self.ball_v0
        sp = float(np.linalg.norm(v))
        return {"hand_xyz": s["joints"][0, R_WRIST], "face_tilt_deg": tilt, "face_lr_deg": lr,
                "ball_speed": sp, "launch_elev_deg": float(np.degrees(np.arcsin(v[1] / sp))),
                "launch_dir_deg": float(np.degrees(np.arctan2(v[0], -v[2]))),
                "wrist_speed": float(np.linalg.norm(self.joint_pos(R_WRIST, self.tc, 1))),
                "head_speed": float(np.linalg.norm(np.mean(self._hoop_spl(self.tc, 1).reshape(4, 3), 0)))}


def make_swing(spec: SwingSpec = SwingSpec(), grid_s: float = 0.001) -> Swing:
    """Build the MOCK swing a spec describes."""
    tau0 = np.array([-1e-4, 0.0, 1e-4])
    v1 = float(np.linalg.norm((_local(tau0)["joints"][2, R_WRIST] - _local(tau0)["joints"][0, R_WRIST]) / 2e-4))
    scale = v1 / spec.wrist_speed
    at_c = _local(np.zeros(1))
    n = normal_from_angles(spec.face_tilt_deg, spec.face_lr_deg)
    shaft = _perp(np.array([np.cos(np.radians(12.0)), -np.sin(np.radians(12.0)), 0.25]), n)
    R_c = np.stack([shaft, np.cross(n, shaft), n], axis=1)
    R_grip = at_c["hand"][0].T @ R_c
    centre = at_c["grip"][0] + R_c @ np.array([HEAD_DIST_M, 0.0, 0.0])
    hip_y = 0.76 + float(spec.contact[1] - centre[1])
    shift = np.asarray(spec.contact, float) - centre
    shift[1] = 0.0
    sw = Swing(spec=spec, scale=scale, R_grip=R_grip, hip_y=hip_y, shift=shift)
    t = np.arange(spec.window[0], spec.window[1] + grid_s / 2, grid_s) + spec.t_contact
    s = sw.state(t)
    sw._joint_spl = CubicSpline(t, s["joints"].reshape(len(t), -1))
    sw._hoop_spl = CubicSpline(t, s["hoop"].reshape(len(t), -1))
    head_speed = float(np.linalg.norm(np.mean(sw._hoop_spl(spec.t_contact, 1).reshape(4, 3), 0)))
    v = ball_speed_from_racket(head_speed) * launch_direction(spec.launch_elev_deg, spec.launch_dir_deg)
    sw.ball_v0 = v.copy()
    p, dt, pts = np.asarray(spec.contact, float), 0.0005, []
    while p[2] > BALL_DIAMETER_M / 2 and len(pts) < 4000:
        pts.append(p)
        p, v = _rk4(p, v, dt)
    sw.ball_xyz = np.array(pts)
    sw.ball_t = spec.t_contact + dt * np.arange(len(pts))
    sw._ball_spl = CubicSpline(sw.ball_t, sw.ball_xyz)
    return sw


def capsules(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ends (n, K, 3), (n, K, 3) and radii (K,) of the body's capsules for joints (n, 33, 3)."""
    def pt(k: int) -> np.ndarray:
        if k == -1:
            return 0.5 * (joints[:, L_HIP] + joints[:, R_HIP])
        if k == -2:
            return 0.5 * (joints[:, L_SHOULDER] + joints[:, R_SHOULDER])
        return joints[:, k]

    A = np.stack([pt(a) for _, a, _, _ in CAPSULES], axis=1)
    B = np.stack([pt(b) for _, _, b, _ in CAPSULES], axis=1)
    return A, B, np.array([r for *_, r in CAPSULES])
