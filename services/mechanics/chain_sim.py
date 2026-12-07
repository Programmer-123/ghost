"""A made-up forehand with known joint rotations, to check the kinetic chain against. All MOCK. Owner: aryan.

The body is a chain of rigid parts, each turned by one known angle that follows a smooth step in time:

    pelvis      turns about the vertical through the hip centre                    (yaw)
    thorax      leans forward a little and twists about the spine, on the pelvis   (lean, twist)
    upper arm   swings round and lifts at the shoulder, and rolls about itself     (adduction, elevation, rotation)
    forearm     opens at the elbow                                                 (elbow)

An angle that follows start + change x Phi((t - peak) / width), with Phi the normal curve's running total,
has a bell-shaped rate that peaks at `peak` and is change / (width sqrt(2 pi)) there. So every joint's
rate, and its peak time, is known exactly. Contact is t = 0.

The racket-side shoulder can also slide forward on the thorax (`slide_m`), as a real shoulder blade does.
The pass bars use the rigid chain (slide 0), where "what the pelvis and the thorax each carry" has one
answer. The slide is a stress test: it shows how far a moving shoulder blade pulls the split away.

Axes are a swing file's (measure/hit_files.py): metres, hip-centred, y up, +z towards the front wall and
away from a phone behind the player, so z is the camera's depth axis and the player's right is -x. A
left-hander is the mirror image (`mirror_swing`).

The nominal swing was set by hand to three targets (nothing in the git history shows when, relative to the
first run of the estimator): (1) the textbook order with the peaks of the five timed signals about 20 ms or more apart
(pelvis, thorax, upper arm, then the hand and the forearm), (2) peak rates of a club player's drive (pelvis
about 500, thorax about 800, upper arm about 1300, forearm about 1800 degrees a second), (3) a hand moving
at about 10 m/s at contact, a little after its own peak. `population` then varies every angle, time, width
and length, so some swings have two peaks only a few ms apart. Those are kept.

Truth comes from the planted angles: the pelvis and thorax turn rates are their formulas, and the joint
velocities are the positions differenced over 0.1 ms with a five-point rule, good to about 1e-10 m/s. None
of it touches the code being checked (mechanics/chain.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy.special import ndtr

from mechanics.labels import MOCK
from physics.skeleton import ARM, L_HIP, L_SH, R_HIP, R_SH

SQRT_2PI = math.sqrt(2.0 * math.pi)
STEP_S = 1e-4  # the five-point rule's step for exact velocities
FINE_S = 2.5e-4  # the grid the true peak times are found on, before a parabola refines them
SEARCH_S = (-0.350, 0.060)  # where a peak is looked for, seconds from contact (the same span chain.py uses)
PARTS = ("pelvis", "trunk", "rest", "upper_arm", "forearm")
SIGNALS = ("pelvis_turn", "thorax_turn", "upper_arm_speed", "forearm_speed", "hand_speed")
N_JOINTS = 33


@dataclass(frozen=True)
class Course:
    """One joint angle over time: start_deg + change_deg x Phi((t - peak_s) / width_s)."""

    start_deg: float
    change_deg: float
    peak_s: float
    width_s: float

    def angle(self, t: np.ndarray) -> np.ndarray:
        """The angle in radians at times t (seconds from contact)."""
        return np.radians(self.start_deg + self.change_deg * ndtr((np.asarray(t, float) - self.peak_s) / self.width_s))

    def rate(self, t: np.ndarray) -> np.ndarray:
        """Its rate in rad/s: a bell that peaks at peak_s."""
        z = (np.asarray(t, float) - self.peak_s) / self.width_s
        return np.radians(self.change_deg) / self.width_s * np.exp(-0.5 * z * z) / SQRT_2PI

    @property
    def peak_rate_dps(self) -> float:
        return self.change_deg / (self.width_s * SQRT_2PI)


@dataclass(frozen=True)
class ChainParams:
    """One made-up right-hander's forehand: body sizes in metres and each joint's course."""

    hip_width_m: float = 0.26
    shoulder_width_m: float = 0.36
    spine_m: float = 0.48
    upper_arm_m: float = 0.30
    forearm_m: float = 0.26
    yaw: Course = Course(-70.0, 70.0, -0.120, 0.055)  # pelvis about the vertical, + = anticlockwise from above
    lean: Course = Course(14.0, 6.0, -0.070, 0.060)  # thorax forward lean on the pelvis
    twist: Course = Course(-25.0, 40.0, -0.080, 0.042)  # thorax about the spine, on the pelvis
    adduction: Course = Course(-50.0, 90.0, -0.045, 0.038)  # upper arm round the shoulder, from behind to in front
    elevation: Course = Course(55.0, 10.0, -0.040, 0.050)  # upper arm up from hanging straight down
    rotation: Course = Course(20.0, -90.0, 0.000, 0.026)  # upper arm about itself: the forearm from up to forward
    elbow: Course = Course(100.0, 50.0, -0.015, 0.030)  # inside angle of the elbow, 180 = straight
    slide_m: float = 0.0  # how far the racket-side shoulder slides forward on the thorax, in all
    slide_peak_s: float = -0.065
    slide_width_s: float = 0.045


RIGID = ChainParams()


def _rot_y(a: np.ndarray) -> np.ndarray:
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, o, s], -1), np.stack([o, i, o], -1), np.stack([-s, o, c], -1)], -2)


def _rot_x(a: np.ndarray) -> np.ndarray:
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([i, o, o], -1), np.stack([o, c, -s], -1), np.stack([o, s, c], -1)], -2)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def chain_points(p: ChainParams, t: np.ndarray) -> dict[str, np.ndarray]:
    """Exact positions (len(t), 3) of the chain's points at times t, for a right-hander: the hips, the
    shoulders, and the racket arm's elbow and wrist."""
    t = np.atleast_1d(np.asarray(t, float))
    Rp = _rot_y(p.yaw.angle(t))
    Rt = Rp @ _rot_x(p.lean.angle(t)) @ _rot_y(p.twist.angle(t))
    n = len(t)

    def put(R: np.ndarray, local: np.ndarray) -> np.ndarray:
        return np.einsum("tij,tj->ti", R, np.broadcast_to(local, (n, 3)) if local.ndim == 1 else local)

    slide = p.slide_m * (ndtr((t - p.slide_peak_s) / p.slide_width_s) - 0.5)
    r_sh_local = np.stack([np.full(n, -p.shoulder_width_m / 2), np.full(n, p.spine_m), slide], axis=1)
    eps, chi, gam, elb = (c.angle(t) for c in (p.elevation, p.adduction, p.rotation, p.elbow))
    arm = np.stack([-np.sin(eps) * np.cos(chi), -np.cos(eps), np.sin(eps) * np.sin(chi)], axis=1)  # shoulder to elbow
    up = np.array([0.0, 1.0, 0.0])
    across = _unit(up - arm * arm[:, 1:2])  # square to the upper arm, as near "up" as it gets
    behind = np.cross(arm, across)
    bend = np.cos(gam)[:, None] * across + np.sin(gam)[:, None] * behind
    fore = -np.cos(elb)[:, None] * arm + np.sin(elb)[:, None] * bend  # elbow to wrist
    r_sh = put(Rt, r_sh_local)
    elbow = r_sh + p.upper_arm_m * put(Rt, arm)
    wrist = elbow + p.forearm_m * put(Rt, fore)
    return {
        "l_hip": put(Rp, np.array([p.hip_width_m / 2, 0.0, 0.0])),
        "r_hip": put(Rp, np.array([-p.hip_width_m / 2, 0.0, 0.0])),
        "l_sh": put(Rt, np.array([p.shoulder_width_m / 2, p.spine_m, 0.0])),
        "r_sh": r_sh, "elbow": elbow, "wrist": wrist,
        "fore_dir": put(Rt, fore), "head": put(Rt, np.array([0.0, p.spine_m + 0.20, 0.04])),
    }


def chain_velocities(p: ChainParams, t: np.ndarray) -> dict[str, np.ndarray]:
    """Exact velocities (m/s) of the chain's points at times t, by a five-point rule on the exact positions."""
    t = np.atleast_1d(np.asarray(t, float))
    h = STEP_S
    a, b, c, d = (chain_points(p, t + k * h) for k in (-2.0, -1.0, 1.0, 2.0))
    return {k: (a[k] - 8.0 * b[k] + 8.0 * c[k] - d[k]) / (12.0 * h)
            for k in ("l_hip", "r_hip", "l_sh", "r_sh", "elbow", "wrist")}


def true_rates(p: ChainParams, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(pelvis, thorax) angular velocity in rad/s at times t, (len(t), 3) each, from the planted angles."""
    t = np.atleast_1d(np.asarray(t, float))
    n = len(t)
    Rp = _rot_y(p.yaw.angle(t))
    y, x = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    w_pelvis = p.yaw.rate(t)[:, None] * y
    lean_axis = np.einsum("tij,j->ti", Rp, x)
    spine_axis = np.einsum("tij,j->ti", Rp @ _rot_x(p.lean.angle(t)), y)
    w_thorax = w_pelvis + p.lean.rate(t)[:, None] * lean_axis + p.twist.rate(t)[:, None] * spine_axis
    assert w_thorax.shape == (n, 3)
    return w_pelvis, w_thorax


def true_split(p: ChainParams, t_contact: float = 0.0) -> dict[str, Any]:
    """The hand's speed at contact and what each part contributes, from the planted rotations.

    Returns {"hand_speed_mps", "mps": {part: m/s}, "percent": {part: % of the hand's speed}, "direction",
    "lever_percent": {part: %}}. The lever view gives the pelvis and the trunk the whole lever from the hip
    centre to the wrist, and the arm what it does on top of the thorax."""
    tc = np.array([float(t_contact)])
    pos, vel = chain_points(p, tc), chain_velocities(p, tc)
    w_p, w_t = (w[0] for w in true_rates(p, tc))
    hip = (pos["l_hip"][0] + pos["r_hip"][0]) / 2
    v_hip = (vel["l_hip"][0] + vel["r_hip"][0]) / 2
    r_s, r_w = pos["r_sh"][0] - hip, pos["wrist"][0] - hip
    arm, fore = pos["elbow"][0] - pos["r_sh"][0], pos["wrist"][0] - pos["elbow"][0]
    v_s, v_e, v_w = (vel[k][0] - v_hip for k in ("r_sh", "elbow", "wrist"))
    speed = float(np.linalg.norm(v_w))
    u = v_w / speed
    rest = float((v_s - np.cross(w_t, r_s)) @ u)
    mps = {
        "pelvis": float(np.cross(w_p, r_s) @ u),
        "trunk": float(np.cross(w_t - w_p, r_s) @ u),
        "rest": rest,
        "upper_arm": float((v_e - v_s) @ u),
        "forearm": float((v_w - v_e) @ u),
    }
    lever = {
        "pelvis": float(np.cross(w_p, r_w) @ u),
        "trunk": float(np.cross(w_t - w_p, r_w) @ u),
        "rest": rest,
        "upper_arm": float((v_e - v_s - np.cross(w_t, arm)) @ u),
        "forearm": float((v_w - v_e - np.cross(w_t, fore)) @ u),
    }
    return {"hand_speed_mps": speed, "mps": mps, "percent": {k: 100.0 * v / speed for k, v in mps.items()},
            "lever_percent": {k: 100.0 * v / speed for k, v in lever.items()}, "direction": u}


def _peak(t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(time, value) of the largest sample, refined by the parabola through it and its two neighbours."""
    k = int(np.argmax(y))
    if 0 < k < len(y) - 1:
        y0, y1, y2 = y[k - 1], y[k], y[k + 1]
        den = y0 - 2.0 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
        return float(t[k] + off * (t[k + 1] - t[k])), float(y1 - 0.25 * (y0 - y2) * off)
    return float(t[k]), float(y[k])


def true_signals(p: ChainParams, t: np.ndarray) -> dict[str, np.ndarray]:
    """The five signals whose peaks are timed, exact, at times t: turn rates and angular speeds in rad/s
    (the turn rates signed, + = anticlockwise from above), the hand's speed in m/s."""
    pos, vel = chain_points(p, t), chain_velocities(p, t)
    w_p, w_t = true_rates(p, t)
    v_hip = (vel["l_hip"] + vel["r_hip"]) / 2

    def swing_speed(a: str, b: str) -> np.ndarray:
        r, v = pos[b] - pos[a], vel[b] - vel[a]
        return np.linalg.norm(np.cross(r, v), axis=1) / (r * r).sum(axis=1)

    return {"pelvis_turn": w_p[:, 1], "thorax_turn": w_t[:, 1], "upper_arm_speed": swing_speed("r_sh", "elbow"),
            "forearm_speed": swing_speed("elbow", "wrist"), "hand_speed": np.linalg.norm(vel["wrist"] - v_hip, axis=1)}


def true_peaks(p: ChainParams, search_s: tuple[float, float] = SEARCH_S) -> dict[str, dict[str, float]]:
    """{signal: {"t_s", "value"}}: when each signal peaks (seconds from contact) and how high, exactly."""
    t = np.arange(search_s[0], search_s[1] + FINE_S / 2, FINE_S)
    out = {}
    for name, y in true_signals(p, t).items():
        when, value = _peak(t, y)
        out[name] = {"t_s": when, "value": value}
    return out


def true_order(p: ChainParams) -> list[str]:
    """The signals in the order their true peaks come."""
    peaks = true_peaks(p)
    return sorted(SIGNALS, key=lambda s: peaks[s]["t_s"])


# ---- the made-up swing as a swing file -------------------------------------------------------------------

def frame_times(fps: float = 240.0, before_s: float = 0.600, after_s: float = 0.400, phase: float = 0.0) -> np.ndarray:
    """Evenly spaced frame times in seconds from contact, with a frame `phase` of a frame period after contact."""
    step = 1.0 / float(fps)
    first = -math.floor((before_s + phase * step) / step) * step + phase * step
    return np.arange(first, after_s + 1e-12, step)


def thinned(t: np.ndarray, t_contact_s: float = 0.0, follow_s: float = 0.400) -> np.ndarray:
    """The frame times a real hit file keeps (measure.body.pose_plan): every frame from 150 ms before
    contact to 100 ms after, and every 4th frame outside that."""
    from measure.body import pose_plan  # imported here: only this helper needs the measuring package

    return np.asarray(t, float)[pose_plan(np.asarray(t, float), t_contact_s, follow_s=follow_s)]


def joints_at(p: ChainParams, t: np.ndarray) -> np.ndarray:
    """(len(t), 33, 3) MediaPipe joints for a right-hander. Only the hips, the shoulders and the racket arm
    move by the chain; the head rides on the thorax, the free arm hangs from its shoulder and the legs stand
    still, so the file reads like any other swing file."""
    t = np.atleast_1d(np.asarray(t, float))
    pos = chain_points(p, t)
    J = np.zeros((len(t), N_JOINTS, 3))
    J[:, L_HIP], J[:, R_HIP], J[:, L_SH], J[:, R_SH] = pos["l_hip"], pos["r_hip"], pos["l_sh"], pos["r_sh"]
    arm, free = ARM["R"], ARM["L"]
    J[:, arm["el"]], J[:, arm["wr"]] = pos["elbow"], pos["wrist"]
    for key, reach in (("pinky", 0.08), ("index", 0.085), ("thumb", 0.06)):
        J[:, arm[key]] = pos["wrist"] + reach * pos["fore_dir"]
        J[:, free[key]] = pos["l_sh"] + np.array([0.0, -(0.57 + reach), 0.0])
    J[:, free["el"]] = pos["l_sh"] + np.array([0.0, -0.30, 0.0])
    J[:, free["wr"]] = pos["l_sh"] + np.array([0.0, -0.57, 0.0])
    for j in range(0, 11):
        J[:, j] = pos["head"] + np.array([0.012 * (j - 5), 0.0, 0.0])
    for side, x in ((0, 0.13), (1, -0.13)):  # left then right: knee, ankle, heel, toe
        J[:, 25 + side] = (x, -0.45, 0.02)
        J[:, 27 + side] = (x, -0.87, 0.0)
        J[:, 29 + side] = (x, -0.92, -0.06)
        J[:, 31 + side] = (x, -0.93, 0.12)
    return J


def add_noise(J: np.ndarray, rng: np.random.Generator, sigma_m: float = 0.005, depth_factor: float = 3.0,
              depth_axis: int = 2) -> np.ndarray:
    """J plus independent joint noise: sigma_m on each axis, depth_factor times that along the camera's depth axis."""
    scale = np.full(3, float(sigma_m))
    scale[depth_axis] *= float(depth_factor)
    return J + rng.normal(0.0, 1.0, J.shape) * scale


def swing_file(p: ChainParams, t: np.ndarray, *, t_contact_s: float = 0.0, joints: np.ndarray | None = None,
               swing_id: str = "mock-chain") -> dict[str, Any]:
    """The made-up swing as a Swing dict (lib/ghost/types.ts), frames at times t + t_contact_s on the file's clock.

    joints: (len(t), 33, 3) to use instead of the exact ones (noisy copies). The hips are centred frame by
    frame, as measure/hit_files.py does, so noise on the hips moves every joint the way it does in a real file."""
    t = np.asarray(t, float)
    J = joints_at(p, t) if joints is None else np.asarray(joints, float)
    J = J - ((J[:, L_HIP] + J[:, R_HIP]) / 2)[:, None, :]
    contact = int(np.argmin(np.abs(t)))
    frames = [{"t": float(t[i] + t_contact_s), "joints": J[i].tolist()} for i in range(len(t))]
    fps = 1.0 / float(np.median(np.diff(t)))
    return {"id": swing_id, "fps": round(fps, 4), "contactFrame": contact, "frames": frames,
            "metadata": {"hand": "R", "synthetic": True, "label": MOCK, "t_hit_s": float(t_contact_s),
                         "coordinateSystem": "hip-centred-y-up-metres",
                         "note": "MOCK: a made-up forehand with known joint rotations (mechanics/chain_sim.py)"}}


# ---- a left-hander: the mirror image ----------------------------------------------------------------------

LR_PAIRS = ((1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
            (23, 24), (25, 26), (27, 28), (29, 30), (31, 32))  # MediaPipe's left and right joints


def mirror_swing(swing: dict[str, Any]) -> dict[str, Any]:
    """A copy of a swing reflected left to right (x to -x, each left joint swapped with its right partner, the
    hand flipped): a right-hander's swing as a left-hander's. Written here so the check needs no other package.
    The input is not changed."""
    swap = list(range(N_JOINTS))
    for a, b in LR_PAIRS:
        swap[a], swap[b] = b, a
    meta = dict(swing.get("metadata") or {})
    hand = meta.get("hand", swing.get("hand"))
    meta["hand"] = {"R": "L", "L": "R"}.get(hand, hand)
    frames = []
    for frame in swing["frames"]:
        joints = frame["joints"]
        frames.append({**frame, "joints": [[-joints[swap[j]][0], joints[swap[j]][1], joints[swap[j]][2]]
                                           for j in range(N_JOINTS)]})
    return {**swing, "frames": frames, "metadata": meta}


# ---- many made-up swings ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Spread:
    """How much one made-up swing differs from the next (one standard deviation each)."""

    size: float = 0.04  # every length, as a share
    change: float = 0.12  # every angle change, as a share
    start_deg: float = 4.0  # every start angle
    peak_s: float = 0.006  # every peak time
    width: float = 0.10  # every width, as a share
    courses: tuple[str, ...] = field(default=("yaw", "lean", "twist", "adduction", "elevation", "rotation", "elbow"))


def population(seed: int, n: int, base: ChainParams = RIGID, spread: Spread = Spread()) -> list[ChainParams]:
    """n made-up swings drawn around `base` with a seeded generator: the same seed gives the same swings."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        sizes = {k: getattr(base, k) * (1.0 + spread.size * rng.normal())
                 for k in ("hip_width_m", "shoulder_width_m", "spine_m", "upper_arm_m", "forearm_m")}
        courses = {}
        for name in spread.courses:
            c: Course = getattr(base, name)
            courses[name] = Course(start_deg=c.start_deg + spread.start_deg * rng.normal(),
                                   change_deg=c.change_deg * (1.0 + spread.change * rng.normal()),
                                   peak_s=c.peak_s + spread.peak_s * rng.normal(),
                                   width_s=c.width_s * math.exp(spread.width * rng.normal()))
        out.append(replace(base, **sizes, **courses))
    return out


__all__ = ["PARTS", "RIGID", "SEARCH_S", "SIGNALS", "ChainParams", "Course", "Spread", "add_noise", "chain_points",
           "chain_velocities", "frame_times", "joints_at", "mirror_swing", "population", "swing_file", "thinned",
           "true_order",
           "true_peaks", "true_rates", "true_signals", "true_split"]
