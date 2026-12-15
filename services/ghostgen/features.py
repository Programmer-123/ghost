"""Contact features of a rebuilt skeleton, measured the hit table's way, with their slopes. Owner: aryan.

The ruler is the repo's own: measure.body.body_numbers, the code that fills the hit table's body columns.
repo_numbers() calls it on any skeleton, and every number this package reports for a ghost comes from it.

A solver needs more than a ruler: it needs each feature's slope against every weight, hundreds of times a
second. So the same formulas are written out here once more in a form that has slopes (quick() and
slopes()), with body_numbers' own choices (which frame is contact, which foot is the front one, which foot
point is the floor, the scale to metres, which frames the hand speed is fitted on) read once into a
Context by the repo's functions and then held still. A test checks quick() against body_numbers on every
feature; the solver re-reads the Context whenever the skeleton has moved, and the last word is always
repo_numbers().

    elbow_deg              the inside angle shoulder-elbow-wrist of the hitting arm at contact
    stance_deg             the feet line against the hand's direction of travel at contact, folded to 0..90
    hand_vs_front_foot_m   hitting wrist minus front ankle, towards the front wall (+z)
    hand_speed_mps         the slope of a straight line through the wrist near contact. Not measured on a base
                           swing's own frames below about 81 fps (a 4K60 swing), as body_numbers leaves it out
                           there: quick() gives NaN for it, the other features are measured as always, and a ghost
                           of such a swing is made without it (it can't be one of the changes)
    contact_height_m       hitting wrist above the lowest foot point
    hand_x_m, hand_y_m, hand_z_m   the hitting wrist at the moment of contact (between frames: a straight
                           line from the frame before to the frame after). Linear in the weights.

shoulder_turn_deg is not here: it needs the top of the backswing, which often lies before the window opens.

A Rig says which frames a weight vector is turned into: the model's own curve on an even 240-a-second
grid (canonical), or a base swing's own frames moved by the change in the curve (a ghost).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

from ghostgen import body
from ghostgen.basis import Basis, grid
from measure.body import ASSUMED_TORSO_M, CHAIN_PER_HEIGHT, DENSE_AFTER_S, DENSE_BEFORE_S, HAND_SPEED_LEFT_OUT
from measure.body import MIN_SPEED_FRAMES, Pose, body_numbers, hand_speed_half_s, hand_speed_left_out
from measure.hit_files import Y_UP
from physics.metrics import front_foot
from physics.skeleton import ARM, FEET, L_ANKLE, L_HIP, L_KNEE, L_SH, NOSE, N_POINTS, R_ANKLE, R_HIP, R_KNEE, R_SH
from physics.skeleton import up_vector

BODY_FEATURES = ("elbow_deg", "stance_deg", "hand_vs_front_foot_m", "hand_speed_mps", "contact_height_m")
LINEAR_FEATURES = ("hand_x_m", "hand_y_m", "hand_z_m")
FEATURES = BODY_FEATURES + LINEAR_FEATURES
UNIT = {"elbow_deg": "deg", "stance_deg": "deg", "hand_vs_front_foot_m": "m", "hand_speed_mps": "m/s",
        "contact_height_m": "m", "hand_x_m": "m", "hand_y_m": "m", "hand_z_m": "m"}
SOLVE_TOL = {"deg": 0.005, "m": 5e-5, "m/s": 0.002}  # how closely the solver meets a target
AXIS = {"hand_x_m": 0, "hand_y_m": 1, "hand_z_m": 2}
NOT_HERE = {"shoulder_turn_deg": "the shoulder turn is measured from the top of the backswing, which often lies "
                                 "before the model's window opens (0.40 s before contact)"}


class FeatureError(ValueError):
    """A contact feature can't be measured on this skeleton, or is not one this package can change."""


def check_names(names: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    for n in names:
        if n in NOT_HERE:
            raise FeatureError(f"{n} can't be changed here: {NOT_HERE[n]}. Choose from {', '.join(FEATURES)}")
        if n not in FEATURES:
            raise FeatureError(f"{n!r} is not a contact feature this package knows. Choose from {', '.join(FEATURES)}")
    if len(set(names)) != len(names):
        raise FeatureError("each feature can be named once only")
    return tuple(names)


@dataclass
class Rig:
    """Which frames a weight vector becomes."""

    basis: Basis
    tau: np.ndarray  # (frames,) seconds from contact
    torso_m: float  # metres per torso length
    hand: str = "R"
    height_m: float | None = None
    base_P: np.ndarray | None = None  # (frames, 35, 3) a base swing's own frames; None = the model's own curve
    w0: np.ndarray | None = None  # the base swing's weights
    bones: dict[tuple[int, int], float] | None = None  # set: every frame is put onto these bone lengths
    phi: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.tau = np.asarray(self.tau, dtype=float)
        self.phi = self.basis.phi(self.tau)

    def raw(self, w: np.ndarray) -> np.ndarray:
        """(frames, 35, 3) hip-centred, y up, metres, before any bone projection."""
        if self.base_P is None:
            return body.to_joints(body.rebuild(self.basis, w, self.tau, self.phi), self.torso_m)
        move = body.to_joints(body.rebuild(self.basis, np.asarray(w) - self.w0, self.tau, self.phi), self.torso_m)
        out = self.base_P.copy()
        joints = list(body.MODEL_JOINTS)
        out[:, joints] = self.base_P[:, joints] + move[:, joints]
        return body.carry(out, self.base_P, self.hand)

    def frames(self, w: np.ndarray) -> np.ndarray:
        P = self.raw(w)
        return P if self.bones is None else body.project_bones(P, self.bones, self.hand)


def canonical(basis: Basis, torso_m: float, hand: str = "R", height_m: float | None = None) -> Rig:
    """The model's own curve on an even 240-a-second grid over the window, contact on a frame."""
    return Rig(basis, grid(240.0, basis.tau_min, basis.tau_max), float(torso_m), hand, height_m)


# ---- the repo's ruler ------------------------------------------------------------------------------------

def repo_numbers(P: np.ndarray, tau: np.ndarray, hand: str, height_m: float | None) -> dict[str, Any]:
    """measure.body.body_numbers on these frames (file axes, y up), contact at tau = 0."""
    world = np.asarray(P, dtype=float)[:, :33] * Y_UP
    vis = np.isfinite(world).all(axis=2).astype(float)
    nums, _ = body_numbers(Pose(np.arange(len(tau)), np.asarray(tau, dtype=float), world, vis), 0.0, hand, height_m)
    return nums


def hand_at_contact(P: np.ndarray, tau: np.ndarray, hand: str) -> np.ndarray:
    """The hitting wrist at tau = 0: a straight line between the frames either side."""
    i0, i1, a = _bracket(tau)
    wr = ARM[hand]["wr"]
    return (1.0 - a) * P[i0, wr] + a * P[i1, wr]


def _bracket(tau: np.ndarray) -> tuple[int, int, float]:
    i1 = int(np.searchsorted(tau, 0.0))
    if i1 <= 0 or i1 >= len(tau):
        if len(tau) and abs(tau[min(max(i1, 0), len(tau) - 1)]) < 1e-9:
            i = min(max(i1, 0), len(tau) - 1)
            return i, i, 0.0
        raise FeatureError("contact is not inside the frames")
    i0 = i1 - 1
    return i0, i1, float(-tau[i0] / (tau[i1] - tau[i0]))


# ---- the choices body_numbers makes, read once -----------------------------------------------------------

@dataclass
class Context:
    ci: int  # the frame nearest contact
    k: float  # the scale body_numbers multiplies lengths by
    source: str  # "height" or "assumed"
    foot: int  # the front ankle
    low: int  # the foot point that is the floor at contact
    lo: int  # the frames the direction of travel is taken between
    hi: int
    sign: float  # the sign of the folded stance angle
    fit: np.ndarray  # the frames the hand speed is fitted on
    coef: np.ndarray  # their weights in the fitted slope
    i0: int  # the frames either side of contact, and the share of the way from i0 to i1
    i1: int
    a: float
    # Why the hand speed is not measured on these frames (below about 81 fps, body_numbers' own rule), else None.
    # Then fit and coef are empty and quick() gives NaN for hand_speed_mps.
    speed_why: str | None = None


def _chain_m(W: np.ndarray) -> float | None:
    """measure.body.chain_length_m without the loop over frames (a test checks the two agree)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        legs = np.nanmean(np.stack([np.linalg.norm(W[:, k] - W[:, a], axis=1) + np.linalg.norm(W[:, h] - W[:, k],
                axis=1)
                                    for a, k, h in ((L_ANKLE, L_KNEE, L_HIP), (R_ANKLE, R_KNEE, R_HIP))]), axis=0)
    hip, sh = (W[:, L_HIP] + W[:, R_HIP]) / 2, (W[:, L_SH] + W[:, R_SH]) / 2
    v = legs + np.linalg.norm(sh - hip, axis=1) + np.linalg.norm(W[:, NOSE] - sh, axis=1)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else None


def _scale(W: np.ndarray, height_m: float | None) -> tuple[float, str]:
    chain = _chain_m(W) if height_m is not None else None
    if height_m is not None and chain:
        return float(height_m) / (chain / CHAIN_PER_HEIGHT), "height"
    d = np.linalg.norm((W[:, L_SH] + W[:, R_SH]) / 2 - (W[:, L_HIP] + W[:, R_HIP]) / 2, axis=1)
    d = d[np.isfinite(d) & (d > 0)]
    if not d.size:
        raise FeatureError("the shoulders or the hips are never seen, so lengths can't be scaled")
    return ASSUMED_TORSO_M / float(np.median(d)), "assumed"


def _fold(deg: float) -> float:
    return (deg + 90.0) % 180.0 - 90.0


def _heading(v: np.ndarray) -> float:
    """atan2 of a file-axes vector in body_numbers' floor plane (its x is the file's minus x)."""
    return float(np.degrees(np.arctan2(v[2], -v[0])))


def context(P: np.ndarray, tau: np.ndarray, hand: str, height_m: float | None) -> Context:
    """Read body_numbers' own choices off this skeleton. Raises FeatureError when contact can't be measured."""
    tau = np.asarray(tau, dtype=float)
    W = np.full((len(P), N_POINTS, 3), np.nan)
    W[:, :33] = np.asarray(P, dtype=float)[:, :33] * Y_UP
    ci = int(np.argmin(np.abs(tau)))
    dense = tau[(tau >= -DENSE_BEFORE_S) & (tau <= DENSE_AFTER_S)]
    period = float(np.median(np.diff(dense))) if dense.size > 2 else float(np.median(np.diff(tau)))
    j = ARM[hand]
    need = [j["sh"], j["el"], j["wr"], L_HIP, R_HIP, L_SH, R_SH, L_ANKLE, R_ANKLE]
    if abs(tau[ci]) > 0.75 * period or not np.isfinite(W[ci, need]).all():
        raise FeatureError("the arm, the trunk or the ankles are not seen at contact, so its features can't be "
                           "measured")
    try:
        up = up_vector(W)
    except ValueError as exc:
        raise FeatureError(str(exc)) from exc
    if not np.allclose(up, [0.0, -1.0, 0.0]):
        raise FeatureError("the skeleton is not upright (y is not its vertical axis), so the features can't be "
                           "measured")
    k, source = _scale(W, height_m)
    foot = front_foot(W, hand, ci, up)
    feet = [f for f in FEET if np.isfinite(W[ci, f]).all()]
    low = min(feet, key=lambda f: float(W[ci, f] @ up))
    lo, hi = max(ci - 1, 0), min(ci + 1, len(tau) - 1)
    wr = W[:, j["wr"]]
    d = P[hi, j["wr"]] - P[lo, j["wr"]]
    f = P[ci, R_ANKLE] - P[ci, L_ANKLE]
    if not np.isfinite(d).all() or np.hypot(d[0], d[2]) < 1e-9 or np.hypot(f[0], f[2]) < 1e-9:
        raise FeatureError("the hand is not seen either side of contact, so the stance can't be measured")
    folded = _fold(_heading(f) - _heading(d))
    if hand_speed_left_out(period):  # below about 81 fps body_numbers leaves the hand speed out, and so does this
        i0, i1, a = _bracket(tau)
        return Context(ci, k, source, int(foot), int(low), lo, hi, 1.0 if folded >= 0 else -1.0,
                       np.array([], dtype=int), np.array([], dtype=float), i0, i1, a, HAND_SPEED_LEFT_OUT)
    half = hand_speed_half_s(period)  # body_numbers' own: 12.5 ms at 120 and 240 fps
    fit = np.flatnonzero(np.isfinite(wr).all(axis=1) & (np.abs(tau) <= half + 1e-9))
    tt = tau[fit]
    if fit.size < MIN_SPEED_FRAMES or np.ptp(tt) <= 0 or tt.min() > 0 or tt.max() < 0:
        raise FeatureError("too few frames around contact to measure the hand's speed")
    dev = tt - tt.mean()
    i0, i1, a = _bracket(tau)
    return Context(ci, k, source, int(foot), int(low), lo, hi, 1.0 if folded >= 0 else -1.0, fit,
                   dev / float(dev @ dev), i0, i1, a)


# ---- the same numbers, with slopes -----------------------------------------------------------------------

def quick(P: np.ndarray, ctx: Context, hand: str, names: tuple[str, ...] = FEATURES) -> np.ndarray:
    """The features of these frames (file axes) under a Context's choices, unrounded, in the order of names."""
    j = ARM[hand]
    at = P[ctx.ci]
    out = np.empty(len(names))
    for n, name in enumerate(names):
        if name == "elbow_deg":
            u, v = at[j["sh"]] - at[j["el"]], at[j["wr"]] - at[j["el"]]
            cos = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
            out[n] = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        elif name == "stance_deg":
            d = P[ctx.hi, j["wr"]] - P[ctx.lo, j["wr"]]
            out[n] = ctx.sign * _fold(_heading(at[R_ANKLE] - at[L_ANKLE]) - _heading(d))
        elif name == "hand_vs_front_foot_m":
            out[n] = ctx.k * (at[j["wr"], 2] - at[ctx.foot, 2])
        elif name == "hand_speed_mps":
            out[n] = np.nan if ctx.speed_why else ctx.k * np.linalg.norm(ctx.coef @ P[ctx.fit, j["wr"]])
        elif name == "contact_height_m":
            out[n] = ctx.k * (at[j["wr"], 1] - at[ctx.low, 1])
        else:
            out[n] = (1.0 - ctx.a) * P[ctx.i0, j["wr"], AXIS[name]] + ctx.a * P[ctx.i1, j["wr"], AXIS[name]]
    return out


def _turn(v: np.ndarray) -> np.ndarray:
    """The slope of _heading(v) in degrees against v (file axes)."""
    return np.degrees(np.array([v[2], 0.0, -v[0]]) / (v[0] * v[0] + v[2] * v[2]))


def joint_slopes(P: np.ndarray, ctx: Context, hand: str, name: str) -> list[tuple[int, int, np.ndarray]]:
    """One feature's slope against joint positions: (frame, joint, d feature / d position in file axes)."""
    j = ARM[hand]
    at = P[ctx.ci]
    ci = ctx.ci
    if name == "elbow_deg":
        u, v = at[j["sh"]] - at[j["el"]], at[j["wr"]] - at[j["el"]]
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        uh, vh = u / nu, v / nv
        cos = float(np.clip(uh @ vh, -1.0, 1.0))
        sin = max(float(np.sqrt(1.0 - cos * cos)), 1e-9)
        gu = -np.degrees((vh - cos * uh) / (nu * sin))
        gv = -np.degrees((uh - cos * vh) / (nv * sin))
        return [(ci, j["sh"], gu), (ci, j["wr"], gv), (ci, j["el"], -(gu + gv))]
    if name == "stance_deg":
        gf = ctx.sign * _turn(at[R_ANKLE] - at[L_ANKLE])
        gd = ctx.sign * _turn(P[ctx.hi, j["wr"]] - P[ctx.lo, j["wr"]])
        return [(ci, R_ANKLE, gf), (ci, L_ANKLE, -gf), (ctx.hi, j["wr"], -gd), (ctx.lo, j["wr"], gd)]
    if name == "hand_vs_front_foot_m":
        g = np.array([0.0, 0.0, ctx.k])
        return [(ci, j["wr"], g), (ci, ctx.foot, -g)]
    if name == "hand_speed_mps":
        if ctx.speed_why:
            raise FeatureError(f"hand_speed_mps can't be changed on this swing: {ctx.speed_why}")
        v = ctx.coef @ P[ctx.fit, j["wr"]]
        vh = v / max(float(np.linalg.norm(v)), 1e-12)
        return [(int(f), j["wr"], ctx.k * c * vh) for f, c in zip(ctx.fit, ctx.coef)]
    if name == "contact_height_m":
        g = np.array([0.0, ctx.k, 0.0])
        return [(ci, j["wr"], g), (ci, ctx.low, -g)]
    g = np.zeros(3)
    g[AXIS[name]] = 1.0
    return [(ctx.i0, j["wr"], (1.0 - ctx.a) * g), (ctx.i1, j["wr"], ctx.a * g)]


def slopes(rig: Rig, P: np.ndarray, ctx: Context, names: tuple[str, ...]) -> np.ndarray:
    """(features, weights): each feature's slope against every weight, on this rig, bones left free."""
    k = rig.basis.k
    out = np.zeros((len(names), body.N_PTS * 3 * k))
    for n, name in enumerate(names):
        for frame, joint, g in joint_slopes(P, ctx, rig.hand, name):
            point, sign = body.JOINT_POINT[joint]
            for c in range(3):
                if g[c] != 0.0:
                    lo = (point * 3 + c) * k
                    out[n, lo:lo + k] += (sign * rig.torso_m * g[c]) * rig.phi[frame]
    return out


def measure(rig: Rig, w: np.ndarray, names: tuple[str, ...] = BODY_FEATURES) -> np.ndarray:
    """The features of w on this rig (quick, unrounded)."""
    P = rig.frames(w)
    return quick(P, context(P, rig.tau, rig.hand, rig.height_m), rig.hand, names)
