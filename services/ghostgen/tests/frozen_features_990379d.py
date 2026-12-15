"""Frozen copies of the features.py code fix/handspeed-60-out changed, verbatim from main 990379d. Owner: aryan.

For the identity tests (after #152): at 120 and 240 fps context(), quick() and joint_slopes() must give exactly what
these give. They run among features.py's current names (its helpers are unchanged since 990379d), with measure/tests'
frozen copy of hand_speed_half_s. To run old code, swap these in with monkeypatch (test_features_speed60.py). Don't
edit them.
"""
# flake8: noqa  (verbatim copies)

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ghostgen import features as _features
from measure.tests import frozen_990379d as _measure

globals().update({k: v for k, v in vars(_features).items() if not k.startswith("__") and k not in ("annotations",)})
hand_speed_half_s = _measure.hand_speed_half_s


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
    half = hand_speed_half_s(period)  # body_numbers' own: 12.5 ms at 120 and 240 fps, 1.75 frames below 81 fps
    fit = np.flatnonzero(np.isfinite(wr).all(axis=1) & (np.abs(tau) <= half + 1e-9))
    tt = tau[fit]
    if fit.size < MIN_SPEED_FRAMES or np.ptp(tt) <= 0 or tt.min() > 0 or tt.max() < 0:
        raise FeatureError("too few frames around contact to measure the hand's speed")
    dev = tt - tt.mean()
    i0, i1, a = _bracket(tau)
    return Context(ci, k, source, int(foot), int(low), lo, hi, 1.0 if folded >= 0 else -1.0, fit,
                   dev / float(dev @ dev), i0, i1, a)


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
            out[n] = ctx.k * np.linalg.norm(ctx.coef @ P[ctx.fit, j["wr"]])
        elif name == "contact_height_m":
            out[n] = ctx.k * (at[j["wr"], 1] - at[ctx.low, 1])
        else:
            out[n] = (1.0 - ctx.a) * P[ctx.i0, j["wr"], AXIS[name]] + ctx.a * P[ctx.i1, j["wr"], AXIS[name]]
    return out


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
        v = ctx.coef @ P[ctx.fit, j["wr"]]
        vh = v / max(float(np.linalg.norm(v)), 1e-12)
        return [(int(f), j["wr"], ctx.k * c * vh) for f, c in zip(ctx.fit, ctx.coef)]
    if name == "contact_height_m":
        g = np.array([0.0, ctx.k, 0.0])
        return [(ci, j["wr"], g), (ci, ctx.low, -g)]
    g = np.zeros(3)
    g[AXIS[name]] = 1.0
    return [(ctx.i0, j["wr"], (1.0 - ctx.a) * g), (ctx.i1, j["wr"], ctx.a * g)]
