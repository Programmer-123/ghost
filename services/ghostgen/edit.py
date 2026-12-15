"""The edit: the smallest move, in the player's own spread, that makes a wanted change at contact. Owner: aryan.

For a base swing w0 and target features f*:

    minimise (w - w0)^T Sigma^-1 (w - w0)    subject to    f(w) = f*

Linear features (the hand's position at contact) have the closed form

    w = w0 + Sigma A^T (A Sigma A^T)^-1 (f* - f(w0))

Angles, speed and the rest go by Gauss-Newton. With J the features' slopes at the current w, each step is
the exact answer to the same problem with f made straight there:

    w <- w0 + Sigma J^T (J Sigma J^T)^-1 (f* - f(w) + J (w - w0))

This is Gauss-Newton in the model's latent space: write w = w0 + B z + D^(1/2) e, minimise |z|^2 + |e|^2,
and the step above is the least-norm (z, e) that meets the straightened targets. Only products with Sigma
are needed, never its inverse. When the rig puts every frame onto the player's bone lengths, f is measured
after that projection and J before it, so the steps are re-solved until the projected skeleton meets the
targets.

The gate, in two parts, both of which shrink the change instead of refusing it, and say so:

    own range    a changed feature may not leave the player's own 10th to 90th percentile (coach.hits), measured
                 on the ruler the ghost is reported on (own frames on the player's bones), or if the base is
                 already outside, may go no further out
    habit        the result's latent distance (factor.py) may not pass the 90% contour; if it would, the
                 change is cut back to the last point on the way that is still inside
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats

from ghostgen import MOCK, PREDICTED, SOURCE, body
from ghostgen import features as ft
from ghostgen.factor import Factor
from physics.skeleton import ARM, RACKET_THROAT, RACKET_TIP

MAX_ITERS = 16
ACCEPT = 10.0  # a solve counts as met within this many solver tolerances (0.5 mm, 0.05 degrees, 0.02 m/s)
STALL = 4  # stop when this many steps in a row have not improved the miss
HAND_SHIFT = "the base swing with the hitting arm shifted rigidly"


class EditError(ValueError):
    """The edit can't be made: the base swing can't be measured, or the change asked for is not understood."""


@dataclass
class Solution:
    w: np.ndarray
    values: np.ndarray  # the features reached
    targets: np.ndarray
    converged: bool
    iters: int
    P: np.ndarray  # the frames at w

    def miss(self, names: tuple[str, ...]) -> float:
        return _merit(self.targets - self.values, names)


def _merit(r: np.ndarray, names: tuple[str, ...]) -> float:
    """The largest miss, in units of each feature's own tolerance."""
    return float(np.max(np.abs(r) / np.array([ft.SOLVE_TOL[ft.UNIT[n]] for n in names]))) if len(names) else 0.0


def _look(rig: ft.Rig, w: np.ndarray, names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, ft.Context]:
    P = rig.frames(w)
    ctx = ft.context(P, rig.tau, rig.hand, rig.height_m)
    return P, ft.quick(P, ctx, rig.hand, names), ctx


def solve_linear(model: Factor, rig: ft.Rig, names: tuple[str, ...], targets: np.ndarray, w0: np.ndarray) -> Solution:
    """The closed form. Only for features that are linear in the weights, on a rig with free bones."""
    if rig.bones is not None or any(n not in ft.LINEAR_FEATURES for n in names):
        raise EditError("the closed form is only for the hand's position at contact, before bones are projected")
    P, vals, ctx = _look(rig, w0, names)
    a = ft.slopes(rig, P, ctx, names)
    sa = model.sigma_times(a.T)
    w = w0 + sa @ np.linalg.solve(a @ sa, np.asarray(targets, dtype=float) - vals)
    P, vals, _ = _look(rig, w, names)
    return Solution(w, vals, np.asarray(targets, dtype=float), True, 1, P)


def solve(model: Factor, rig: ft.Rig, names: tuple[str, ...], targets: np.ndarray, w0: np.ndarray,
          start: np.ndarray | None = None, max_iters: int = MAX_ITERS) -> Solution:
    """Gauss-Newton for min (w - w0)^T Sigma^-1 (w - w0) with the features of rig.frames(w) at the targets."""
    targets = np.asarray(targets, dtype=float)
    w = np.array(w0 if start is None else start, dtype=float)
    P, vals, ctx = _look(rig, w, names)
    best = (w, vals, P, _merit(targets - vals, names))
    done, stalled = 0, 0
    for done in range(1, max_iters + 1):
        r = targets - vals
        if _merit(r, names) <= 1.0:
            return Solution(w, vals, targets, True, done - 1, P)
        raw = P if rig.bones is None else rig.raw(w)
        j = ft.slopes(rig, raw, ctx, names)
        sj = model.sigma_times(j.T)
        try:
            lam = np.linalg.solve(j @ sj, r + j @ (w - w0))
        except np.linalg.LinAlgError as exc:
            raise EditError("these features can't be changed independently on this swing") from exc
        full = w0 + sj @ lam
        now = _merit(r, names)
        for part in (1.0, 0.5, 0.25, 0.1):
            trial = w + part * (full - w)
            try:
                p2, v2, c2 = _look(rig, trial, names)
            except ft.FeatureError:
                continue
            if _merit(targets - v2, names) < now or part == 0.1:
                break
        else:
            break
        w, P, vals, ctx = trial, p2, v2, c2
        stalled += 1
        if _merit(targets - vals, names) < best[3]:
            best, stalled = (w, vals, P, _merit(targets - vals, names)), 0
        elif stalled >= STALL:
            break  # going round in circles: body_numbers' choices (which foot point is the floor) flip at a kink
    w, vals, P, miss = best
    return Solution(w, vals, targets, miss <= ACCEPT, done, P)


# ---- the gate ---------------------------------------------------------------------------------------------

def habit_share(model: Factor, d2: float) -> float | None:
    """The share of the player's NEW swings the F distribution expects to sit nearer the middle of their habit
    than this. NOT CALIBRATED: on real swings far fewer new swings fall outside the contour than it says (P3)."""
    q, n = model.q, model.n
    if q == 0 or n - q < 1:
        return None
    return float(stats.f.cdf(d2 * n * (n - q) / (q * (n + 1) * (n - 1)), q, n - q))


def habit_step(model: Factor, w0: np.ndarray, w1: np.ndarray, limit: float) -> tuple[float, bool]:
    """(how far along the straight path from w0 to w1 the habit gate lets a swing go, 0..1; is w0 inside)."""
    if model.q == 0:
        return 1.0, True
    z0, z1 = model.latent(w0), model.latent(w1)
    g = np.linalg.inv(model.latent_cov())
    dz = z1 - z0
    a, b, c = float(dz @ g @ dz), 2.0 * float(z0 @ g @ dz), float(z0 @ g @ z0) - limit
    if a + b + c <= 0.0 and c <= 0.0:
        return 1.0, True
    if a <= 1e-300:
        return (1.0, c <= 0.0) if a + b + c <= c else (0.0, c <= 0.0)
    disc = b * b - 4.0 * a * c
    if c <= 0.0:  # the base is inside: stop where the path leaves
        return float(np.clip((-b + np.sqrt(max(disc, 0.0))) / (2.0 * a), 0.0, 1.0)), True
    if disc >= 0.0:  # the base is outside and the path goes through the inside
        far = (-b + np.sqrt(disc)) / (2.0 * a)
        if far >= 0.0:
            return float(np.clip(far, 0.0, 1.0)), False
    return float(np.clip(-b / (2.0 * a), 0.0, 1.0)), False  # never inside: the nearest approach


def own_range_room(value: float, change: float, own: tuple[float, float] | None) -> tuple[float, str | None]:
    """(the change the own-range rule allows, why it was cut or None). value: the feature on the base swing's own
    frames on the player's bones, the ruler the own range was measured with and the ghost is reported on. The
    result stays inside the range, or no further out than the base."""
    if own is None or change == 0.0:
        return change, None
    lo, hi = own
    here = f"the base swing reads {value:.4g} on its own frames on the player's bones"
    if change > 0:
        room = max(hi - value, 0.0)
        if change > room + 1e-12:
            return room, f"the player's own range is {lo:.4g} to {hi:.4g}; {here}"
        return change, None
    room = min(lo - value, 0.0)
    if change < room - 1e-12:
        return room, f"the player's own range is {lo:.4g} to {hi:.4g}; {here}"
    return change, None


# ---- a ghost -----------------------------------------------------------------------------------------------

@dataclass
class Ghost:
    swing: dict[str, Any]  # the swing file, as a dict
    w: np.ndarray
    asked: dict[str, float]
    allowed: dict[str, float]
    base: dict[str, float]  # the changed features on the base swing, once it is on the player's own bone lengths
    reached: dict[str, float]  # and on the ghost, by the solver's own ruler
    repo: dict[str, Any]  # measure.body.body_numbers on the ghost that was written
    base_all: dict[str, float]  # every body feature of the base swing on the player's bones, by the solver's ruler (NaN
    # for hand_speed_mps on a base swing filmed below about 81 fps, which has none: features.py)
    converged: bool
    gate: dict[str, Any] = field(default_factory=dict)
    bone_error_m: float = 0.0


def make_ghost(gm: Any, base: body.Prepared, swing: dict[str, Any], changes: dict[str, float]) -> Ghost:
    """A ghost of one base swing with these changes at contact (feature name -> change). gm: a GhostModel."""
    names = ft.check_names(list(changes))
    if not names:
        raise EditError("no change was asked for: give at least one, such as hand_vs_front_foot_m=+0.05")
    model: Factor = gm.factor
    rig = ft.Rig(gm.basis, base.tau, gm.torso_m, gm.hand, gm.height_m, base.P, base.w, gm.bones)
    try:  # the base the ghost is compared with is the base swing on the player's own bone lengths
        P0, f0, ctx0 = _look(rig, base.w, names)
    except ft.FeatureError as exc:
        raise EditError(f"the base swing {base.id} can't be measured at contact: {exc}") from exc
    if ctx0.speed_why and "hand_speed_mps" in names:  # a 4K60 swing: no hand speed to change (features.py)
        raise EditError(f"the base swing {base.id} has no hand speed to change ({ctx0.speed_why}); ask for "
                        "another change")
    asked = np.array([float(changes[n]) for n in names])
    allowed, notes = asked.copy(), []
    for i, n in enumerate(names):  # the own range is on this same ruler (model.own_features)
        allowed[i], why = own_range_room(float(f0[i]), float(asked[i]), gm.own_range.get(n))
        if why:
            notes.append(f"{n}: asked {asked[i]:+.4g}, allowed {allowed[i]:+.4g} ({why})")
    limit = gm.contour
    d2_base = float(model.distance2(base.w))
    def fine(w: np.ndarray) -> bool:  # inside the contour, or no further out than the base swing already is
        d = float(model.distance2(w))
        return d <= limit * (1 + 1e-9) or d <= d2_base * (1 + 1e-9)

    still = Solution(base.w, f0, f0, True, 0, P0)  # no change at all: always allowed
    share, sol = 1.0, solve(model, rig, names, f0 + allowed, base.w)
    for _ in range(4):
        if fine(sol.w) or share == 0.0:
            break
        step, _ = habit_step(model, base.w, sol.w, limit)
        cut = 0.0 if step <= 1e-6 else min(step, 1.0) * 0.97
        share *= cut
        sol = still if share == 0.0 else solve(model, rig, names, f0 + share * allowed, base.w,
                                               start=base.w + cut * (sol.w - base.w))
    if not fine(sol.w):
        share, sol = 0.0, still
    d2 = float(model.distance2(sol.w))
    if share < 1.0:
        notes.append(f"habit gate: the change was cut to {100 * share:.0f}% of what the own-range rule allowed, the "
                     "last point still inside the player's 90% contour" if d2_base <= limit else
                     f"habit gate: the base swing is itself outside the player's 90% contour, so the change was cut "
                     f"to {100 * share:.0f}%, the nearest the path comes to it")
    P = np.round(sol.P, 9)
    out = _swing_file(swing, base, P, gm)
    repo = ft.repo_numbers(P, base.tau, gm.hand, gm.height_m)
    every = ft.quick(P0, ft.context(P0, rig.tau, gm.hand, gm.height_m), gm.hand, ft.BODY_FEATURES)
    gate = {"own_range": {n: gm.own_range.get(n) for n in names}, "habit_d2_base": d2_base, "habit_d2": d2,
            "habit_contour": limit, "habit_level": gm.gate_level, "habit_share_base": habit_share(model, d2_base),
            "habit_share": habit_share(model, d2), "habit_share_calibrated": False,
            "inside": bool(d2 <= limit * (1 + 1e-6)),
            "further_out_than_base": bool(d2 > limit * (1 + 1e-6) and d2 > d2_base * 1.001),
            "cut": bool(share < 1.0 or not np.allclose(allowed, asked)), "notes": notes}
    out["metadata"].update({
        "changes": {n: {"asked": float(asked[i]), "allowed": float(share * allowed[i]),
                        "base": float(f0[i]), "ghost": float(sol.values[i])} for i, n in enumerate(names)},
        "gate": gate, "solver_converged": bool(sol.converged)})
    return Ghost(out, sol.w, dict(zip(names, asked.tolist())), dict(zip(names, (share * allowed).tolist())),
                 dict(zip(names, f0.tolist())), dict(zip(names, sol.values.tolist())), repo,
                 dict(zip(ft.BODY_FEATURES, every.tolist())), sol.converged, gate, body.bone_error_m(P, gm.bones))


def _swing_file(swing: dict[str, Any], base: body.Prepared, P: np.ndarray, gm: Any) -> dict[str, Any]:
    """The base swing's file, cut to the window, with the ghost's points in it (physics.skeleton.from_array's
    rules: a missing point is [0, 0, 0], a racket point is written only where the base frame has one). Every frame
    is marked "generated"; the base frame's visibility is not copied, because no camera saw the ghost."""
    frames = []
    for row, i in enumerate(base.index):
        old = swing["frames"][int(i)]
        new: dict[str, Any] = {"t": old["t"], "joints": np.nan_to_num(P[row, :33], nan=0.0).tolist()}
        for k, key in ((RACKET_TIP, "racketTip"), (RACKET_THROAT, "racketThroat")):
            if old.get(key) is not None:
                new[key] = P[row, k].tolist()
        # a generated frame was never seen: no visibility and no clip frame of its own. "baseClipFrame" says
        # which recorded frame of the base swing it was moved from.
        new["generated"] = True
        if "clipFrame" in old:
            new["baseClipFrame"] = copy.copy(old["clipFrame"])
        frames.append(new)
    meta = copy.deepcopy(swing.get("metadata") or {})
    meta.update({"label": MOCK if gm.mock else PREDICTED, "report_only": True, "source": SOURCE,
                 "base_hit": str(swing.get("id")), "hand": gm.hand, "t_hit_s": float(base.t_hit),
                 "synthetic": bool(gm.mock), "model": {"rank": int(gm.factor.q), "swings": int(gm.factor.n)},
                 "note": "a generated swing: the base swing moved the smallest distance, in the player's own "
                         "spread, that makes the change, with bones at the player's own lengths. Not a measurement."})
    return {"id": f"{swing.get('id')}-ghostgen", "fps": swing.get("fps"),
            "contactFrame": int(np.argmin(np.abs(base.tau))),
            "frames": frames, "metadata": meta}


def rigid_arm_shift(P: np.ndarray, hand: str, shift_m: np.ndarray) -> np.ndarray:
    """A baseline: the hitting arm below the shoulder (elbow, wrist, hand, racket) moved by one fixed vector."""
    out = P.copy()
    a = ARM[hand]
    for k in (a["el"], a["wr"], a["pinky"], a["index"], a["thumb"], RACKET_TIP, RACKET_THROAT):
        out[:, k] = P[:, k] + np.asarray(shift_m, dtype=float)
    return out
