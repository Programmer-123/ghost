"""A real swing file turned into the chain's input vector, and the agreement with the learned model. Owner: aryan.

From a swing file (hip-centred joints, metres; mechanics.chain.chain_input reads it and finds contact):

- The six chain joints (both hips, both shoulders, the racket elbow and wrist) are smoothed by mechanics'
  local fit on a 2 ms grid around contact. A left-hander's swing is mirrored (x to -x, left and right swapped)
  and worked out as a right-hander's; the side sensitivities are then flipped back (G5 says that is exact).
- Six hinge angles are solved exactly from them (inverse kinematics, the reverse of chain.racket): the pelvis
  turn (the hip line about the vertical), the trunk turn (the shoulder line past the hip line), the shoulder's
  swing and raise (the upper arm's direction in the thorax), the shoulder's twist (the plane of the forearm) and
  the elbow's inside angle. The bones are the file's own at contact: hip centre to shoulder, upper arm, forearm.
  The forward kinematics then puts the shoulder, elbow and wrist back where the file has them (checked to 1e-9 m).
- Each hinge's rate is the angle's rate along the fitted joint velocities. Its peak is timed on the grid
  (mechanics.chain.peak_of). The bell's width is ASSUMED (the nominal swing's), and its height is set so that
  the bell gives the measured rate at contact exactly.
- What a camera skeleton does not hold is ASSUMED, from the nominal swing: the forearm's roll, the wrist's two
  angles and their rates, the racket (0.45 m past the wrist), and the face, which is set so that the ball
  leaves along the hit's MEASURED launch when a session has one, else along an ASSUMED straight drive (8 deg up,
  straight, from physics.ball's drive spot).

So every sensitivity on a real swing is PREDICTED: the repo's physics, evaluated at a state that is part
measured, part ASSUMED. The input sd is fusion's for the elbow angle and the trunk turn when fusion runs on the
swing (its Laplace sd at contact), and the ASSUMED camera-only sd (sim.ASSUMED_SD) everywhere else.

Agreement (spec step 4): for the coach's candidate fixes that move one hinge (bend or straighten the elbow, turn
the shoulders more or less, close or open the face), physics' change in wall height and side is the Jacobian
times the change; the learned model's is its prediction after minus before for the same hit. Sign agreement and
the ratio are reported, with "N of M swings compared". Neither is called right.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from gradphys import chain, sens, sim
from gradphys.chain import World
from gradphys.errors import SwingStateError
from physics.ball import DEFAULT_CONTACT

OBSERVED = ("pelvis", "trunk", "shoulder_swing", "shoulder_raise", "shoulder_twist", "elbow")
DRIVE_ELEV_DEG, DRIVE_AZ_DEG = 8.0, 0.0  # ASSUMED straight drive when no measured launch exists
FIX_SIZE = {"elbow_deg": 5.0, "shoulder_turn_deg": 5.0, "forearm_roll_deg": 5.0}  # ASSUMED size of one fix, deg
# forearm_roll_deg to the face: the repo's own ASSUMED face model (physics/wrist_face.py FACE_PER_ROLL_DEG, with
# coach/rules_fix.py ROLL_CLOSES = +1: more roll closes the face, so it lowers face.open).
FIX_FACE_PER_ROLL = 0.3
WALL_OUTCOMES = ("wall_y_m", "wall_x_m")
EPS_S = 1e-6  # the time step for a hinge angle's rate along the fitted velocities
# A printed warning only (added after the first full run): contact sits on the far tail of a hinge's rate bell when
# the bell's height is more than 10 times the rate at contact, |peak| > 1.8 widths. The bell's height means little.
TAIL_STRETCH = 10.0


def _wrap(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def _azimuth(d: np.ndarray) -> np.ndarray:
    """Turn about +y (deg) that takes +x onto the line d, seen as chain.yaw turns it."""
    return np.degrees(np.arctan2(-d[..., 2], d[..., 0]))


def ik(P: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(angles (..., 6) in OBSERVED's order, bones) from the six chain joints P (..., 6, 3) in the order left hip,
    right hip, left shoulder, right shoulder, elbow, wrist, of a right-hander in a y-up frame."""
    lh, rh, ls, rs, el, wr = (P[..., i, :] for i in range(6))
    hip = 0.5 * (lh + rh)
    pelvis = _azimuth(rh - lh)
    trunk = _wrap(_azimuth(rs - ls) - pelvis)
    R_t = chain.yaw(np.radians(pelvis + trunk))
    Rt_T = np.swapaxes(R_t, -1, -2)
    up_arm = el - rs
    L_u = np.sqrt((up_arm * up_arm).sum(-1))
    u = np.einsum("...ij,...j->...i", Rt_T, up_arm / L_u[..., None])
    raise_ = np.degrees(np.arccos(np.clip(-u[..., 1], -1.0, 1.0)))
    swing = np.degrees(np.arctan2(-u[..., 2], u[..., 0]))
    fore = wr - el
    L_f = np.sqrt((fore * fore).sum(-1))
    R_s = chain.rotation(np.array([0.0, 1.0, 0.0]), np.radians(swing))
    R_r = chain.rotation(np.array([0.0, 0.0, 1.0]), np.radians(raise_))
    R_arm = R_t @ R_s @ R_r
    f = np.einsum("...ji,...j->...i", R_arm, fore / L_f[..., None])
    twist = np.degrees(np.arctan2(-f[..., 0], -f[..., 2]))
    cos_e = ((rs - el) * (wr - el)).sum(-1) / (L_u * L_f)
    elbow = np.degrees(np.arccos(np.clip(cos_e, -1.0, 1.0)))
    offset = np.einsum("...ij,...j->...i", Rt_T, rs - hip)
    angles = np.stack([pelvis, trunk, swing, raise_, twist, elbow], axis=-1)
    return angles, {"shoulder_offset": offset, "upper_arm": L_u, "forearm": L_f, "hip": hip}


def _up_frame(up: np.ndarray) -> np.ndarray:
    """A proper rotation taking the file's up vector onto +y."""
    u = np.asarray(up, float) / np.linalg.norm(up)
    y = np.array([0.0, 1.0, 0.0])
    c = float(u @ y)
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-12:
        return np.diag([-1.0, -1.0, 1.0])  # half a turn about z
    axis = np.cross(u, y)
    return chain.rotation(axis / np.linalg.norm(axis), np.arccos(c))


@dataclass(frozen=True)
class RealState:
    """One real swing as the chain's world and input vector, with what was measured and what was ASSUMED."""

    world: World
    x: np.ndarray
    sd: np.ndarray
    sd_source: dict[str, str]
    hand: str
    contact_from: str
    peaks_at_edge: tuple[str, ...]
    ik_error_m: float
    launch_from: str
    mock: bool
    notes: tuple[str, ...] = field(default=())
    # (hinge, bell height / rate at contact = cosh^2(peak / width)) where contact sits far out on the bell's tail.
    tails: tuple[tuple[str, float], ...] = field(default=())
    # the inputs that rest wholly on ASSUMED state (added after the review): tagged where they are printed
    assumed: tuple[str, ...] = field(default=())


def swing_state(swing: dict[str, Any], hand: str | None = None, launch: tuple[float, float] | None = None,
                contact: tuple[float, float, float] | None = None, fusion_sd: dict[str, float] | None = None
                ) -> RealState:
    """The chain's world and input vector for one swing file. launch: the hit's MEASURED (elevation, direction)
    in degrees, court azimuth, or None for the ASSUMED straight drive. contact: the hit's court contact point."""
    from mechanics.chain import DEFAULT as CH, chain_input, peak_of, search_grid
    from mechanics.errors import MechanicsError
    from mechanics.localfit import LocalFitError, local_fit

    try:
        inp = chain_input(swing, hand)
    except MechanicsError as exc:
        raise SwingStateError(str(exc)) from exc
    C = inp.C.copy()
    up = np.asarray(inp.up, float)
    if inp.hand == "L":
        C = C[:, [1, 0, 3, 2, 4, 5]]
        C[..., 0] *= -1.0
        up = up * np.array([-1.0, 1.0, 1.0])
    C = np.einsum("ij,...j->...i", _up_frame(up), C)
    try:
        at, ci = search_grid(inp.t, inp.t_contact, CH)
        fit = local_fit(inp.t, at, CH.half_window_s)
    except (LocalFitError, MechanicsError) as exc:
        raise SwingStateError(f"the frames can't carry the fit around contact: {exc}") from exc
    Xp, V = fit.value(C, axis=-3), fit.rate(C, axis=-3)  # (G, 6, 3)
    angles, bones = ik(Xp)
    a_plus, _ = ik(Xp + EPS_S * V)
    a_minus, _ = ik(Xp - EPS_S * V)
    rates = _wrap(a_plus - a_minus) / (2.0 * EPS_S)  # deg/s, (G, 6)
    nominal_world, x_nom = sim.main_world()
    J = nominal_world.J
    names = [j.name for j in nominal_world.joints]
    x = x_nom.copy()
    edge: list[str] = []
    tails: list[tuple[str, float]] = []
    for k, name in enumerate(OBSERVED):
        j = names.index(name)
        series = rates[:, k]
        sense = float(np.sign(series[int(np.argmax(np.abs(series)))]) or 1.0)
        when, _, at_edge = peak_of(at, sense * series)
        peak_ms = 1000.0 * (float(when) - float(at[ci]))
        width = x_nom[3 * J + j]
        x[j] = angles[ci, k]
        x[2 * J + j] = peak_ms
        if not abs(peak_ms / width) <= chain.MAX_PEAK_WIDTHS:  # cosh would overflow (added after the review)
            raise SwingStateError(f"the {name} rate peak is {abs(peak_ms / width):.0f} widths from contact (the "
                                  f"limit is {chain.MAX_PEAK_WIDTHS:g}): this swing can't be reported")
        x[J + j] = float(series[ci]) * np.cosh(peak_ms / width) ** 2
        if bool(at_edge):
            edge.append(name)
        stretch = float(np.cosh(peak_ms / width) ** 2)
        if stretch > TAIL_STRETCH:
            tails.append((name, stretch))
    off = bones["shoulder_offset"][ci]
    joints = list(nominal_world.joints)
    joints[names.index("shoulder_swing")] = replace(joints[names.index("shoulder_swing")],
                                                    offset=tuple(float(v) for v in off))
    joints[names.index("elbow")] = replace(joints[names.index("elbow")],
                                           offset=(0.0, -float(bones["upper_arm"][ci]), 0.0))
    joints[names.index("wrist_cock")] = replace(joints[names.index("wrist_cock")],
                                                offset=(0.0, -float(bones["forearm"][ci]), 0.0))
    raw = World(name=f"swing {swing.get('id')}", joints=tuple(joints), head=nominal_world.head)
    # The inverse kinematics put back: forward kinematics from the hip centre, no turn, must give the joints.
    probe = replace(raw, anchor=tuple(float(v) for v in bones["hip"][ci]))
    rk = chain.racket(probe, x[None], aim=False)
    got = rk.origins[0][[names.index("shoulder_swing"), names.index("elbow"), names.index("wrist_cock")]]
    ik_error = float(np.max(np.abs(got - Xp[ci, 3:6])))
    elev, az = launch if launch is not None else (DRIVE_ELEV_DEG, DRIVE_AZ_DEG)
    if inp.hand == "L":
        az = -az
    where = contact if contact is not None else DEFAULT_CONTACT
    if inp.hand == "L":
        where = (6.40 - where[0], where[1], where[2])
    world = chain.calibrate(raw, x, elev, az, where)
    out = chain.outputs(world, x[None])[0]
    if not np.all(np.isfinite(out)):
        raise SwingStateError("the aimed swing's ball never reaches the front wall: this swing can't be reported")
    sd = sim.assumed_sd(world, x)
    source = {nm: "ASSUMED" for nm in world.names()}
    for name, key in (("elbow", "elbow_angle_deg"), ("trunk", "shoulder_past_hip_deg")):
        if fusion_sd and np.isfinite(fusion_sd.get(key, np.nan)):
            sd[names.index(name)] = float(fusion_sd[key])
            source[f"angle.{name}"] = "PREDICTED (fusion's sd at contact)"
    notes = ["the forearm roll, both wrist angles, the racket and the face are ASSUMED (nominal swing)",
             "every bell width is ASSUMED (the nominal swing's), so each cm per ms of peak time is set by it",
             "every speed is relative to the hips: how the whole body travels is not in the file"]
    return RealState(world=world, x=x, sd=sd, sd_source=source, hand=inp.hand, contact_from=inp.contact_from,
                     peaks_at_edge=tuple(edge), ik_error_m=ik_error, tails=tuple(tails),
                     assumed=assumed_state_inputs(world),
                     launch_from="MEASURED launch of the hit" if launch is not None else
                     f"ASSUMED straight drive ({DRIVE_ELEV_DEG:g} deg up, straight)", mock=inp.mock, notes=tuple(notes))


ASSUMED_JOINTS = ("forearm_roll", "wrist_cock", "wrist_bend")  # no camera hinge stands for these


def assumed_state_inputs(world: World) -> tuple[str, ...]:
    """The inputs of a real swing that rest wholly on ASSUMED state: every input of the forearm roll and both
    wrist hinges, the two face angles (the racket and its face are the nominal swing's) and every bell width."""
    names = world.names()
    out = [nm for nm in names if nm.split(".", 1)[1] in ASSUMED_JOINTS or nm.startswith(("face.", "width."))]
    return tuple(out)


def fusion_sd(swing: dict[str, Any], t_contact: float, hand: str) -> tuple[dict[str, float] | None, str]:
    """({read-off: sd at contact}, why) from fusion run on the camera alone, or (None, why) when it can't run."""
    try:
        from fusion.config import FusionError
        from fusion.core import fuse
        from fusion.io import load_swing_json

        arrays = load_swing_json(swing)
        result = fuse(arrays.times, arrays.joints, arrays.visibility, hand=hand, label="MEASURED")
        ro = result.read_off(float(t_contact))
        return {k: float(v[1]) for k, v in ro.items() if np.ndim(v[0]) == 0}, "fusion ran on the camera alone"
    except (FusionError, ValueError, ArithmeticError, IndexError, KeyError, np.linalg.LinAlgError) as exc:
        return None, f"fusion could not run ({exc}); the ASSUMED camera-only sd is used"


# ---- agreement with the learned model ----------------------------------------------------------------------------

def physics_fix_change(world: World, x: np.ndarray, column: str, delta: float,
                       J: np.ndarray | None = None) -> np.ndarray:
    """(2,) physics' change in (wall height, wall side as the hit table's wall_x_m, from the forehand wall) for
    one fix: the Jacobian times the change. elbow_deg moves angle.elbow; shoulder_turn_deg turns the trunk further
    the way it turns at contact (the hips held); forearm_roll_deg moves face.open by -0.3 deg per deg (the repo's
    ASSUMED face model). The world is a right-hander's (a left-hander's swing is mirrored before it gets here),
    so the forehand wall is the right wall and wall_x_m moves by minus the court x."""
    if J is None:
        _, J = sens.jacobian(world, x)
    if column == "elbow_deg":
        d = J[:, world.index("angle.elbow")] * delta
    elif column == "shoulder_turn_deg":
        k = world.index("angle.trunk")
        sense = float(np.sign(x[world.J + k]) or 1.0)
        d = J[:, k] * sense * delta
    elif column == "forearm_roll_deg":
        d = J[:, world.index("face.open")] * (-FIX_FACE_PER_ROLL * delta)
    else:
        raise SwingStateError(f"no hinge stands for {column}")
    return np.array([d[0], -d[1]])


def learned_fix_change(predict, row_features: np.ndarray, features: tuple[str, ...], column: str, delta: float
                       ) -> np.ndarray | None:
    """(2,) the learned model's change in (wall_y_m, wall_x_m) for one hit when `column` moves by delta, or None
    when the model does not read that column. predict(X (m, features)) -> (m, 2)."""
    if column not in features:
        return None
    x0 = np.asarray(row_features, float)[None]
    x1 = x0.copy()
    x1[0, features.index(column)] += delta
    both = predict(np.vstack([x0, x1]))
    return both[1] - both[0]


def agreement(pairs: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """Sign agreement and ratio (physics / learned) over (physics change, learned change) pairs, per outcome."""
    out: dict[str, Any] = {}
    for o, name in enumerate(WALL_OUTCOMES):
        p = np.array([a[o] for a, _ in pairs], float)
        q = np.array([b[o] for _, b in pairs], float)
        ok = np.isfinite(p) & np.isfinite(q) & (p != 0) & (q != 0)
        same = int(np.sum(np.sign(p[ok]) == np.sign(q[ok])))
        ratio = p[ok] / q[ok]
        out[name] = {"sign_agree": same, "of": int(ok.sum()),
                     "median_ratio": float(np.median(ratio)) if ok.any() else None,
                     "ratio_p10_p90": [float(np.percentile(ratio, 10)), float(np.percentile(ratio, 90))]
                     if ok.any() else None}
    return out


__all__ = ["DRIVE_AZ_DEG", "DRIVE_ELEV_DEG", "FIX_FACE_PER_ROLL", "FIX_SIZE", "OBSERVED", "RealState", "agreement",
           "fusion_sd", "ik", "learned_fix_change", "physics_fix_change", "swing_state"]
