"""Joint angles over time, then the racket at contact, the launch and the wall point: one pure function. Owner: aryan.

A world is a serial chain of hinges from the hip centre out to the racket, the impact's two numbers (e, k)
and where the body stands on the court. A swing is one input vector x. For J hinges it holds, in order:

    angle.<j>   the hinge's angle at contact, degrees                      J numbers
    rate.<j>    the hinge's peak angular rate, deg/s                       J numbers
    peak.<j>    when that rate peaks, ms from contact (negative = before)  J numbers
    width.<j>   how wide the peak is, ms                                   J numbers
    face.open   the racket face tilted up (open) on top of the chain, deg
    face.side   the face turned towards the forehand wall on top of the chain, deg (the right wall for a
                right-hander, the left wall in a mirrored world)

Each hinge's angle over time is theta(t) = angle + rate * width * (tanh((t - peak) / width) - tanh(-peak / width)),
so its rate is rate * sech^2((t - peak) / width): a bell that peaks at `peak`. At contact (t = 0) the hinge sits
at `angle` and turns at rate * sech^2(peak / width). Only those two numbers reach the racket, so a later or
earlier peak changes the racket's speed at contact through the second one.

Forward kinematics with fixed bone lengths: R_0 = the body's turn on the court, then for each hinge
p_j = p_{j-1} + R_{j-1} offset_j and R_j = R_{j-1} Rot(axis_j, angle_j - zero_j). The string centre is
p_head = p_J + R_J head and, for hinges turning at w_j (rad/s) about their world axes a_j = R_j axis_j,

    v_head = sum_j w_j a_j x (p_head - p_j)                 (the chain's exact velocity, not a difference)

The face normal is R_J normal (the grip), or a fixed direction on the court in a "gimbal" world, then tilted up
by face.open and turned by face.side. The impact is racket.ball.strike with the repo's restitution
(physics.ball: 1 + e = 1.3077 for a square hit), the flight coach.rules_fix.fly_to_front_wall. Both are the
complex-safe copies in gradphys/cx.py. Everything is relative to the hips: how the whole body travels is
not in the model (ASSUMED still at contact), as in mechanics/chain.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from gradphys import cx
from gradphys.errors import SwingStateError
from physics.ball import COURT_WIDTH_M, DEFAULT_CONTACT

KINDS = ("angle", "rate", "peak", "width")
UNITS = {"angle": "deg", "rate": "deg/s", "peak": "ms", "width": "ms", "face": "deg"}
OUTPUTS = ("wall_height_m", "wall_side_m", "ball_speed_mps")
OUTPUT_UNITS = {"wall_height_m": "cm", "wall_side_m": "cm", "ball_speed_mps": "m/s"}
MIRROR = np.diag([-1.0, 1.0, 1.0])  # x to -x: a right-hander's world seen in a mirror is a left-hander's


@dataclass(frozen=True)
class Joint:
    """One hinge. axis and offset are in the frame of the link before it; the hinge turns by angle - zero."""

    name: str
    axis: tuple[float, float, float]
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    zero: float = 0.0


@dataclass(frozen=True)
class World:
    """Everything that is fixed for every swing in one world. base and anchor put the hips on the court."""

    name: str
    joints: tuple[Joint, ...]
    head: tuple[float, float, float]  # string centre from the last hinge, in the last link's frame (m)
    normal: tuple[float, float, float] = (0.0, 0.0, -1.0)  # the face normal in the last link's frame (the grip)
    base: tuple[tuple[float, float, float], ...] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    anchor: tuple[float, float, float] = (0.0, 0.0, 0.0)  # court xyz of the hip centre
    e: float = cx.E_APPARENT
    k: float = cx.K_TANGENT
    face: str = "hand"  # "hand": the face turns with the chain; "gimbal": it points along gimbal_normal
    gimbal_normal: tuple[float, float, float] = (0.0, 0.0, -1.0)
    v_in: tuple[float, float, float] = (0.0, 0.0, 0.0)  # ASSUMED: the ball at rest at contact (physics.ball's default)
    contact: str = "hand"  # "hand": the ball is met at the string centre; "fixed": always at fixed_contact
    fixed_contact: tuple[float, float, float] = DEFAULT_CONTACT
    side_sign: float = 1.0  # +1: face.side turns the face towards the right wall (+x); -1 in a mirrored world
    notes: tuple[str, ...] = field(default=(), compare=False)

    @property
    def J(self) -> int:
        return len(self.joints)

    @property
    def n_inputs(self) -> int:
        return 4 * self.J + 2

    def names(self) -> list[str]:
        """The input vector's names, in order."""
        out = [f"{kind}.{j.name}" for kind in KINDS for j in self.joints]
        return out + ["face.open", "face.side"]

    def units(self) -> list[str]:
        return [UNITS[n.split(".")[0]] for n in self.names()]

    def index(self, name: str) -> int:
        try:
            return self.names().index(name)
        except ValueError as exc:
            raise SwingStateError(f"{name!r} is not an input of world {self.name}: its inputs are "
                                  f"{', '.join(self.names())}") from exc


def rotation(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """(..., 3, 3) turns by `angle` (radians, real or complex, shape (...)) about a fixed unit axis (3,)."""
    a = np.asarray(axis, dtype=float)
    a = a / np.sqrt(a @ a)
    c, s = np.cos(angle)[..., None, None], np.sin(angle)[..., None, None]
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return c * np.eye(3) + (1.0 - c) * np.outer(a, a) + s * K


def _mv(R: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...j->...i", R, v)


# Refusals added after the review. They apply where a derivative is taken (complex input): there a peak more
# than MAX_PEAK_WIDTHS widths from contact (cosh overflows, so the complex step would return NaN silently) or a
# face normal pointing away from the front wall (the face aim's arctan would mirror it) raises SwingStateError.
# A real-valued flight (a Monte Carlo draw, a difference step) behaves exactly as before and is only counted, so
# no registered value can move. REACH records how close a run came; validate's A3 row prints it.
MAX_PEAK_WIDTHS = 300.0
REACH: dict[str, float] = {}


def reach_reset() -> None:
    REACH.update(peak_widths=0.0, normal_z=-np.inf, past_peak_limit=0, past_normal_limit=0)


reach_reset()


def rates_at_contact(X: np.ndarray, J: int) -> np.ndarray:
    """(m, J) each hinge's rate at contact, deg/s: rate * sech^2(peak / width). SwingStateError when a peak is
    more than MAX_PEAK_WIDTHS widths from contact, where cosh overflows (never a silent NaN)."""
    rate, peak, width = X[:, J:2 * J], X[:, 2 * J:3 * J], X[:, 3 * J:4 * J]
    ratio = peak / width
    far = np.max(np.abs(ratio.real), axis=1) if ratio.size else np.zeros(len(X))
    if np.iscomplexobj(X):
        worst = float(np.max(far)) if far.size else 0.0
        REACH["peak_widths"] = max(REACH["peak_widths"], worst)
        if not worst <= MAX_PEAK_WIDTHS:
            raise SwingStateError(f"a hinge's rate peak is {worst:.0f} widths from contact (the limit is "
                                  f"{MAX_PEAK_WIDTHS:g}): its derivative can't be taken there, so this swing is "
                                  "refused")
    else:
        REACH["past_peak_limit"] += int(np.sum(~(far <= MAX_PEAK_WIDTHS)))
    with np.errstate(over="ignore"):  # a real flight only: cosh overflows and the rate at contact is 0, as before
        return rate / np.cosh(ratio) ** 2


def angle_at(x: np.ndarray, J: int, t_ms: np.ndarray) -> np.ndarray:
    """(T, J) the hinges' angles (deg) at times t_ms for one swing x: the profile in the module docstring."""
    ang, rate, peak, width = (x[i * J:(i + 1) * J] for i in range(4))
    t = np.asarray(t_ms, float)[:, None]
    return ang + rate * width / 1000.0 * (np.tanh((t - peak) / width) - np.tanh(-peak / width))


@dataclass(frozen=True)
class Racket:
    """The racket at contact for m swings: string centre, its velocity, the face normal, hinge origins."""

    head: np.ndarray  # (m, 3) court xyz
    v_head: np.ndarray  # (m, 3) m/s
    normal: np.ndarray  # (m, 3) unit face normal after face.open and face.side
    origins: np.ndarray  # (m, J, 3)
    axes: np.ndarray  # (m, J, 3)


def racket(world: World, X: np.ndarray, aim: bool = True) -> Racket:
    """Forward kinematics at contact for inputs X (m, n), real or complex. aim=False skips the face angles (the
    normal is the grip's or gimbal's own): for placing and turning a world, where the face is not used yet."""
    X = np.atleast_2d(X)
    m, J = len(X), world.J
    if X.shape[1] != world.n_inputs:
        raise SwingStateError(f"world {world.name} takes {world.n_inputs} inputs per swing, got {X.shape[1]}")
    R = np.broadcast_to(np.asarray(world.base, float), (m, 3, 3)).astype(X.dtype)
    p = np.broadcast_to(np.asarray(world.anchor, float), (m, 3)).astype(X.dtype)
    origins, axes = [], []
    for j, joint in enumerate(world.joints):
        p = p + _mv(R, np.asarray(joint.offset, float))
        R = R @ rotation(joint.axis, (X[:, j] - joint.zero) * cx.RAD)
        origins.append(p)
        axes.append(_mv(R, np.asarray(joint.axis, float) / np.linalg.norm(joint.axis)))
    head = p + _mv(R, np.asarray(world.head, float))
    w = rates_at_contact(X, J) * cx.RAD
    O, A = np.stack(origins, axis=1), np.stack(axes, axis=1)
    v = (w[..., None] * np.cross(A, head[:, None, :] - O)).sum(axis=1)
    if world.face == "gimbal":
        n0 = np.broadcast_to(np.asarray(world.gimbal_normal, float), (m, 3)).astype(X.dtype)
    else:
        n0 = _mv(R, np.asarray(world.normal, float))
    n0 = n0 / cx.size(n0)[:, None]
    if not aim:
        return Racket(head=head, v_head=v, normal=n0, origins=O, axes=A)
    nz = n0[:, 2].real
    if np.iscomplexobj(X):
        worst = float(np.max(nz))
        REACH["normal_z"] = max(REACH["normal_z"], worst)
        if not worst < 0.0:  # the arctan below would mirror the normal (and has a pole at 0): refuse instead
            raise SwingStateError("the face normal before the face angles points away from the front wall (its z is "
                                  f"{worst:+.3f} >= 0): the face aim can't be taken from it, so this swing is refused")
    else:
        REACH["past_normal_limit"] += int(np.sum(~(nz < 0.0)))
    el = np.arcsin(n0[:, 1]) * cx.DEG
    az = np.arctan(n0[:, 0] / -n0[:, 2]) * cx.DEG
    n = cx.launch_direction(el + X[:, -2], az + world.side_sign * X[:, -1])
    return Racket(head=head, v_head=v, normal=n, origins=O, axes=A)


def launch(world: World, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(contact points (m, 3), ball velocities after the impact (m, 3))."""
    rk = racket(world, X)
    v_in = np.broadcast_to(np.asarray(world.v_in, float), rk.v_head.shape)
    v_out = cx.strike(v_in, rk.v_head, rk.normal, world.e, world.k)
    if world.contact == "fixed":
        p0 = np.broadcast_to(np.asarray(world.fixed_contact, float), rk.head.shape).astype(rk.head.dtype)
    else:
        p0 = rk.head
    return p0, v_out


def outputs(world: World, X: np.ndarray) -> np.ndarray:
    """(m, 3) wall height (m), wall side (court x, m, + towards the right wall) and ball speed (m/s) for inputs
    X (m, n). NaN where the ball does not reach the front wall within the flight's 2 s."""
    p0, v = launch(world, X)
    wall = cx.fly_to_wall(p0, v)
    return np.stack([wall[:, 1], wall[:, 0], cx.size(v)], axis=-1)


def crossing(world: World, X: np.ndarray) -> np.ndarray:
    """(m,) the flight step on which each (real) swing's ball reaches the wall."""
    p0, v = launch(world, np.asarray(X, float))
    return cx.crossing_steps(p0, v)


# ---- setting a world up so that its nominal swing hits a straight drive -----------------------------------------

def yaw(psi_rad: float) -> np.ndarray:
    """Turn about the vertical (y) by psi radians."""
    return rotation(np.array([0.0, 1.0, 0.0]), np.asarray(psi_rad, float))


def _square_normal(v_cp: np.ndarray, d: np.ndarray, e: float, k: float, v_in: np.ndarray) -> np.ndarray | None:
    """The unit face normal that sends the ball along the unit direction d off a racket point moving at v_cp,
    under strike's rule, or None if no normal can. The ball leaves at speed s along d with
    s d - (1 - k) v_cp - k v_in = (k + e)((v_cp - v_in) . n) n, so n is along w = s d - c and s solves
    (k + e)(v_cp - v_in) . w = |w|^2, a quadratic in s (the larger root)."""
    c = (1.0 - k) * v_cp + k * v_in
    u = v_cp - v_in
    # |s d - c|^2 - (k + e)(u . (s d - c)) = 0  ->  s^2 - s (2 d.c + (k+e) u.d) + |c|^2 + (k+e) u.c = 0
    b = 2.0 * (d @ c) + (k + e) * (u @ d)
    q = c @ c + (k + e) * (u @ c)
    disc = b * b - 4.0 * q
    if disc < 0:
        return None
    s = 0.5 * (b + np.sqrt(disc))
    w = s * d - c
    if s <= 0 or np.linalg.norm(w) < 1e-9:
        return None
    return w / np.linalg.norm(w)


def calibrate(world: World, x: np.ndarray, elev_deg: float = 8.0, az_deg: float = 0.0,
              contact: tuple[float, float, float] = DEFAULT_CONTACT) -> World:
    """The world turned and placed so that swing x sends the ball along (elev_deg, az_deg) from `contact`.

    1. The body is turned about the vertical until the string centre's velocity heads straight at the front
       wall. 2. The hips are placed so that the string centre sits at `contact`. 3. The grip (or the gimbal's
    direction) is set so that the impact sends the ball along the asked launch. Where no face can do that
    (a world whose impact ignores the face), the grip is left as it is."""
    x = np.asarray(x, float)[None]
    flat = replace(world, base=tuple(map(tuple, np.eye(3))), anchor=(0.0, 0.0, 0.0))
    rk = racket(flat, x, aim=False)
    v = rk.v_head[0]
    if not np.all(np.isfinite(v)) or np.hypot(v[0], v[2]) < 1e-6:
        raise SwingStateError(f"world {world.name}: the racket does not move across the floor at contact, so it "
                              "can't be aimed at the front wall")
    psi = float(np.arctan2(v[0], -v[2]))
    base = yaw(psi)
    rk2 = racket(replace(flat, base=tuple(map(tuple, base))), x, aim=False)
    anchor = np.asarray(contact, float) - rk2.head[0]
    d = cx.launch_direction(np.array(elev_deg), np.array(az_deg))
    n = _square_normal(rk2.v_head[0], d, world.e, world.k, np.asarray(world.v_in, float))
    out = replace(world, base=tuple(map(tuple, base)), anchor=tuple(float(a) for a in anchor))
    if n is None:
        return out
    # face.open and face.side add to the normal's own elevation and azimuth, so the grip (or the gimbal) must give
    # n at x's face angles: undo them first.
    el = np.degrees(np.arcsin(n[1])) - float(x[0, -2])
    az = np.degrees(np.arctan2(n[0], -n[2])) - world.side_sign * float(x[0, -1])
    n_base = cx.launch_direction(np.array(el), np.array(az))
    if world.face == "gimbal":
        return replace(out, gimbal_normal=tuple(float(a) for a in n_base))
    R_last = _last_frame(out, x)[0]
    return replace(out, normal=tuple(float(a) for a in R_last.T @ n_base))


def _last_frame(world: World, X: np.ndarray) -> np.ndarray:
    X = np.atleast_2d(X)
    R = np.broadcast_to(np.asarray(world.base, float), (len(X), 3, 3)).astype(X.dtype)
    for j, joint in enumerate(world.joints):
        R = R @ rotation(joint.axis, (X[:, j] - joint.zero) * cx.RAD)
    return R


def mirrored(world: World) -> World:
    """The left-hander's world: every position mirrored x -> -x about the court's centre line, every hinge axis
    mirrored as an axial vector (-M a, so the same angle turns the mirror way), the face normal as a plain vector.
    The same input vector then gives the mirror image of every position, velocity and wall point."""
    M = MIRROR
    joints = tuple(replace(j, axis=tuple(float(a) for a in -M @ np.asarray(j.axis, float)),
                           offset=tuple(float(a) for a in M @ np.asarray(j.offset, float))) for j in world.joints)
    base = M @ np.asarray(world.base, float) @ M
    anchor = np.asarray(world.anchor, float)
    fixed = np.asarray(world.fixed_contact, float)
    return replace(world, name=world.name + " (mirrored)", joints=joints,
                   head=tuple(float(a) for a in M @ np.asarray(world.head, float)),
                   normal=tuple(float(a) for a in M @ np.asarray(world.normal, float)),
                   base=tuple(map(tuple, base)),
                   anchor=(COURT_WIDTH_M - float(anchor[0]), float(anchor[1]), float(anchor[2])),
                   gimbal_normal=tuple(float(a) for a in M @ np.asarray(world.gimbal_normal, float)),
                   v_in=tuple(float(a) for a in M @ np.asarray(world.v_in, float)),
                   fixed_contact=(COURT_WIDTH_M - float(fixed[0]), float(fixed[1]), float(fixed[2])),
                   side_sign=-world.side_sign)


__all__ = ["KINDS", "MIRROR", "OUTPUTS", "OUTPUT_UNITS", "UNITS", "Joint", "Racket", "World", "angle_at", "calibrate",
           "crossing", "launch", "mirrored", "outputs", "racket", "rates_at_contact", "rotation", "yaw"]
