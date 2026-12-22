"""The labelled physics solver: a ball's flight with gravity, drag, lift (Magnus), and bounces off flat planes.
Owner: aryan.

    acceleration  a = g + drag + lift, with drag = -(rho Cd A / 2m) |v| v and lift = (rho Cl A / 2m) |v|^2 along
                  the spin axis crossed with the velocity (zero when there is no spin)
    integrator    fixed-step fourth-order Runge-Kutta; a contact is found by bisection inside the step
    contact       the ball's centre one radius from a plane, moving into it. The normal speed comes back times
                  the plane's restitution (cor); the speed along the plane is kept times keep_tangent
    planes        a point and a normal pointing into the space the ball flies in: a floor, a front plane, a side

Every coefficient comes from a pack (or an override that carries its own label) and the flight shows each one
with its label, basis and source. Every flight is PREDICTED. A coefficient the pack leaves empty (still to
calibrate, or the user's input) is refused, never filled in. Simple on purpose: spin stays constant, Cd and Cl do
not change with speed, and a contact does not change the spin. Report only: nothing outside strike reads this.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from strike.kernel.labels import PREDICTED
from strike.kernel.pack_v2 import Coefficient, PackError, PackV2

BALL_KEYS: dict[str, str] = {"mass": "ball_mass", "diameter": "ball_diameter", "drag_cd": "drag_cd",
                             "lift_cl": "lift_cl", "air_density": "air_density", "gravity": "gravity"}


@dataclass(frozen=True)
class Ball:
    mass: float  # kg
    diameter: float  # m
    drag_cd: float
    lift_cl: float
    air_density: float  # kg/m^3
    gravity: float  # m/s^2, pointing down -z

    @property
    def radius(self) -> float:
        return self.diameter / 2.0

    @property
    def area(self) -> float:
        return math.pi * self.radius ** 2

    def terminal_speed(self) -> float:
        """The speed at which drag equals weight (inf with no drag)."""
        k = self.air_density * self.drag_cd * self.area
        return math.inf if k == 0 else math.sqrt(2 * self.mass * self.gravity / k)


@dataclass(frozen=True)
class Plane:
    name: str
    point: tuple[float, float, float]
    normal: tuple[float, float, float]  # into the space the ball flies in; made unit length
    cor: float  # restitution of the normal speed, 0 to 1
    keep_tangent: float = 1.0  # share of the speed along the plane kept, 0 to 1

    def __post_init__(self) -> None:
        n = np.asarray(self.normal, dtype=float)
        if n.shape != (3,) or not np.linalg.norm(n) > 0:
            raise PackError(f"plane {self.name}: the normal must be three numbers, not all zero")
        object.__setattr__(self, "normal", tuple(float(x) for x in n / np.linalg.norm(n)))
        for what, x in (("cor", self.cor), ("keep_tangent", self.keep_tangent)):
            if not 0 <= x <= 1:
                raise PackError(f"plane {self.name}: {what} {x} is not from 0 to 1")


@dataclass
class Contact:
    plane: str
    t: float
    position: np.ndarray
    v_in: np.ndarray
    v_out: np.ndarray


@dataclass
class Flight:
    """A predicted flight: times, positions and velocities, every contact, why it stopped, and the coefficients."""

    t: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    contacts: list[Contact]
    stopped_by: str
    coefficients: dict[str, dict[str, Any]] = field(default_factory=dict)
    label: str = PREDICTED

    def to_json(self) -> dict[str, Any]:
        return {"label": self.label, "stopped_by": self.stopped_by, "coefficients": self.coefficients,
                "t": self.t.tolist(), "pos": self.pos.tolist(), "vel": self.vel.tolist(),
                "contacts": [{"plane": c.plane, "t": c.t, "position": c.position.tolist(),
                              "v_in": c.v_in.tolist(), "v_out": c.v_out.tolist()} for c in self.contacts]}


def acceleration(ball: Ball, v: np.ndarray, spin: np.ndarray) -> np.ndarray:
    a = np.array([0.0, 0.0, -ball.gravity])
    speed = float(np.linalg.norm(v))
    if speed == 0:
        return a
    k = ball.air_density * ball.area / (2 * ball.mass)
    a = a - k * ball.drag_cd * speed * v
    w = float(np.linalg.norm(spin))
    if w > 0 and ball.lift_cl != 0:
        axis = np.cross(spin / w, v / speed)
        size = float(np.linalg.norm(axis))
        if size > 0:
            a = a + k * ball.lift_cl * speed ** 2 * axis / size
    return a


def _rk4(ball: Ball, x: np.ndarray, v: np.ndarray, spin: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    a1 = acceleration(ball, v, spin)
    v2 = v + 0.5 * h * a1
    a2 = acceleration(ball, v2, spin)
    v3 = v + 0.5 * h * a2
    a3 = acceleration(ball, v3, spin)
    v4 = v + h * a3
    a4 = acceleration(ball, v4, spin)
    return (x + h / 6 * (v + 2 * v2 + 2 * v3 + v4), v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4))


def _gap(plane: Plane, x: np.ndarray, radius: float) -> float:
    return float(np.dot(x - np.asarray(plane.point), np.asarray(plane.normal))) - radius


def bounce(plane: Plane, v: np.ndarray) -> np.ndarray:
    n = np.asarray(plane.normal)
    vn = float(np.dot(v, n)) * n
    return -plane.cor * vn + plane.keep_tangent * (v - vn)


def fly(ball: Ball, p0: Sequence[float], v0: Sequence[float], spin: Sequence[float] = (0.0, 0.0, 0.0),
        planes: Sequence[Plane] = (), dt: float = 1e-3, t_max: float = 10.0,
        stop_at: Mapping[str, int] | None = None, max_contacts: int = 50,
        coefficients: Mapping[str, dict[str, Any]] | None = None) -> Flight:
    """Fly the ball from p0 at v0 (m, m/s) with spin (rad/s, a vector). Stops at t_max, after stop_at[name]
    contacts with that plane, or after max_contacts contacts in all."""
    if not dt > 0 or not t_max > 0:
        raise PackError("dt and t_max must be above zero")
    names = [p.name for p in planes]
    if len(set(names)) != len(names):
        raise PackError(f"plane names must be unique: {names}")
    stop_at = dict(stop_at or {})
    x, v, w = (np.asarray(a, dtype=float).copy() for a in (p0, v0, spin))
    r = ball.radius
    for p in planes:
        if _gap(p, x, r) < -1e-12:
            raise PackError(f"the ball starts on the wrong side of plane {p.name}")
    ts, xs, vs, contacts = [0.0], [x.copy()], [v.copy()], []
    hit_count = {n: 0 for n in names}
    t, stopped = 0.0, "t_max"
    while t < t_max - 1e-15:
        h = min(dt, t_max - t)
        x1, v1 = _rk4(ball, x, v, w, h)
        crossing = [p for p in planes if _gap(p, x1, r) < 0 and _gap(p, x, r) >= -1e-12]
        if not crossing:
            t, x, v = t + h, x1, v1
            ts.append(t), xs.append(x.copy()), vs.append(v.copy())
            continue
        # the first plane reached inside this step, by bisection on the step length
        first, best_h = None, h
        for p in crossing:
            lo, hi = 0.0, h
            for _ in range(80):
                mid = (lo + hi) / 2
                if _gap(p, _rk4(ball, x, v, w, mid)[0], r) < 0:
                    hi = mid
                else:
                    lo = mid
                if hi - lo < 1e-14:
                    break
            if hi <= best_h:
                first, best_h = p, hi
        if first is None:  # cannot happen: hi never grows past h
            raise PackError("contact search failed inside a step")
        xc, vc = _rk4(ball, x, v, w, best_h)
        n = np.asarray(first.normal)
        xc = xc - (_gap(first, xc, r)) * n  # exactly one radius from the plane
        vout = bounce(first, vc)
        t += best_h
        contacts.append(Contact(first.name, t, xc.copy(), vc.copy(), vout.copy()))
        hit_count[first.name] += 1
        x, v = xc, vout
        ts.append(t), xs.append(x.copy()), vs.append(v.copy())
        if first.name in stop_at and hit_count[first.name] >= stop_at[first.name]:
            stopped = f"contact {hit_count[first.name]} with {first.name}"
            break
        if len(contacts) >= max_contacts:
            stopped = "max_contacts"
            break
        if float(np.dot(vout, n)) <= 1e-12:
            stopped = f"came to rest on {first.name}"
            break
    return Flight(np.asarray(ts), np.vstack(xs), np.vstack(vs), contacts, stopped, dict(coefficients or {}))


# ---- coefficients from a pack -------------------------------------------------------------------------------

def _record(c: Coefficient, used: float, choose: str) -> dict[str, Any]:
    return {"value": used, "unit": c.unit, "label": c.label, "basis": c.basis, "source": c.source,
            "picked": "value" if c.value is not None else f"{choose} of range {list(c.range or ())}",
            "note": c.note}


def coefficient(pack: PackV2, name: str, choose: str = "mid",
                overrides: Mapping[str, Coefficient] | None = None) -> tuple[float, dict[str, Any]]:
    """One number for the solver with its record. Refuses a missing or empty coefficient."""
    c = (overrides or {}).get(name) or pack.physics.coefficients.get(name)
    if c is None:
        raise PackError(f"the {pack.pack} pack has no physics coefficient {name!r}, so the solver can't run")
    used = c.pick(choose)
    if used is None:
        raise PackError(f"{pack.pack}: coefficient {name} has no number yet ({c.basis}: {c.note or c.source}); "
                        "it is never guessed")
    return used, _record(c, used, choose)


def ball_from_pack(pack: PackV2, choose: str = "mid", overrides: Mapping[str, Coefficient] | None = None,
                   keys: Mapping[str, str] | None = None) -> tuple[Ball, dict[str, dict[str, Any]]]:
    """The pack's ball and the record of each coefficient it used."""
    names = {**BALL_KEYS, **dict(keys or {})}
    got = {field_: coefficient(pack, key, choose, overrides) for field_, key in names.items()}
    ball = Ball(**{f: v for f, (v, _) in got.items()})
    return ball, {names[f]: rec for f, (_, rec) in got.items()}


def plane_from_pack(pack: PackV2, name: str, point: Sequence[float], normal: Sequence[float], cor_key: str,
                    keep_tangent_key: str | None = None, choose: str = "mid",
                    overrides: Mapping[str, Coefficient] | None = None) -> tuple[Plane, dict[str, dict[str, Any]]]:
    """A plane whose restitution (and tangent share) come from the pack."""
    cor, rec = coefficient(pack, cor_key, choose, overrides)
    records = {cor_key: rec}
    keep = 1.0
    if keep_tangent_key is not None:
        keep, records[keep_tangent_key] = coefficient(pack, keep_tangent_key, choose, overrides)
    px, py, pz = (float(a) for a in point)
    nx, ny, nz = (float(a) for a in normal)
    return Plane(name, (px, py, pz), (nx, ny, nz), cor, keep), records


def cor_from_rebound(fraction: float) -> float:
    """Restitution from a drop test: rebound height over drop height is cor squared (no air)."""
    if not 0 <= fraction <= 1:
        raise PackError("a rebound fraction is from 0 to 1")
    return math.sqrt(fraction)


__all__ = ["BALL_KEYS", "Ball", "Contact", "Flight", "Plane", "acceleration", "ball_from_pack", "bounce",
           "coefficient", "cor_from_rebound", "fly", "plane_from_pack"]
