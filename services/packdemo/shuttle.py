"""The shuttle's flight: the strike solver (strike.kernel.flight) with the badminton pack's coefficients.
Owner: aryan.

A shuttle is a high-drag projectile. Its drag is set by one length, the aerodynamic length L = 2 m / (rho A Cd)
(Cohen et al.: about 6.5 m for feather, 7.0 m for plastic). The pack gives L, the shuttle's mass and diameter
ranges, air density and gravity; drag_cd is derived here from them, so the solver's terminal speed is
sqrt(g L) exactly whichever end of the mass or diameter range is picked. Lift is 0 (the pack's model choice).

The flip. The shuttle leaves the strings skirt first, turns over in about flip_time (0.02 s), wobbles with a
period of about flip_period and settles by settle_time (0.2 s). The point-mass path does not change through the
flip (drag stays along the velocity: the quadratic-drag model the research says reproduces the path); what the
flip changes is what video can be trusted for: phase() names the phase at a time, and fit_from() is the first time
a launch fit may use. Every flight is PREDICTED; the record of each coefficient says its label, basis and source.

Closed forms the tests check the solver against (no wind, drag only along the velocity, a = -v|v|/L - g z):
    terminal speed            v_t = sqrt(g L)
    a drop from rest          v(t) = v_t tanh(g t / v_t)
    level flight, no gravity  x(t) = L ln(1 + u0 t / L) and v = u0 exp(-x / L)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from strike.kernel.flight import Ball, Flight, Plane, coefficient, fly
from strike.kernel.labels import ASSUMED, DERIVED, PREDICTED
from strike.kernel.pack_v2 import PackError, PackV2

TYPES: tuple[str, ...] = ("feather", "plastic")
SKIRT_FIRST, SETTLING, CORK_FIRST = "skirt first", "settling", "cork first"


def aero_key(kind: str) -> str:
    if kind not in TYPES:
        raise PackError(f"shuttle type {kind!r}: one of {', '.join(TYPES)}")
    return f"aero_length_{kind}"


def shuttle_ball(p: PackV2, kind: str = "feather", choose: str = "mid") -> tuple[Ball, dict[str, dict[str, Any]]]:
    """The shuttle as the solver's Ball, with drag_cd derived from L, and the record of every coefficient used."""
    L, rec_l = coefficient(p, aero_key(kind), "mid")
    m, rec_m = coefficient(p, "shuttle_mass", choose)
    d, rec_d = coefficient(p, "shuttle_diameter", choose)
    rho, rec_rho = coefficient(p, "air_density")
    g, rec_g = coefficient(p, "gravity")
    cl, rec_cl = coefficient(p, "lift_cl")
    if not (L > 0 and m > 0 and d > 0 and rho > 0):
        raise PackError("the shuttle's length, mass, diameter and the air density must be above zero")
    area = math.pi * (d / 2) ** 2
    cd = 2 * m / (rho * area * L)
    rec_cd = {"value": cd, "unit": "", "label": ASSUMED, "basis": DERIVED,
              "source": f"2 m / (rho A L) from {aero_key(kind)}, shuttle_mass, shuttle_diameter and air_density",
              "picked": "derived", "note": "so the terminal speed is sqrt(g L) exactly"}
    ball = Ball(mass=m, diameter=d, drag_cd=cd, lift_cl=cl, air_density=rho, gravity=g)
    return ball, {aero_key(kind): rec_l, "shuttle_mass": rec_m, "shuttle_diameter": rec_d, "air_density": rec_rho,
                  "gravity": rec_g, "lift_cl": rec_cl, "drag_cd": rec_cd}


def aero_length(ball: Ball) -> float:
    """L = 2 m / (rho A Cd) of a Ball (inf with no drag)."""
    k = ball.air_density * ball.area * ball.drag_cd
    return math.inf if k == 0 else 2 * ball.mass / k


def terminal_speed(L: float, g: float) -> float:
    return math.sqrt(g * L)


def drop_speed(t: float, v_t: float, g: float) -> float:
    return v_t * math.tanh(g * t / v_t)


def level_distance(t: float, u0: float, L: float) -> float:
    return L * math.log1p(u0 * t / L)


def launch_velocity(speed: float, angle_deg: float) -> tuple[float, float, float]:
    a = math.radians(angle_deg)
    return (speed * math.cos(a), 0.0, speed * math.sin(a))


@dataclass
class Path:
    """A predicted path with the numbers the page shows, all PREDICTED."""

    flight: Flight
    range_m: float
    apex_m: float
    apex_x_m: float
    time_s: float
    descent_deg: float
    landing_speed: float
    label: str = PREDICTED

    def points(self, every: int = 1) -> np.ndarray:
        """(x, z) points along the path."""
        return self.flight.pos[::every, [0, 2]]


def clear(p: PackV2, speed: float, angle_deg: float, height: float, kind: str = "feather", dt: float = 1e-3,
          t_max: float = 6.0, choose: str = "mid") -> Path:
    """A predicted clear from contact height `height` (m) at `speed` (m/s) and `angle_deg` above horizontal: the
    solver flies the shuttle to the floor (the path ends there; no bounce)."""
    if not speed > 0 or not height > 0:
        raise PackError("a clear needs a speed and a contact height above zero")
    ball, rec = shuttle_ball(p, kind, choose)
    floor = Plane("floor", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), cor=0.0, keep_tangent=0.0)
    f = fly(ball, (0.0, 0.0, height), launch_velocity(speed, angle_deg), planes=[floor], dt=dt, t_max=t_max,
            stop_at={"floor": 1}, coefficients=rec)
    if not f.contacts:
        raise PackError("the predicted clear did not reach the floor within t_max")
    c = f.contacts[0]
    i = int(np.argmax(f.pos[:, 2]))
    vin = c.v_in
    descent = math.degrees(math.atan2(-vin[2], math.hypot(vin[0], vin[1])))
    return Path(f, float(c.position[0]), float(f.pos[i, 2]), float(f.pos[i, 0]), float(c.t), descent,
                float(np.linalg.norm(vin)))


def no_drag_range(speed: float, angle_deg: float, height: float, g: float) -> float:
    """The drag-free parabola's range from a height: the comparison that shows the shuttle's steep fall."""
    vx, _, vz = launch_velocity(speed, angle_deg)
    t = (vz + math.sqrt(vz * vz + 2 * g * height)) / g
    return vx * t


def phase(p: PackV2, t: float) -> str:
    """The shuttle's attitude t seconds after contact: skirt first, settling, then cork first."""
    flip, _ = coefficient(p, "flip_time")
    settle, _ = coefficient(p, "settle_time")
    if t < 0:
        raise PackError("a time after contact is zero or more")
    return SKIRT_FIRST if t < flip else SETTLING if t < settle else CORK_FIRST


def fit_from(p: PackV2) -> float:
    """The first time after contact a launch fit may use (the flip has settled)."""
    return coefficient(p, "settle_time")[0]


def phases(p: PackV2, times: Sequence[float]) -> list[str]:
    return [phase(p, float(t)) for t in times]


__all__ = ["CORK_FIRST", "Path", "SETTLING", "SKIRT_FIRST", "TYPES", "aero_key", "aero_length", "clear",
           "drop_speed", "fit_from", "launch_velocity", "level_distance", "no_drag_range", "phase", "phases",
           "shuttle_ball", "terminal_speed"]
