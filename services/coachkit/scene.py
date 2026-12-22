"""A MOCK radar reading of one shot: the ball, the racket, the player, noise and the board's own limits. Owner: aryan.

Axes: x across, y along the way the box points, z up; the origin is the ground under the planned hitting place. Each
thing in view is one or more points; a point at range r adds sqrt(power) exp(-j 4 pi r / lambda) to the signal, so
the speeds, the off-line angle and the slowing down all come from the geometry and none are put in by hand. Then
noise, a small I/Q fault, an offset and 12-bit rounding with clipping.

ASSUMED throughout: how players hit (speeds, angles, where they meet the ball), how a racket and a body reflect, and
how the ball's echo flickers. What is not here: rain, a real room's echoes, another radar near by, a person stepping
in front of the box, and the board's own trigger faults.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import core, mie
from .parts import Ball, Radar, Stand

H = 5e-4  # flight step (s)


@dataclass(frozen=True)
class World:
    """How messy a simulated session is. Every size is ASSUMED."""

    name: str
    contact_sd: tuple[float, float, float] = (0.25, 0.35, 0.15)  # where the ball is met, across, along, up (m)
    speed: tuple[float, float] = (31.0, 4.0)  # mean and SD of launch speed (m/s)
    speed_lim: tuple[float, float] = (16.0, 48.0)
    az_sd: float = 5.0  # shot direction about the way the box points (deg)
    el: tuple[float, float] = (6.0, 3.0)
    spin: tuple[float, float] = (-0.12, 0.10)  # lift number, below 0 is topspin
    trig_sd: float = 0.004  # how well the trigger marks the hit (s)
    drag_sd: float = 0.06  # shot to shot drag spread, on top of a session draw of the same size
    aim_sd: float = 2.0  # how far off the box points (deg)
    flicker_db: float = 1.5
    fades: bool = False  # 8 ms holes in the ball's echo
    racket_dbsm: float = -10.0
    tones: int = 0  # steady false tones from the electronics
    neighbour: bool = False  # a player hitting on the next court
    net_m: float | None = None  # a net that stops the ball this far past the hitting place (golf bay)
    follow: float = 0.80  # racket speed after the hit, as a share of before


VERDICT = World("verdict")
MISMATCH = World("mismatch", contact_sd=(0.40, 0.55, 0.25), az_sd=8.0, trig_sd=0.012, drag_sd=0.12, aim_sd=4.0,
                 flicker_db=3.0, fades=True, racket_dbsm=-4.0, tones=3, neighbour=True)
GOLFBAY = World("golfbay", contact_sd=(0.02, 0.05, 0.01), speed=(60.0, 7.0), speed_lim=(40.0, 78.0), az_sd=3.0,
                el=(14.0, 5.0), spin=(0.15, 0.05), trig_sd=0.002, aim_sd=2.0, racket_dbsm=-8.0, net_m=3.0, follow=0.72)
WORLDS = {w.name: w for w in (VERDICT, MISMATCH, GOLFBAY)}


@dataclass
class Shot:
    """One MOCK reading and the truth behind it."""

    iq: np.ndarray  # complex, in converter steps
    speed: float | None  # launch speed (m/s); None when no ball was hit
    t_hit: float  # true hit, seconds from the first sample
    rcs_dbsm: float
    az_deg: float
    contact: np.ndarray
    notes: dict = field(default_factory=dict)


def fly(p0: np.ndarray, v0: np.ndarray, kd: float, kl: float, c1: float, c2: float, seconds: float) -> np.ndarray:
    """Positions every H seconds from p0, v0 with drag, spin lift and gravity (Runge-Kutta, one ball)."""
    def acc(v: np.ndarray) -> np.ndarray:
        s = math.sqrt(float(v @ v))
        h = max(math.hypot(v[0], v[1]), 1e-9)
        n1 = np.array([-v[2] * v[0], -v[2] * v[1], h * h]) / (s * h)
        n2 = np.array([v[1], -v[0], 0.0]) / h
        return -kd * s * v + kl * s * s * (c1 * n1 + c2 * n2) + np.array([0.0, 0.0, -core.G])

    n = max(2, int(math.ceil(seconds / H)) + 1)
    out = np.empty((n, 3))
    p, v = np.array(p0, float), np.array(v0, float)
    out[0] = p
    for i in range(1, n):
        a1 = acc(v)
        v2 = v + 0.5 * H * a1
        a2 = acc(v2)
        v3 = v + 0.5 * H * a2
        a3 = acc(v3)
        v4 = v + H * a3
        a4 = acc(v4)
        p = p + H / 6.0 * (v + 2 * v2 + 2 * v3 + v4)
        v = v + H / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)
        out[i] = p
    return out


def _echo(radar: Radar, stand: Stand, aim_deg: float, path: np.ndarray, rcs_db: np.ndarray | float,
          phase: float) -> np.ndarray:
    """The complex signal of one point along `path` (n, 3), with noise power 1 per sample."""
    box = np.array([stand.side_m, -stand.behind_m, stand.height_m])
    d = path - box
    r = np.maximum(np.sqrt((d * d).sum(axis=1)), 0.15)
    az = np.degrees(np.arctan2(d[:, 0], d[:, 1])) - aim_deg
    el = np.degrees(np.arcsin(np.clip(d[:, 2] / r, -1, 1))) - stand.tilt_deg
    loss = np.minimum(40.0, 24.0 * ((az / radar.az_deg) ** 2 + (el / radar.el_deg) ** 2))
    snr = radar.link_db + rcs_db - 40.0 * np.log10(r) - 10.0 * math.log10(radar.fs_hz) - loss
    return np.sqrt(core.undb(snr)) * np.exp(-1j * (4.0 * math.pi / radar.lam * r + phase))


def _flicker(rng: np.random.Generator, t: np.ndarray, sd_db: float) -> np.ndarray:
    """A smooth random gain in dB with about 10 ms between changes."""
    knots = np.arange(t[0] - 0.01, t[-1] + 0.02, 0.010)
    return np.interp(t, knots, rng.normal(0.0, sd_db, len(knots)))


def _racket(rng: np.random.Generator, radar: Radar, stand: Stand, aim: float, t: np.ndarray, th: float,
            contact: np.ndarray, v_ball: float, az: float, dbsm: float, follow: float) -> np.ndarray:
    """Racket head, throat and arm as points on an arc through the hit; the head loses speed at the hit."""
    ratio = float(np.clip(rng.normal(1.38, 0.08), 1.15, 1.6))  # ball speed over racket head speed, ASSUMED
    vh = v_ball / ratio
    tau_up, tau_dn = float(rng.uniform(0.045, 0.075)), float(rng.uniform(0.050, 0.090))
    s = t - th
    speed = np.where(s < 0, vh * np.exp(-(s / tau_up) ** 2), follow * vh * np.exp(-(s / tau_dn) ** 2))
    radius = float(rng.uniform(1.1, 1.5))
    dt = t[1] - t[0]
    ang = np.cumsum(speed) * dt / radius
    ang -= np.interp(th, t, ang)
    side = -1.0 if stand.side_m >= 0 else 1.0  # swings across the body, away from the box's side
    a0 = math.radians(az)
    out = np.zeros(len(t), complex)
    for frac, rel_db in ((1.0, 0.0), (0.93, -1.0), (0.85, -3.0), (0.6, -4.0), (0.35, -5.0)):
        # the pivot sits radius to the side of the hit, at right angles to the shot
        px = contact[0] + side * radius * math.cos(a0)
        py = contact[1] - side * radius * math.sin(a0)
        th_ang = a0 + side * ang
        x = px - side * radius * frac * np.cos(th_ang)
        y = py + side * radius * frac * np.sin(th_ang)
        z = np.full(len(t), contact[2] + 0.1 * (1 - frac)) + 0.4 * np.clip(s, 0, None) * speed * 0.3
        out += _echo(radar, stand, aim, np.column_stack([x, y, z]), dbsm - 7.0 + rel_db
                     + _flicker(rng, t, 3.0), float(rng.uniform(0, 2 * math.pi)))
    return out


def _body(rng: np.random.Generator, radar: Radar, stand: Stand, aim: float, t: np.ndarray, th: float,
          contact: np.ndarray) -> np.ndarray:
    side = -1.0 if stand.side_m >= 0 else 1.0
    out = np.zeros(len(t), complex)
    for _ in range(6):
        p0 = np.array([contact[0] + side * rng.uniform(0.5, 1.0), contact[1] - rng.uniform(0.0, 0.5),
                       rng.uniform(0.3, 1.6)])
        v = rng.normal(0.0, [1.0, 1.2, 0.3])
        path = p0 + v * (t - th)[:, None] + 0.02 * np.sin(2 * math.pi * rng.uniform(2, 6) * t)[:, None]
        out += _echo(radar, stand, aim, path, -8.0 + _flicker(rng, t, 2.0), float(rng.uniform(0, 2 * math.pi)))
    return out


def ball_draw(ball: Ball, radar: Radar, rng: np.random.Generator) -> float:
    """One session's ball: how much it reflects, from the ASSUMED materials."""
    return mie.draw("tennis" if ball.name == "padel" else ball.name, radar.f_hz, rng)


def shoot(radar: Radar, stand: Stand, ball: Ball, world: World, rng: np.random.Generator, rcs_dbsm: float,
          kd: float | None = None, aim_deg: float = 0.0, hit: bool = True, swing: bool = True,
          speed: float | None = None) -> Shot:
    """One reading. `hit=False` with `swing=True` is a practice swing; both False is an empty court."""
    n, fs = radar.n, radar.fs_hz
    t = np.arange(n) / fs
    th = radar.pre / fs + float(rng.normal(0.0, world.trig_sd))
    contact = np.array([rng.normal(0.0, world.contact_sd[0]), rng.normal(0.0, world.contact_sd[1]),
                        max(min(0.45, stand.hit_height_m), stand.hit_height_m + rng.normal(0.0, world.contact_sd[2]))])
    v0 = float(np.clip(rng.normal(*world.speed), *world.speed_lim)) if speed is None else float(speed)
    az, el = float(rng.normal(0.0, world.az_sd)), float(rng.normal(*world.el))
    kd = ball.k_drag if kd is None else kd
    kd = kd * float(np.exp(rng.normal(0.0, world.drag_sd)))
    sig = np.zeros(n, complex)
    if swing or hit:
        sig += _racket(rng, radar, stand, aim_deg, t, th, contact, v0, az, world.racket_dbsm,
                       world.follow if hit else 1.0)
    sig += _body(rng, radar, stand, aim_deg, t, th, contact)
    if hit:
        a, e = math.radians(az), math.radians(el)
        vel = v0 * np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        k = t >= th
        path = fly(contact, vel, kd, ball.k_lift, float(rng.normal(*world.spin)), float(rng.normal(0.0, 0.05)),
                   float(t[-1] - th) + 2 * H)
        s = (t[k] - th)
        pos = np.column_stack([np.interp(s, np.arange(len(path)) * H, path[:, j]) for j in range(3)])
        gain = rcs_dbsm + _flicker(rng, t[k], world.flicker_db)
        # the racket face is in the way for the first moments (ASSUMED: 6 dB, gone by 8 ms)
        gain = gain - 6.0 * np.clip(1.0 - s / 0.008, 0.0, 1.0)
        if world.fades:
            for _ in range(int(rng.poisson(1.5))):
                f0 = float(rng.uniform(0.0, max(s[-1], 1e-3)))
                gain = gain - 15.0 * np.exp(-((s - f0) / 0.004) ** 2)
        if world.net_m is not None:
            gain = np.where(pos[:, 1] > world.net_m, -90.0, gain)
        sig[k] += _echo(radar, stand, aim_deg, pos, gain, float(rng.uniform(0, 2 * math.pi)))
    if world.neighbour:
        where = np.array([rng.choice([-1.0, 1.0]) * rng.uniform(9.0, 13.0), rng.uniform(-1.0, 6.0), 1.0])
        nv = float(rng.uniform(15.0, 40.0)) * np.array([rng.uniform(-0.3, 0.3), rng.choice([-1.0, 1.0]), 0.05])
        sig += _echo(radar, stand, aim_deg, where + nv * (t - th)[:, None], -12.0,
                     float(rng.uniform(0, 2 * math.pi)))
    for _ in range(world.tones):
        sig += core.undb(rng.uniform(-22.0, -14.0) / 1.0) ** 0.5 * np.exp(
            1j * 2 * math.pi * rng.uniform(-0.45, 0.45) * fs * t)
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2.0)
    z = (sig + noise) * radar.noise_lsb * math.sqrt(2.0)
    # one channel a little louder and not quite a quarter turn away: a faint mirror image at minus the speed
    g, q = 1.0 + float(rng.normal(0.0, 0.04)), math.radians(float(rng.normal(0.0, 2.0)))
    i = z.real + float(rng.normal(0.0, 60.0))
    qq = g * (z.imag * math.cos(q) + z.real * math.sin(q)) + float(rng.normal(0.0, 60.0))
    half = 2 ** (radar.bits - 1)
    iq = np.clip(np.round(i), -half, half - 1) + 1j * np.clip(np.round(qq), -half, half - 1)
    return Shot(iq=iq, speed=v0 if hit else None, t_hit=th, rcs_dbsm=rcs_dbsm, az_deg=az, contact=contact,
                notes={"label": core.MOCK, "clipped": int(np.sum((np.abs(i) >= half) | (np.abs(qq) >= half)))})
