"""The flight equation, batched integration and the pitch bounce's lift-off. Owner: aryan.

Copied from services/rallytrack/flight.py (accel, Batch, integrate, lift_off and contact_bias unchanged; a test
compares them with that file's text), because rallytrack's isolation test forbids importing it from outside.

Flight: state (p, v); dp/dt = v; dv/dt = g - kD |v| v + kL |v|^2 (c1 n1 + c2 n2). n1 is the unit vector at right
angles to v in the vertical plane through v, pointing up; n2 = (vy, -vx, 0) / |h|, level and at right angles to v.
For a cricket delivery c1 is a small vertical lift (prior SD in sport.py) and c2 the free lateral force (swing or
drift), both constant over one flight (ASSUMED). The formula's components are used as written, so in the pitch's
left-handed frame n2 points to -x for a ball moving to -y: a sign convention, nothing more. No wind term.

Integration: classic Runge-Kutta, steps of at most 1/60 s, batched over flights, cubic Hermite between steps.

The pitch bounce, the anchor: touch-down at tb at the pitch point (bx, by): the incoming flight has p = (bx, by, r)
there. The ball stays on the pitch for the contact time tc; the outgoing flight starts at tb + tc from
(bx, by, r) + (tc / 2) (h_in + h_out). Both flights are integrated away from the anchor, the incoming one backwards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G_VEC = np.array([0.0, 0.0, -9.81])
H_MAX = 1.0 / 60.0


def accel(v: np.ndarray, c: np.ndarray, kd: np.ndarray | float, kl: float) -> np.ndarray:
    """(N, 3) acceleration of N balls with velocities v (N, 3) and lift numbers c (N, 2).

    With s = |v| and h = the horizontal speed: n1 = (-vz vx, -vz vy, h^2) / (s h) and n2 = (vy, -vx, 0) / h."""
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    hh = vx * vx + vy * vy
    s = np.sqrt(hh + vz * vz)
    h = np.maximum(np.sqrt(hh), 1e-9)
    c1 = c[:, 0] * kl * s / h
    c2 = c[:, 1] * kl * s * s / h
    kds = np.asarray(kd, float) * s
    out = np.empty_like(v)
    out[:, 0] = -kds * vx - c1 * vz * vx + c2 * vy
    out[:, 1] = -kds * vy - c1 * vz * vy - c2 * vx
    out[:, 2] = -9.81 - kds * vz + c1 * hh
    return out


@dataclass
class Batch:
    """N integrated flights: flight i starts at t0[i] and runs for the signed span D[i] in n[i] steps."""

    t0: np.ndarray
    D: np.ndarray
    n: np.ndarray
    P: np.ndarray  # (n+1, N, 3)
    V: np.ndarray
    A: np.ndarray

    def _locate(self, fi: np.ndarray, t: np.ndarray):
        fi = np.asarray(fi, int)
        t = np.asarray(t, float)
        D = self.D[fi]
        nf = self.n[fi]
        Dn = np.where(np.abs(D) < 1e-12, 1e-12, D)
        s = (t - self.t0[fi]) / Dn * nf
        k = np.clip(np.floor(s), 0, nf - 1).astype(int)
        tau = s - k
        h = D / nf
        return fi, k, tau, h

    def pos(self, fi: np.ndarray, t: np.ndarray) -> np.ndarray:
        fi, k, tau, h = self._locate(fi, t)
        p0, p1 = self.P[k, fi], self.P[k + 1, fi]
        v0, v1 = self.V[k, fi], self.V[k + 1, fi]
        t2, t3 = tau * tau, tau * tau * tau
        h00 = 2 * t3 - 3 * t2 + 1
        h10 = t3 - 2 * t2 + tau
        h01 = -2 * t3 + 3 * t2
        h11 = t3 - t2
        return (h00[:, None] * p0 + (h10 * h)[:, None] * v0 + h01[:, None] * p1 + (h11 * h)[:, None] * v1)

    def vel(self, fi: np.ndarray, t: np.ndarray) -> np.ndarray:
        fi, k, tau, h = self._locate(fi, t)
        v0, v1 = self.V[k, fi], self.V[k + 1, fi]
        a0, a1 = self.A[k, fi], self.A[k + 1, fi]
        t2, t3 = tau * tau, tau * tau * tau
        h00 = 2 * t3 - 3 * t2 + 1
        h10 = t3 - 2 * t2 + tau
        h01 = -2 * t3 + 3 * t2
        h11 = t3 - t2
        return (h00[:, None] * v0 + (h10 * h)[:, None] * a0 + h01[:, None] * v1 + (h11 * h)[:, None] * a1)


def integrate(p0: np.ndarray, v0: np.ndarray, c: np.ndarray, t0: np.ndarray, D: np.ndarray, kd: np.ndarray | float,
              kl: float, h_max: float = H_MAX) -> Batch:
    """Integrate N flights from (p0, v0) at t0 over the signed spans D (backwards when D < 0)."""
    p = np.array(p0, float, ndmin=2)
    v = np.array(v0, float, ndmin=2)
    c = np.array(c, float, ndmin=2)
    t0 = np.atleast_1d(np.asarray(t0, float))
    D = np.atleast_1d(np.asarray(D, float))
    n = max(1, int(math.ceil(float(np.max(np.abs(D))) / h_max - 1e-9)))
    h = (D / n)[:, None]
    P = np.empty((n + 1, len(p), 3))
    V = np.empty_like(P)
    A = np.empty_like(P)
    P[0], V[0] = p, v
    a = accel(v, c, kd, kl)
    A[0] = a
    for i in range(n):
        v2 = v + 0.5 * h * a
        k2v = accel(v2, c, kd, kl)
        v3 = v + 0.5 * h * k2v
        k3v = accel(v3, c, kd, kl)
        v4 = v + h * k3v
        k4v = accel(v4, c, kd, kl)
        p = p + h / 6.0 * (v + 2 * v2 + 2 * v3 + v4)
        v = v + h / 6.0 * (a + 2 * k2v + 2 * k3v + k4v)
        a = accel(v, c, kd, kl)
        P[i + 1], V[i + 1], A[i + 1] = p, v, a
    return Batch(t0=t0, D=D, n=np.full(len(p), n), P=P, V=V, A=A)


def lift_off(b_xy: np.ndarray, r: float, v_in: np.ndarray, v_out: np.ndarray, tc: float | np.ndarray) -> np.ndarray:
    """(N, 3) where the outgoing flight starts: (bx, by, r) + (tc / 2) (h_in + h_out)."""
    b_xy = np.atleast_2d(b_xy)
    tc = np.asarray(tc, float)
    tcv = tc if tc.ndim == 0 else tc[:, None]
    h = np.atleast_2d(v_in)[:, :2] + np.atleast_2d(v_out)[:, :2]
    out = np.column_stack([b_xy, np.full(len(b_xy), r)])
    out[:, :2] += 0.5 * tcv * h
    return out


def contact_bias(vz_in: float = 6.0, e: float = 0.75, tc: float = 0.0045, g: float = 9.81) -> tuple[float, float]:
    """Where two no-contact arcs through a contact bounce cross: (time after touch-down, height below ball centre).

    The incoming arc is z = r + vz_in (-tau) - g tau^2 / 2 (falling at vz_in); the outgoing one starts at tb + tc
    rising at e vz_in. With no contact time a fit makes them meet; they cross after touch-down and below r."""
    # incoming: z1(t) = -vz t - g t^2/2 ; outgoing: z2(t) = e vz (t - tc) - g (t - tc)^2 / 2 (both relative to r)
    a = -0.5 * g + 0.5 * g
    b = -vz_in - e * vz_in - g * tc
    c0 = e * vz_in * tc + 0.5 * g * tc * tc
    t = -c0 / b if abs(a) < 1e-15 else (-b - math.sqrt(b * b - 4 * a * c0)) / (2 * a)
    z = -vz_in * t - 0.5 * g * t * t
    return t, -z
