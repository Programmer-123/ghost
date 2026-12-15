"""The flight equation, batched integration, and the bounce with its contact time (SPEC 4.5). Owner: aryan.

Flight: state (p, v); dp/dt = v; dv/dt = g - kD |v| v + kL |v|^2 (c1 n1 + c2 n2). n1 is the unit vector at right
angles to v in the vertical plane through v, pointing up (+y when v is vertical); n2 = v-hat x n1. c1 above 0 is
backspin lift, below 0 topspin; c2 is sidespin; both constant over one flight (ASSUMED). No wind term.

Integration: classic Runge-Kutta, steps of at most 1/60 s, batched over flights (each flight its own signed span,
all with the same number of steps), cubic Hermite between steps for the sample times.

Bounce, the anchor: touch-down at tb at the court point (bx, by): the incoming flight has p = (bx, by, r) there. The
ball stays on the court for the contact time tc. The outgoing flight starts at tb + tc from (bx, by, r) + (tc / 2)
(h_in + h_out), h the horizontal parts of the velocity just before and just after. Both flights are integrated
away from the anchor, the incoming one backwards in time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G_VEC = np.array([0.0, 0.0, -9.81])
H_MAX = 1.0 / 60.0


def accel(v: np.ndarray, c: np.ndarray, kd: np.ndarray | float, kl: float) -> np.ndarray:
    """(N, 3) acceleration of N balls with velocities v (N, 3) and lift numbers c (N, 2)."""
    s = np.sqrt((v * v).sum(axis=1))
    sn = np.maximum(s, 1e-9)
    vh = v / sn[:, None]
    n1 = -vh[:, 2:3] * vh
    n1[:, 2] += 1.0
    nn = np.sqrt((n1 * n1).sum(axis=1))
    flat = nn < 1e-9
    if flat.any():
        n1[flat] = [0.0, 1.0, 0.0]
        nn[flat] = 1.0
    n1 /= nn[:, None]
    n2 = np.cross(vh, n1)
    kd = np.asarray(kd, float)
    kdv = (kd if kd.ndim == 0 else kd[:, None]) * s[:, None] * v
    lift = kl * (s * s)[:, None] * (c[:, 0:1] * n1 + c[:, 1:2] * n2)
    return G_VEC - kdv + lift


@dataclass
class Batch:
    """N integrated flights: flight i starts at t0[i] and runs for the signed span D[i] in n steps."""

    t0: np.ndarray
    D: np.ndarray
    n: int
    P: np.ndarray  # (n+1, N, 3)
    V: np.ndarray
    A: np.ndarray

    def _locate(self, fi: np.ndarray, t: np.ndarray):
        fi = np.asarray(fi, int)
        t = np.asarray(t, float)
        D = self.D[fi]
        Dn = np.where(np.abs(D) < 1e-12, 1e-12, D)
        s = (t - self.t0[fi]) / Dn * self.n
        k = np.clip(np.floor(s), 0, self.n - 1).astype(int)
        tau = s - k
        h = D / self.n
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
        k1v, k1p = a, v
        v2 = v + 0.5 * h * k1v
        k2v, k2p = accel(v2, c, kd, kl), v2
        v3 = v + 0.5 * h * k2v
        k3v, k3p = accel(v3, c, kd, kl), v3
        v4 = v + h * k3v
        k4v, k4p = accel(v4, c, kd, kl), v4
        p = p + h / 6.0 * (k1p + 2 * k2p + 2 * k3p + k4p)
        v = v + h / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        a = accel(v, c, kd, kl)
        P[i + 1], V[i + 1], A[i + 1] = p, v, a
    return Batch(t0=t0, D=D, n=n, P=P, V=V, A=A)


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
