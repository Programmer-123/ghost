"""A simulated hitter: hips, torso, arms, hand reach and bat, driven by muscles. Report only.

Owner: aryan. Everything this module returns is SIMULATED.

Five coordinates (hip turn, shoulder turn, arm angle, hand reach, bat angle), all absolute, arms and bat in the
player's own swing plane. Muscles pull between neighbours, weaken as they shorten faster (Hill curve) and take 40 ms
to switch on. The hips push against the ground.
"""
from __future__ import annotations

from math import cos, sin

import numpy as np
from numba import njit

DT = 0.0005
RISE = 0.040  # s, muscle switch-on time constant (ASSUMED)
SPEED_MAX = np.array([22.0, 18.0, 25.0, 9.0, 60.0])  # rad/s (m/s for the reach) at zero force (ASSUMED)
MPH = 2.23694
T_MAX = 0.30
P_NAMES = ("hip", "torso", "arm", "reach", "wrist", "on_hip", "on_torso", "on_arm", "on_reach", "on_wrist")


@njit(cache=True)
def _muscle(strength, on, vmax, t, v):
    if t <= on:
        return 0.0
    a = 1.0 - np.exp(-(t - on) / RISE)
    x = v / vmax
    if x >= 1.0:
        return 0.0
    f = (1.0 - x) / (1.0 + 4.0 * x) if x >= 0 else 1.0 + 0.4 * (-x) / (0.15 - x)
    return strength * a * f


@njit(cache=True)
def _acc(t, q, w, p, c):
    """c: hip inertia, torso inertia, arm mass, arm inertia, bat mass, bat inertia, hand-to-bat-centre, gravity in
    the plane, then the launch gaps (torso-hip, arm-torso, reach, bat-arm) that the passive tissue remembers."""
    ih, it, ma, ia, mb, ib, lb, g, sep0, dam0, rad0, lag0 = c
    vm = SPEED_MAX
    t_hip = _muscle(p[0], p[5], vm[0], t, w[0]) - 60.0 * max(0.0, q[0] - 1.75) - 0.5 * w[0]
    sep, dsep = q[1] - q[0], w[1] - w[0]
    t_tor = _muscle(p[1], p[6], vm[1], t, dsep) + 250.0 * max(0.0, sep0 - 0.10 - sep) - 1.0 * dsep
    dam, ddam = q[2] - q[1], w[2] - w[1]
    t_arm = _muscle(p[2], p[7], vm[2], t, ddam) + 400.0 * max(0.0, dam0 - 0.05 - dam) - 1.0 * ddam
    r, dr = q[3], w[3]
    f_r = _muscle(p[3], p[8], vm[3], t, dr) - 3000.0 * max(0.0, r - 0.62) + 3000.0 * max(0.0, rad0 - 0.03 - r) \
        - 30.0 * dr
    lag, dlag = q[4] - q[2], w[4] - w[2]
    t_bat = _muscle(p[4], p[9], vm[4], t, dlag) + 60.0 * max(0.0, lag0 - 0.05 - lag) - 0.1 * dlag
    out = np.empty(5)
    out[0] = (t_hip - t_tor) / ih
    out[1] = (t_tor - t_arm) / it
    k = 0.5  # the arms' centre sits half way to the hands
    d = q[4] - q[2]
    cd, sd = cos(d), sin(d)
    # unknowns: arm angle, reach, bat angle
    m = np.empty((3, 3))
    m[0, 0] = ia + (ma * k * k + mb) * r * r
    m[0, 1] = m[1, 0] = 0.0
    m[1, 1] = ma * k * k + mb
    m[2, 2] = ib + mb * lb * lb
    m[0, 2] = m[2, 0] = mb * r * lb * cd
    m[1, 2] = m[2, 1] = -mb * lb * sd
    b = np.empty(3)
    b[0] = t_arm - t_bat - 2 * (ma * k * k + mb) * r * dr * w[2] + mb * r * lb * sd * w[4] ** 2 \
        - g * (ma * k + mb) * r * cos(q[2])
    b[1] = f_r + (ma * k * k + mb) * r * w[2] ** 2 + mb * lb * cd * w[4] ** 2 - g * (ma * k + mb) * sin(q[2])
    b[2] = t_bat - mb * lb * (2 * dr * w[2] * cd + r * w[2] ** 2 * sd) - g * mb * lb * cos(q[4])
    # radial centripetal term of the hands acts on the bat through sd, tangential through cd
    x = np.linalg.solve(m, b)
    out[2], out[3], out[4] = x[0], x[1], x[2]
    return out


@njit(cache=True)
def _clock(turn, usual):
    """The time at which this player's usual shoulders reach this turn (10 ms grid, straight lines past the ends)."""
    n = len(usual)
    if turn <= usual[0]:
        return (turn - usual[0]) / (usual[1] - usual[0]) * 0.01
    for i in range(1, n):
        if turn <= usual[i]:
            return (i - 1 + (turn - usual[i - 1]) / (usual[i] - usual[i - 1])) * 0.01
    return (n - 1 + (turn - usual[n - 1]) / (usual[n - 1] - usual[n - 2])) * 0.01


@njit(cache=True)
def run(q0, w0, p, c, contact_bat, ss, usual):
    """Swing until the bat reaches contact_bat. Returns peak sweet-spot speed (m/s), time, path every 10 ms.

    usual: the player's average shoulder turn every 10 ms. When it has 2 or more entries the muscles are cued by how
    far the shoulders have turned (feel); with an empty array they are cued by the clock.
    """
    q, w, t = q0.copy(), w0.copy(), 0.0
    path = np.full((int(T_MAX / 0.01) + 2, 5), np.nan)
    path[0] = q
    n, best = 0, 0.0
    while t < T_MAX:
        by_turn = len(usual) > 1
        a1 = _acc(_clock(q[1], usual) if by_turn else t, q, w, p, c)
        qm, wm = q + 0.5 * DT * w, w + 0.5 * DT * a1
        a2 = _acc(_clock(qm[1], usual) if by_turn else t + 0.5 * DT, qm, wm, p, c)
        q, w = q + DT * wm, w + DT * a2
        t += DT
        n += 1
        if n % 20 == 0:
            path[n // 20] = q
        d = q[4] - q[2]
        vt = q[3] * w[2] * cos(d) - w[3] * sin(d) + ss * w[4]
        vn = q[3] * w[2] * sin(d) + w[3] * cos(d)
        best = max(best, (vt * vt + vn * vn) ** 0.5)
        if q[4] >= contact_bat:
            return best, t, path
    return np.nan, t, path


def constants(mass, height, bat_mass, bat_len, tilt, state):
    """Body and bat inertia from size (ASSUMED shares of body mass) plus the launch gaps."""
    lb = 0.62 * bat_len - 0.12
    return np.array([0.0030 * mass * height**2, 0.0045 * mass * height**2, 0.10 * mass,
                     0.10 * mass * (0.10 * height) ** 2, bat_mass, bat_mass * (0.27 * bat_len) ** 2, lb,
                     9.81 * sin(tilt), state[1] - state[0], state[2] - state[1], state[3], state[4] - state[2]])
