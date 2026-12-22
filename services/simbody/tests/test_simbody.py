"""Checks for the simulated bodies. Owner: aryan. All swings here are MOCK."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("scipy")

from simbody import body, evaluate, fit, predict  # noqa: E402
from simbody.data import Swing, split_users  # noqa: E402

C = body.constants(82.0, 1.83, 0.87, 0.85, 0.75, np.array([0.0, -0.5, -3.0, 0.36, 1.0]))
Q = np.array([0.4, 0.2, -2.0, 0.40, 2.6])
W = np.array([10.0, 9.0, 12.0, 0.8, 21.0])


def test_split_is_fixed_and_disjoint():
    dev, test = split_users(range(98))
    assert (len(dev), len(test)) == (33, 65) and not set(dev) & set(test)
    assert dev == split_users(list(range(98))[::-1])[0]


def test_arm_and_bat_match_mujoco():
    mj = pytest.importorskip("mujoco")
    _, _, ma, ia, mb, ib, lb, g = C[:8]
    # the arms' centre slides half as far as the hands: two slides tied by an equality would add solver error, so
    # check with the arm mass at the hands' half way point through a direct Lagrangian instead for the arm, and
    # let MuJoCo judge the hard part: a bat on a sliding, turning hand.
    xml = f"""<mujoco><option gravity="0 {-g} 0"/><compiler angle="radian"/><worldbody><body>
      <joint name="a" type="hinge" axis="0 0 1"/>
      <geom type="sphere" size="0.01" mass="1e-9" pos="0 0 0"/>
      <inertial pos="0 0 0" mass="1e-9" diaginertia="{ia} {ia} {ia}"/>
      <body><joint name="r" type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="1e-9"
      diaginertia="1e-9 1e-9 1e-9"/>
      <body><joint name="b" type="hinge" axis="0 0 1"/>
      <inertial pos="{lb} 0 0" mass="{mb}" diaginertia="{ib} {ib} {ib}"/></body></body></body></worldbody></mujoco>"""
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    d.qpos[:] = [Q[2], Q[3], Q[4] - Q[2]]
    d.qvel[:] = [W[2], W[3], W[4] - W[2]]
    c = C.copy()
    c[2] = 0.0  # no arm mass: the arm's own inertia stays
    c[8:12] = [-9.0, -9.0, 0.0, -9.0]  # slack tissue
    p = np.r_[np.zeros(5), np.zeros(5)]
    acc = body._acc(0.1, Q, W, p, c)
    d.qfrc_applied[:] = [-(W[2] - W[1]) * 1.0, -30.0 * W[3], -0.1 * (W[4] - W[2])]
    mj.mj_forward(m, d)
    want = [d.qacc[0], d.qacc[1], d.qacc[0] + d.qacc[2]]
    assert np.allclose(acc[2:], want, rtol=1e-5)


def test_arm_mass_term_matches_a_numeric_lagrangian():
    ma, ia, mb, ib, lb, g = C[2:8]

    def energy(q, w, sign):
        a, r, b = q
        da, dr, db = w
        vx = np.array([dr * np.cos(a) - r * da * np.sin(a), dr * np.sin(a) + r * da * np.cos(a)])
        vb = vx + lb * db * np.array([-np.sin(b), np.cos(b)])
        kin = 0.5 * ia * da**2 + 0.5 * ma * vx @ vx / 4 + 0.5 * mb * vb @ vb + 0.5 * ib * db**2
        pot = g * (ma * 0.5 * r * np.sin(a) + mb * (r * np.sin(a) + lb * np.sin(b)))
        return kin + sign * pot

    c = C.copy()
    c[8:12] = [-9.0, -9.0, 0.0, -9.0]
    q, w = Q[2:].copy(), W[2:].copy()
    acc = body._acc(0.1, Q, W, np.zeros(10), c)[2:]
    h = 1e-4

    def dl_dw(q, w):
        return np.array([(energy(q, w + h * e, -1) - energy(q, w - h * e, -1)) / (2 * h) for e in np.eye(3)])

    ddt = (dl_dw(q + h * w, w + h * acc) - dl_dw(q - h * w, w - h * acc)) / (2 * h)
    dq = np.array([(energy(q + h * e, w, -1) - energy(q - h * e, w, -1)) / (2 * h) for e in np.eye(3)])
    lag = W[4] - W[2]
    force = np.array([-(W[2] - W[1]) + 0.1 * lag, -30.0 * W[3], -0.1 * lag])
    assert np.allclose(ddt - dq, force, atol=1e-2)


def mock(rng, n_players=12, n=6):
    out = []
    for u in range(n_players):
        base = np.array([0.03, -0.5, -3.03, 0.36, 1.0]) + rng.normal(0, 0.03, 5) * [1, 1, 1, 0.2, 1]
        for i in range(n):
            q = base + rng.normal(0, 0.03, 5) * [1, 1, 1, 0.2, 1]
            w = np.array([9.0, 2.7, 4.1, 0.25, 4.8]) + rng.normal(0, 0.3, 5) * [1, 0, 1, 0.3, 1]
            end = np.array([1.6, 1.6, -0.55, 0.58, 4.9])
            path = q + (end - q) * np.linspace(0, 1, 16)[:, None] ** 2
            out.append(Swing(f"{u}_{i}", u, 66 + rng.normal(0, 1.5), 80.0, 1.8, 0.87, 0.85, q, w, path, end, 0.15,
                             0.73, 0.54, 0.8 + rng.normal(0, 0.05), 0.45 + rng.normal(0, 0.05)))
    return out


def test_features_round_trip():
    f = predict.features(Q, W)
    q, w = predict.from_features(f, W[1])
    assert np.allclose(q, Q) and np.allclose(w, W)


def test_a_fitted_body_swings_at_the_players_speed():
    ss = mock(np.random.default_rng(1), 1)
    pl = fit.fit(fit.average(ss), fit.START)
    assert abs(pl.speed_err) < 3.0
    weak = pl.params.copy()
    weak[:5] *= 0.7
    assert predict.speed(pl, pl.state, pl.rate, weak) < predict.speed(pl, pl.state, pl.rate)


def table(rng, scale, players=40, n=7):
    row = np.repeat(np.arange(players), n)
    x = rng.normal(0, 3, (len(row), 9))
    z = rng.normal(0, 1, (len(row), 2))
    slope = rng.normal(0.1, 0.1, (players, 9))
    t = evaluate.Table(x, z, np.zeros(len(row)), np.zeros(len(row)), np.zeros(len(row)), slope, row)
    t.y = x @ np.full(9, 0.1) + scale * evaluate.personal(t) + rng.normal(0, 1.0, len(row))
    return t


def test_the_personal_test_finds_a_planted_effect_and_stays_quiet_without_one():
    rng = np.random.default_rng(3)
    assert evaluate.permuted_p(*(lambda t: (t, t.y))(table(rng, 1.0)), n=200)[2] < 0.05
    quiet = [evaluate.permuted_p(t, t.y, n=60)[2] < 0.05 for t in (table(rng, 0.0) for _ in range(60))]
    assert np.mean(quiet) < 0.15


def test_nothing_else_imports_this_package():
    root = Path(__file__).resolve().parents[2]
    bad = []
    for f in root.glob("*/**/*.py"):
        if f.relative_to(root).parts[0] in ("simbody", ".venv"):
            continue
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            bad += [str(f) for n in names if n.split(".")[0] == "simbody"]
    assert not bad
