"""Pieces and the rally chain (SPEC 4.3) on a ball drawn from parabolas through the design camera. Owner: aryan."""

from __future__ import annotations

import numpy as np

from rallytrack import camera as cm
from rallytrack import detect as dt
from rallytrack import events as evm
from rallytrack import link as lk
from rallytrack.sport import TENNIS

FPS = 60.0
R = TENNIS.radius_m
G = np.array([0.0, 0.0, -9.81])
# hit, bounce, hit, bounce, hit: (time s, x, y, z)
KNOTS = [(0.00, 0.5, -0.5, 1.0), (0.95, 1.0, 18.0, R), (1.30, 1.5, 22.5, 0.9), (2.25, 0.0, 6.0, R),
         (2.70, -0.5, 0.2, 1.0)]


def _path(knots: list[tuple[float, float, float, float]], t: np.ndarray) -> np.ndarray:
    out = np.full((len(t), 3), np.nan)
    for (t0, *p0), (t1, *p1) in zip(knots[:-1], knots[1:]):
        p0, p1 = np.array(p0), np.array(p1)
        D = t1 - t0
        v0 = (p1 - p0) / D - 0.5 * G * D
        m = (t >= t0) & (t < t1)
        tau = (t[m] - t0)[:, None]
        out[m] = p0 + v0 * tau + 0.5 * G * tau * tau
    return out


def _cands(cam: cm.Camera, knots, t0: float = 0.0, t1: float | None = None, skip: tuple[int, ...] = (),
           rng: np.random.Generator | None = None, jitter: float = 0.15):
    t1 = knots[-1][0] if t1 is None else t1
    stamps = np.arange(0.0, knots[-1][0] + 0.5, 1.0 / FPS)
    k = np.flatnonzero((stamps >= t0) & (stamps < t1))
    k = np.array([q for q in k if q not in skip], int)
    uv = cam.project(_path(knots, stamps[k]))
    ok = np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
    k, uv = k[ok], uv[ok]
    if rng is not None:
        uv = uv + rng.normal(0, jitter, uv.shape)
    return stamps, k, uv


def _pieces(cam, stamps, f, uv):
    ppm = dt.px_per_m(cam)(uv[:, 0], uv[:, 1])
    return lk.pieces(f, uv[:, 0], uv[:, 1], stamps, ppm)


def test_one_clean_flight_is_one_piece():
    cam = cm.design_camera()
    stamps, f, uv = _cands(cam, KNOTS, 0.0, 0.94, rng=np.random.default_rng(1))
    ps = _pieces(cam, stamps, f, uv)
    assert len(ps) == 1 and len(ps[0]) == len(f)


def test_a_kink_splits_it():
    cam = cm.design_camera()
    stamps, f, uv = _cands(cam, KNOTS, 0.0, 1.28, rng=np.random.default_rng(2))
    ps = _pieces(cam, stamps, f, uv)
    assert len(ps) == 2
    assert abs(ps[0].t1 - 0.95) <= 2.0 / FPS and abs(ps[1].t0 - 0.95) <= 2.0 / FPS


def test_clutter_and_a_second_ball_are_dropped():
    cam = cm.design_camera()
    rng = np.random.default_rng(3)
    stamps, f, uv = _cands(cam, KNOTS, rng=rng)
    own = len(f)
    # a second ball (another court's, seen far off) at the same time, and clutter in every frame
    other = [(0.3, -9.0, 30.0, 1.0), (1.1, -8.0, 45.0, R), (1.5, -7.5, 48.0, 0.8)]
    _, f2, uv2 = _cands(cam, other, 0.3, 1.5, rng=rng)
    fc = np.repeat(np.arange(len(stamps)), 3)
    uvc = np.column_stack([rng.uniform(0, cam.width, len(fc)), rng.uniform(0, cam.height, len(fc))])
    F = np.r_[f, f2, fc]
    UV = np.vstack([uv, uv2, uvc])
    ps = _pieces(cam, stamps, F, UV)
    chs, _ = lk.chains(ps)
    assert len(chs) == 1
    idx = np.concatenate([p.idx for p in chs[0].pieces])
    assert np.all(idx < own)  # nothing from the second ball or the clutter
    assert len(idx) >= 0.9 * own


def test_a_three_frame_gap_is_bridged():
    cam = cm.design_camera()
    stamps, f, uv = _cands(cam, KNOTS, 0.0, 0.94, skip=(25, 26, 27), rng=np.random.default_rng(4))
    ps = _pieces(cam, stamps, f, uv)
    chs, _ = lk.chains(ps)
    assert len(chs) == 1
    assert sum(len(p) for p in chs[0].pieces) == len(f)


def test_the_chain_orders_hit_bounce_hit():
    cam = cm.design_camera()
    stamps, f, uv = _cands(cam, KNOTS, rng=np.random.default_rng(5))
    ps = _pieces(cam, stamps, f, uv)
    chs, _ = lk.chains(ps)
    assert len(chs) == 1
    ch = chs[0]
    assert all(a.t1 <= b.t0 for a, b in zip(ch.pieces[:-1], ch.pieces[1:]))
    t_s = stamps[f]
    sd = np.full(len(f), 0.3)
    rs = evm.rally_start(ch, t_s, uv, sd, cam, TENNIS, TENNIS.surface("hard"), 1.0 / FPS)
    kinds = [e.kind for e in rs.events]
    assert kinds == ["hit", "bounce", "hit", "bounce", "hit"][:len(kinds)] and len(kinds) >= 4
    tb = [e.t for e in rs.events if e.kind == "bounce"]
    assert abs(tb[0] - 0.95) < 0.01
