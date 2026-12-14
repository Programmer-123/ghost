"""The two-arc bounce fit on exact and noisy tracks, its physics and its F test (MOCK). Owner: aryan."""

from __future__ import annotations

import numpy as np

from bounce import fit
from bounce.camera import Camera, focal_from_fov, look_at

C = np.array([4.0, 1.4, 9.5])
CAM = Camera(focal_from_fov(960, 540, 64.0), 479.5, 269.5, look_at(C, np.array([3.2, 0.0, 3.4])), C, 960, 540)
B = np.array([5.3, fit.BALL_R_M, 6.2])
V1, V2 = np.array([0.3, -4.0, 9.0]), np.array([0.24, 1.7, 7.0])


def _track(fps: float, noise: float = 0.0, seed: int = 0, bounce: bool = True) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(-int(0.15 * fps), int(0.15 * fps) + 1) / fps + 0.3 / fps
    pre = (t < 0)[:, None] | (not bounce)
    X = np.where(pre, B + V1 * t[:, None], B + V2 * t[:, None]) + 0.5 * fit.G * t[:, None] ** 2
    return t, CAM.project(X) + np.random.default_rng(seed).normal(0, noise, (len(t), 2))


def test_exact_track_gives_the_bounce_back(monkeypatch):
    t, uv = _track(60.0)
    a = fit.fit_bounce(CAM, t, uv, 0.0)  # with the soft bounce-law prior: a small, intended pull
    assert a is not None and np.allclose(a.theta[:2], [B[0], B[2]], atol=1e-3)
    assert np.allclose(a.theta[2:], [*V1, *V2], atol=0.05)
    assert fit.physical(a) == ""
    monkeypatch.setattr(fit, "BOUNCE_PRIOR", False)
    a = fit.fit_bounce(CAM, t, uv, 0.0)  # without it the fit is exact
    assert a is not None and np.allclose(a.theta, [B[0], B[2], *V1, *V2], atol=1e-6)


def test_kink_search_and_fine_fit_at_60_and_240_fps():
    for fps, tol in ((60.0, 0.03), (240.0, 0.02)):
        t, uv = _track(fps, 0.7, seed=int(fps))
        kinks = fit.coarse_kinks(CAM, t, uv, 1 / fps, t[0], t[-1])
        assert kinks and abs(kinks[0].t0) <= 1 / fps
        fn = fit.fine_fit(CAM, kinks[0], 1 / fps)
        assert fn is not None
        assert abs(fn.arcs.theta[0] - B[0]) < tol and abs(fn.arcs.theta[1] - B[2]) < tol
        assert np.all(fn.fit_sd > 0) and np.all(fn.fit_sd < 0.05)


def test_no_bounce_no_kink():
    t, uv = _track(120.0, 0.7, bounce=False)
    assert fit.coarse_kinks(CAM, t, uv, 1 / 120, t[0], t[-1]) == []


def test_physics_rejects_what_a_drive_cannot_do():
    t, uv = _track(60.0)
    a = fit.fit_bounce(CAM, t, uv, 0.0)
    assert a is not None
    slow = fit.Arcs(a.t0, a.theta.copy(), a.ssr, a.n_before, a.n_after, a.cov_unit, a.resid)
    slow.theta[3] = -1.0  # falling at 1 m/s: a player's edge, not a ball off the front wall
    assert "falling" in fit.physical(slow)
    fast = fit.Arcs(a.t0, a.theta.copy(), a.ssr, a.n_before, a.n_after, a.cov_unit, a.resid)
    fast.theta[7] = 20.0
    assert "faster" in fit.physical(fast)
    out = fit.Arcs(a.t0, a.theta.copy(), a.ssr, a.n_before, a.n_after, a.cov_unit, a.resid)
    out.theta[0] = 7.5
    assert "outside" in fit.physical(out)


def test_floor_sound_prior_moves_the_time_but_not_off_the_data():
    t, uv = _track(60.0, 0.7, seed=5)
    k = fit.coarse_kinks(CAM, t, uv, 1 / 60, t[0], t[-1])[0]
    free = fit.fine_fit(CAM, k, 1 / 60)
    pulled = fit.fine_fit(CAM, k, 1 / 60, prior=(free.arcs.t0 + 0.6 / 60, 1 / 60))
    assert free is not None and pulled is not None and pulled.prior_used
    assert free.arcs.t0 <= pulled.arcs.t0 <= free.arcs.t0 + 0.6 / 60 + 1e-9


def test_time_share_has_a_frame_interval_floor():
    """Post hoc (after review): the chi^2 band can be narrower than the 0.1-frame grid, so the time share is at least
    |dB/dt0| dt / sqrt(12), never 0."""
    for fps in (60.0, 240.0):
        t, uv = _track(fps, 0.7, seed=int(fps))
        k = fit.coarse_kinks(CAM, t, uv, 1 / fps, t[0], t[-1])[0]
        fn = fit.fine_fit(CAM, k, 1 / fps)
        assert fn is not None
        assert np.all(fn.frame_floor > 0) and np.all(fn.b_spread >= fn.frame_floor)
        assert np.all(fn.b_spread >= fn.band_spread)
        # the floor is about the ball's speed along the floor times a uniform frame's sd
        speed = np.abs(0.5 * (V1 + V2))[[0, 2]]
        assert np.all(fn.frame_floor < 3 * speed / fps / np.sqrt(12) + 1e-3)
