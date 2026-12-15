"""The second review round (bounce2, MOCK): the pixel registration part never moves a bounce, the wall rule, and
the "left the bottom" reading. Owner: aryan.

BEFORE holds the code's output before bounce2 (commit 5ce889e) on fixed clips at 60, 120 and 240 fps, recorded
before any bounce2 change; they must stay exactly the same. The 60 and 240 fps clips are checked inside
test_finder's smoke test, which renders them anyway (the package's tests must stay under 25 s)."""

from __future__ import annotations

import numpy as np

from bounce import fit
from bounce import floor as fl
from bounce import synth
from bounce.finder import HitIn, _left_bottom, measure_clip
from bounce.tests.test_fit import CAM, B, V1, _track
from measure.wall_point import Cand

BEFORE = {  # (seed, fps): t_bounce_s, frame, px, bounce_x_m, bounce_y_m, court_xz, unc_x_m, unc_y_m (5ce889e)
    (2, 60.0): (5.63545, 41, [834.0, 341.6], 0.987, 5.07, [5.413, 5.07], 0.034, 0.135),
    (1, 120.0): (5.66413, 84, [818.8, 439.6], 0.72, 6.511, [5.68, 6.511], 0.032, 0.07),
    (100, 240.0): (5.58938, 144, [816.2, 354.5], 0.577, 5.575, [5.823, 5.575], 0.021, 0.05),
}


def _run(seed: int, fps: float):
    sc = synth.make_scene(seed, fps)
    pts, lines = fl.parse_clicks(sc.clicks)
    fm = fl.solve_clicks(pts, lines, synth.W_PX, synth.H_PX, from_session=False)
    out, _ = measure_clip(None, sc.clock, [HitIn("m", sc.t_wall_heard, sc.t_floor_heard)], fm,
                          synth.reader_for(sc.frames), wall_xyz=np.array(synth.TARGET_WALL))
    return sc, out[0]


def assert_unchanged(key: tuple[int, float], b) -> None:
    t, frame, px, x, y, xz, ux, uy = BEFORE[key]
    assert b.found, b.why
    assert (b.t_bounce_s, b.frame, b.px, b.bounce_x_m, b.bounce_y_m, b.court_xz) == (t, frame, px, x, y, xz)
    reg = b.parts_cm["registration"]
    assert min(reg) > 0 and b.unc_x_m >= ux and b.unc_y_m >= uy  # a new part in quadrature: never smaller
    assert b.off_wall == []


def test_bounce_position_is_unchanged_at_120_fps():
    from bounce.tests.test_tracks240 import assert_as_before

    _, b = _run(1, 120.0)
    assert_unchanged((1, 120.0), b)
    assert_as_before((1, 120.0), b)  # and exactly as before bounce240


def test_registration_part_is_the_floor_shift_of_a_common_pixel_shift():
    """REG_PX times the floor point's shift per pixel of common shift: shifting the whole track by (1, 1) px moves
    the bounce by no more than the term's own Jacobian says."""
    t, uv = _track(240.0, 0.3, seed=3)
    k = fit.coarse_kinks(CAM, t, uv, 1 / 240, t[0], t[-1])[0]
    fn = fit.fine_fit(CAM, k, 1 / 240)
    assert fn is not None and np.all(fn.reg_sd > 0)
    cols = []
    for d in ((1.0, 0.0), (0.0, 1.0)):  # one-sided one-pixel shifts, not the code's central half-pixel ones
        moved = fit.fit_bounce(CAM, k.t, k.uv + np.array(d), fn.arcs.t0)
        assert moved is not None
        cols.append(moved.theta[:2] - fn.arcs.theta[:2])
    J = np.stack(cols, axis=1)
    assert np.allclose(fn.reg_sd, fit.REG_PX * np.sqrt((J ** 2).sum(axis=1)), rtol=0.02)
    # about the floor's own scale at the bounce (metres per pixel there), not a tiny fraction of it
    floor_j = fl.metres_per_px(CAM, CAM.project(fn.arcs.B))[0]
    assert np.all(fn.reg_sd > 0.3 * fit.REG_PX * np.sqrt((floor_j ** 2).sum(axis=1)))
    # no pixel of common shift is averaged away by more points: the term does not shrink with the track's length
    t2, uv2 = _track(240.0, 0.3, seed=3)
    assert np.allclose(fit.registration_sd(CAM, t2[::2], uv2[::2], fn.arcs), fn.reg_sd, rtol=0.1)


def test_wall_rule_keeps_a_ball_off_the_wall_and_drops_what_cannot_be():
    t, uv = _track(60.0)
    a = fit.fit_bounce(CAM, t, uv, 0.0)
    assert a is not None
    t_cross = -(B[2] - fit.BALL_R_M) / V1[2]  # when the incoming arc meets the front wall plane
    assert fit.from_the_wall(a, t_cross, fit.PX_FLOOR ** 2) == ""
    assert fit.from_the_wall(a, t_cross + 0.2, fit.PX_FLOOR ** 2) == ""  # drag: the ball left the wall earlier
    assert "beyond the front wall" in fit.from_the_wall(a, t_cross - 0.3, fit.PX_FLOOR ** 2)
    low = fit.Arcs(a.t0, a.theta.copy(), a.ssr, a.n_before, a.n_after, a.cov_unit, a.resid)
    low.theta[2:5] = [0.3, -2.6, 5.0]  # traced back 1 s it is 2.3 m under the floor: it had bounced already
    assert "below the floor" in fit.from_the_wall(low, -1.0, fit.PX_FLOOR ** 2)
    assert fit.from_the_wall(low, 0.05, fit.PX_FLOOR ** 2) == ""  # a wall moment after the kink: nothing to test
    back = fit.Arcs(a.t0, a.theta.copy(), a.ssr, a.n_before, a.n_after, a.cov_unit, a.resid)
    back.theta[4] = -9.0  # moving towards the front wall: not a ball coming off it
    assert "towards the front wall" in fit.from_the_wall(back, t_cross, fit.PX_FLOOR ** 2)


def test_a_racket_kink_after_an_unseen_floor_bounce_is_dropped():
    """A ball off the front wall at t = -0.45 s bounces out of sight at t = 0 (z = 4 m), rises at 3 m/s and falls
    onto strings held 4 cm above the floor, where it kinks like a floor bounce (falling at 2.9 m/s, rising after).
    The kink passes the floor bounce's physics, but traced back to the wall moment its arc is under the floor."""
    r, g = fit.BALL_R_M, fit.G
    v_after = np.array([0.3, 3.0, 4.0])
    t_r = (3.0 + np.sqrt(9.0 - 2 * 9.81 * (0.06 - r))) / 9.81  # when the centre is back down at 6 cm
    P = np.array([5.3, r, 4.0]) + v_after * t_r + 0.5 * g * t_r ** 2
    v_in = v_after + g * t_r
    v_out = np.array([0.75 * v_in[0], -0.4 * v_in[1], 0.75 * v_in[2]])
    t = t_r + (np.arange(-9, 10) + 0.3) / 60.0
    tau = (t - t_r)[:, None]
    X = np.where(tau < 0, P + v_in * tau, P + v_out * tau) + 0.5 * g * tau ** 2
    uv = CAM.project(X) + np.random.default_rng(4).normal(0, 0.5, (len(t), 2))
    k = fit.coarse_kinks(CAM, t, uv, 1 / 60, t[0], t[-1])[0]
    fn = fit.fine_fit(CAM, k, 1 / 60)
    assert fn is not None and abs(fn.arcs.t0 - t_r) < 1.5 / 60  # the racket's kink is found as a bounce
    assert fit.physical(fn.arcs, fn.sigma2) == ""
    assert "below the floor" in fit.from_the_wall(fn.arcs, -0.45, fn.sigma2)


def test_the_v5_seed_8_false_claim_is_dropped_by_the_wall_rule():
    """Clip 8611 (60 fps, the bounce below the frame): the track ran onto a still dark spot and a kink 3.2 m from the
    bounce was claimed. Its incoming arc would leave the front wall 7 m behind it at the wall moment."""
    sc, b = _run(8611, 60.0)
    assert sc.why == "bounce outside the frame"
    assert not b.found and "off the front wall" in b.why and len(b.off_wall) == 1


def test_left_the_bottom_allows_for_the_frames_the_linker_waits():
    def tr(y_end, vy):
        return [Cand(k, k / 60.0, 300.0, y_end - vy * (9 - k), 50.0) for k in range(10)]

    ball_px = 8.0
    assert _left_bottom(tr(540 - 50, 20.0), 540, ball_px)  # 6 balls up, 2.5 balls a frame down: gone in 3 frames
    assert not _left_bottom(tr(540 - 50, 2.0), 540, ball_px)  # slow: it would still be in the frame
    assert not _left_bottom(tr(540 - 10, -20.0), 540, ball_px)  # near the bottom but rising
