"""The third review round (bounce240, MOCK): a kink is claimed only on what can be the ball. Owner: aryan.

The incoming arc must be shown to move away from the front wall, a fainter track's kink while the ball's own track
runs elsewhere is not the ball's, and a bounce whose ball leaves the frame within the frames the fit needs is
refused."""

from __future__ import annotations

import numpy as np

from bounce import finder, fit
from bounce.tests.test_fit import CAM, _track
from measure.wall_point import Cand

# The code's output before bounce240 (main d162007), recorded with that code before any bounce240 change: on these
# clips the bounce, its time, frame, pixel and stated unc must stay exactly the same. (2, 4 and 5 at 60 fps and 100 at
# 240 are checked inside test_finder's smoke test, which renders them anyway; 1 at 120 in test_registration_and_wall.)
# Seed 3 at 60 fps was found before, at (2.162, 3.856) with unc (0.029, 0.119): it is now refused, a cost of the
# away-shown test stated in BOUNCE.md. Clip 12425 (240 fps, where the ball's track runs onto still spots before its
# bounce) keeps this output too: checked by rendering it once in this round and in the probe's replay, not here, to keep
# the package's tests within their time budget; the synthetic one-ball test below covers its case (the track from the
# wall's return ends before the kink's time, so nothing is dropped).
HEAD = {  # (seed, fps): t_bounce_s, frame, px, bounce_x_m, bounce_y_m, court_xz, unc_x_m, unc_y_m
    (4, 60.0): (5.6073, 40, [781.2, 331.0], 0.78, 4.691, [5.62, 4.691], 0.032, 0.079),
    (5, 60.0): (5.74982, 49, [826.8, 390.6], 0.867, 5.374, [5.533, 5.374], 0.031, 0.096),
    (2, 60.0): (5.63545, 41, [834.0, 341.6], 0.987, 5.07, [5.413, 5.07], 0.035, 0.136),
    (1, 120.0): (5.66413, 84, [818.8, 439.6], 0.72, 6.511, [5.68, 6.511], 0.032, 0.071),
    (100, 240.0): (5.58938, 144, [816.2, 354.5], 0.577, 5.575, [5.823, 5.575], 0.021, 0.051),
}


def assert_as_before(key: tuple[int, float], b) -> None:
    assert b.found, b.why
    got = (b.t_bounce_s, b.frame, b.px, b.bounce_x_m, b.bounce_y_m, b.court_xz, b.unc_x_m, b.unc_y_m)
    assert got == HEAD[key]


def test_the_incoming_arc_must_be_shown_to_move_away_from_the_front_wall(monkeypatch):
    t, uv = _track(60.0)
    a = fit.fit_bounce(CAM, t, uv, 0.0)
    assert a is not None
    t_cross = -(a.theta[1] - fit.BALL_R_M) / a.theta[4]
    assert fit.from_the_wall(a, t_cross, fit.PX_FLOOR ** 2) == ""  # 9 m/s off the wall, tightly fixed: kept
    loose = fit.Arcs(a.t0, a.theta.copy(), a.ssr, a.n_before, a.n_after, a.cov_unit * 400.0, a.resid)
    sd_vz = float(np.sqrt(loose.cov_unit[4, 4] * fit.PX_FLOOR ** 2))
    assert loose.theta[4] < fit.COVER_K * sd_vz  # the same arc fixed 20 times worse: its direction is not shown
    assert "not shown to move away" in fit.from_the_wall(loose, t_cross, fit.PX_FLOOR ** 2)
    monkeypatch.setattr(fit, "AWAY_SHOWN", False)  # the test before bounce240 only refused a shown wrong way
    assert fit.from_the_wall(loose, t_cross, fit.PX_FLOOR ** 2) == ""


def _tr(k0: int, n: int, dark: float, x0: float = 300.0, vx: float = 4.0) -> list[Cand]:
    return [Cand(k, k / 240.0, x0 + vx * (k - k0), 200.0 + 0.1 * (k - k0) ** 2, dark) for k in range(k0, k0 + n)]


def _kink(k_lo: int, k0: float, k_hi: int) -> fit.Kink:
    t = np.arange(k_lo, k_hi + 1) / 240.0
    return fit.Kink(k0 / 240.0, 50.0, None, t, np.zeros((len(t), 2)), 0.25)  # type: ignore[arg-type]


def test_one_ball_a_fainter_track_is_not_the_ball_while_the_ball_runs_elsewhere():
    own, spot = _tr(0, 200, 130.0), _tr(90, 15, 45.0, x0=700.0, vx=0.2)
    got = finder._wall_return_track([spot, own], 0.0, 1 / 240)
    assert got is own  # the longest track seen from the wall's return
    k = _kink(92, 100.0, 104)
    assert finder._seen_elsewhere(own, spot, k)  # the ball is elsewhere before and after the spot's kink
    assert not finder._seen_elsewhere(spot, own, k)  # never the other way: the ball's track is darker
    assert not finder._seen_elsewhere(_tr(0, 95, 130.0), spot, k)  # the ball's track ends before the kink's time
    # (as clip 12425: the track from the wall's return runs onto still spots and ends; the ball's bounce on a later
    # track is kept. End to end, clip 11624's drop is checked in test_finder's smoke test.)
    assert finder._wall_return_track([spot], 0.0, 1 / 240) is None  # nothing seen from the wall's return: no rule


def _arcs_at(px: tuple[float, float], v1: list[float], v2: list[float]) -> fit.Arcs:
    B = CAM.on_plane(np.array([px]), fit.BALL_R_M)[0]
    theta = np.array([B[0], B[2], *v1, *v2])
    return fit.Arcs(0.0, theta, 0.0, 6, 6, np.eye(8), np.zeros((12, 2)))


def test_a_bounce_whose_ball_leaves_the_frame_within_the_fits_reach_is_refused():
    v1, v2 = [3.0, -5.0, 8.0], [2.4, 2.0, 6.0]
    a = _arcs_at((940.0, 420.0), v1, v2)
    after = CAM.project(a.B + np.array(v2) * fit.MIN_SIDE / 60.0)[0]
    assert after[0] > CAM.width - 1  # set-up: moving right, the ball is out of the frame 3 frames after
    why = finder._at_the_edge(CAM, a, 1 / 60.0)
    assert "leaves the frame" in why and "after" in why
    assert finder._at_the_edge(CAM, _arcs_at((480.0, 420.0), v1, v2), 1 / 60.0) == ""  # the same bounce mid-frame
    assert finder._at_the_edge(CAM, _arcs_at((957.0, 300.0), v1, v2), 1 / 240.0) != ""  # the ball cut at the bounce
