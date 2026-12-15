"""The finder on rendered clips (MOCK): a clear bounce at 60 and 240 fps, honest failures, the ball's track for a
failure's why, and a smoke test on chosen seeds (the bars are python -m bounce.validate --synthetic). Owner: aryan."""

from __future__ import annotations

import numpy as np

from bounce import floor as fl
from bounce import synth, validate
from bounce.finder import HitIn, measure_clip
from bounce.tests.test_registration_and_wall import assert_unchanged
from bounce.tests.test_tracks240 import assert_as_before


def _find(sc, t_wall=None):
    pts, lines = fl.parse_clicks(sc.clicks)
    fm = fl.solve_clicks(pts, lines, synth.W_PX, synth.H_PX, from_session=False)
    hits = [HitIn("mock", sc.t_wall_heard if t_wall is None else t_wall, sc.t_floor_heard)]
    out, info = measure_clip(None, sc.clock, hits, fm, synth.reader_for(sc.frames),
                             wall_xyz=np.array(synth.TARGET_WALL), keep_tiles=True)
    return out[0], info


def test_clear_bounce_at_60_fps_is_found_within_the_bar_and_its_unc():
    sc = synth.make_scene(1, 60.0)
    assert sc.clear
    b, info = _find(sc)
    assert b.found, b.why
    el, ew = b.court_xz[1] - sc.bounce_xz[1], b.court_xz[0] - sc.bounce_xz[0]
    assert abs(el) <= 0.15 and abs(ew) <= 0.08
    assert abs(el) <= b.unc_y_m and abs(ew) <= b.unc_x_m
    assert abs(b.t_bounce_s - sc.t_bounce) < 1.5 / 60
    assert b.tiles and b.frame in b.tiles
    assert info["fps"] == 60.0


def test_no_ball_no_bounce_and_a_wall_time_outside_the_video():
    sc = synth.make_scene(1, 60.0)
    sc.frames[:] = sc.frames[0]  # a still court: nothing moves
    b, _ = _find(sc)
    assert not b.found and b.why == "no ball track after the wall"
    b2, _ = _find(synth.make_scene(1, 60.0), t_wall=sc.t_wall + 60.0)
    assert not b2.found and "outside the video" in b2.why


def test_smoke_on_chosen_clear_seeds_at_075_not_the_bars():
    """A smoke test on seeds chosen because they are clear and were found (threshold 0.75): it shows the pipeline
    runs end to end, not the found rate. The bars are python -m bounce.validate --synthetic."""
    res = {(s, fps): validate.clip_result(s, fps) for s, fps in ((2, 60.0), (11624, 60.0), (4, 60.0), (5, 60.0),
                                                                  (100, 240.0))}
    sets = {fps: [o for (_, f), (o, _) in res.items() if f == fps] for fps in (60.0, 240.0)}
    s60 = validate.stats(sets[60.0], 0.15, 0.08)
    assert s60["clear"] >= 3 and s60["found_ok"] / s60["clear"] >= 0.75
    s240 = validate.stats(sets[240.0], 0.05, 0.05)
    assert s240["clear"] == 1 and s240["found_ok"] == 1 and s240["coverage_share"] == 1.0
    for key in ((2, 60.0), (100, 240.0)):  # bounce2: the positions are those before it (test_registration_and_wall)
        assert_unchanged(key, res[key][1])
    for key in ((2, 60.0), (4, 60.0), (5, 60.0), (100, 240.0)):  # bounce240: exactly as before it
        assert_as_before(key, res[key][1])
    # bounce240's one-ball rule (clip 11624, clear): a faint track 500 px from the ball kinked 0.45 s before the
    # ball's own bounce and the code before claimed it, 3.4 m off; the ball's own track runs through that time, so
    # the kink is dropped and the ball's bounce is found within V1's bar. (Seed 3, which this test rendered before,
    # is now refused by the away-shown test, a cost stated in BOUNCE.md; it was swapped out to keep the time budget.)
    o, b = res[(11624, 60.0)]
    assert o.clear and b.found, b.why
    assert len(b.not_ball) == 1 and b.not_ball[0]["t_s"] < b.t_bounce_s - 0.3
    assert abs(o.err_len) <= 0.15 and abs(o.err_wid) <= 0.08  # type: ignore[arg-type]


def test_the_failure_why_reads_the_ball_track_not_any_longest_track():
    from bounce.finder import _ball_track
    from measure.wall_point import Cand

    def tr(k0, n, y0=500.0, vy=10.0):
        return [Cand(k, k / 60.0, 300.0, y0 + vy * (k - k0), 50.0) for k in range(k0, k0 + n)]

    ball, junk = tr(0, 12), tr(20, 30)  # the junk track is longer but starts long after the wall's return
    got, note = _ball_track([junk, ball], 0.0, 1 / 60.0)
    assert got is ball and note == ""
    got, note = _ball_track([junk], 0.0, 1 / 60.0)
    assert got is junk and "longest" in note
