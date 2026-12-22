"""The MOCK world: same seed, same world; Inputs holds no truth; the planted ranges and laws; the list world's
centroid and find chance; the pixel windows. Owner: aryan."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from deliverytrack import camera as cm
from deliverytrack import core
from deliverytrack import pitch as pt
from deliverytrack import synth as sy

TRUTH_TYPES = (sy.Truth, sy.Delivery, sy.Box)


def _same(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return all(_same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if hasattr(a, "__dict__") and not isinstance(a, type):
        return type(a) is type(b) and _same(vars(a), vars(b))
    return a == b


def _walk(obj, seen=None):
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return
    seen.add(id(obj))
    yield obj
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v, seen)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk(v, seen)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            yield from _walk(getattr(obj, f.name), seen)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        for v in vars(obj).values():
            yield from _walk(v, seen)


@pytest.fixture(scope="module")
def spin_session():
    return sy.make_session(sy.VERDICT, core.session_seed(core.TEST_BASE, 0, "verdict", 2), "test-2", 2)


def test_same_seed_same_world(mock_session, regenerated):
    assert _same(mock_session[0], regenerated)


def test_inputs_hold_no_truth(mock_session):
    inputs, truth = mock_session
    names = {f.name for f in dataclasses.fields(inputs)}
    assert not names & {"cam", "deliveries", "truth", "d_clip", "t_ro", "shift", "frames", "seen", "params", "nets",
                        "marks", "kind"}
    for obj in _walk(inputs):
        assert not isinstance(obj, TRUTH_TYPES)
        assert not isinstance(obj, cm.Camera)  # the estimator solves its own camera from the clicks
    assert inputs.label == core.MOCK
    assert set(inputs.cand) == {"f", "u", "v", "area", "length", "strength"}  # nothing says which is the ball
    assert set(inputs.onsets) == {"t", "unc", "level"}  # nothing says which onset is which event
    assert truth.cam is not None and len(truth.deliveries) == sy.VERDICT.deliveries


def test_the_planted_ranges_hold(mock_session, spin_session):
    w = sy.VERDICT
    for inputs, truth in (mock_session, spin_session):
        for d in truth.deliveries:
            lo, hi = w.seam_kph if d.kind == "seam" else w.spin_kph
            assert lo - 0.5 <= d.speed_kph <= hi + 0.5
            assert d.arm == inputs.bowler_arm and d.side in pt.SIDES
            x0, y0 = pt.release_xy(d.arm, d.side)
            assert abs(d.p_release[0] - x0) < 5 * w.release_x_sd_m
            assert w.release_y_m[0] - 1e-9 <= d.p_release[1] <= w.release_y_m[1] + 1e-9
            assert d.t_release < d.t_pitch < d.t_end and d.p_pitch[2] == pytest.approx(pt.BALL_RADIUS_M, abs=1e-3)
            assert d.v_in[2] < 0 < d.v_out[2]
            assert d.contact in ("bat", "none") and (d.t_contact is not None) == (d.contact == "bat")
            if d.kind == "spin":
                assert w.turn_deg[0] <= abs(d.params["turn_deg"]) <= w.turn_deg[1]
            assert abs(d.params["c_lat"]) <= (w.swing_c if d.kind == "seam" else w.drift_c) + 1e-12
    assert mock_session[1].params["kind"] == "seam" and spin_session[1].params["kind"] == "spin"
    assert not mock_session[1].nets  # index 0 is an open pitch (odd indices are the nets)


def test_the_turf_law_is_not_a_constant_restitution():
    v = np.array([0.0, -30.0, -4.0])
    out = sy.turf_bounce(v, 0.55, 0.01, 0.1, 0.0)
    assert out[2] == pytest.approx(0.55 * 4.0) and out[1] == pytest.approx(-27.0)
    fast = sy.turf_bounce(np.array([0.0, -30.0, -9.0]), 0.55, 0.01, 0.1, 0.0)
    assert fast[2] / 9.0 < out[2] / 4.0  # a harder impact keeps less of its vertical speed
    turned = sy.turf_bounce(v, 0.55, 0.01, 0.1, math.radians(5.0))
    assert math.degrees(math.atan2(turned[0], -turned[1])) == pytest.approx(5.0, abs=1e-6)  # turned, speed kept
    assert math.hypot(turned[0], turned[1]) == pytest.approx(27.0)


def test_the_list_world_finds_by_its_law_and_its_centroids_have_its_sd(mock_session):
    inputs, truth = mock_session
    p = np.concatenate([fr["p"][fr["visible"]] for fr in truth.frames])
    got = np.concatenate([fr["found"][fr["visible"]] for fr in truth.frames])
    assert abs(float(got.sum() - p.sum())) <= 4.0 * math.sqrt(float((p * (1 - p)).sum())) + 1.0
    for fr in truth.frames:
        sig, _ = sy.law(fr["d"], fr["snr"], fr["streak"])
        assert np.allclose(sig, fr["sig"])


def test_sound_and_the_watch_are_planted_as_the_world_says(mock_session):
    inputs, truth = mock_session
    offs = np.asarray(truth.params["whip_offsets_s"]) * 1000.0
    assert np.all(np.abs(offs - sy.VERDICT.whip_offset_ms) < 5 * sy.VERDICT.whip_offset_sd_ms)
    assert inputs.watch is not None and inputs.sync is not None and inputs.sync["label"]
    assert sy.MISMATCH.whip_offset_ms == sy.VERDICT.whip_offset_ms + 2 * sy.VERDICT.whip_offset_sd_ms
    assert sy.MISMATCH.pitch_delay_ms == sy.VERDICT.pitch_delay_ms + 2 * sy.VERDICT.pitch_delay_sd_ms
    assert 0.0 < sy.VERDICT.pitch_heard < 0.5  # pitch sounds are heard on a low share only


def test_a_pixel_window_is_made_and_scored(mock_session):
    inputs, truth = mock_session
    picks = sy.window_pitches([mock_session], 1)
    assert picks and picks[0][0] == 0
    win = sy.render_window(inputs, truth, picks[0][1], np.random.default_rng(core.session_seed(core.TEST_BASE, 0,
                                                                                                "windows", 0)))
    assert win["frames"] and win["di"] == picks[0][1]
    for fr in win["frames"]:
        assert fr["found"] == (fr["err"] is not None) and fr["d"] > 0 and fr["sig"] > 0
    found = [fr for fr in win["frames"] if fr["found"]]
    assert found and max(math.hypot(*fr["err"]) for fr in found) < 3.0  # px: the detector sees the painted ball
