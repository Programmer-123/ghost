"""reference.virtual_watch: a known forearm spin comes back within 2%, on either wrist, and checks against a watch."""

from __future__ import annotations

import numpy as np
import pytest

from reference.mirror import mirror_swing
from reference.synth import synthetic_swing
from reference.tests.helpers import watch_from
from reference.virtual_watch import (VirtualWatchError, clock_from_sync, compare_to_watch, virtual_watch,
                                     virtual_watch_points, watch_axes)
from sync.clocks import ClockFit

FPS = 240.0
ARM = {"R": (14, 16, 20, 18), "L": (13, 15, 19, 17)}  # elbow, wrist, index, pinky


def _rotate(v: np.ndarray, axis: np.ndarray, ang: float) -> np.ndarray:
    return v * np.cos(ang) + np.cross(axis, v) * np.sin(ang) + axis * (axis @ v) * (1 - np.cos(ang))


def spinning_arm(hand: str, roll_dps: float, swing_dps: float = 0.0, flex_dps: float = 0.0, dev_dps: float = 0.0,
                 seconds: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """A forearm lying flat, turning about the vertical at swing_dps, rolling (pronation +) at roll_dps, and the
    hand bending at the wrist: flexing about the forearm's radial axis at flex_dps, then bending sideways about
    the hand's own back-of-hand axis at dev_dps (the ISB wrist order). The knuckles sit as MediaPipe's do: the
    index one further down the hand than the pinky one, and their midpoint off the hand's middle."""
    t = np.arange(0.0, seconds, 1.0 / FPS)
    P = np.full((len(t), 33, 3), np.nan)
    up = np.array([0.0, 1.0, 0.0])
    s = 1.0 if hand == "R" else -1.0
    for i, ti in enumerate(t):
        a = np.radians(swing_dps) * ti
        f = np.array([np.cos(a), 0.0, np.sin(a)])  # elbow to wrist
        radial = _rotate(np.cross(up, f), f, -s * np.radians(roll_dps) * ti)  # pronation turns about -f (right arm)
        back = np.cross(f, radial)  # square to the hand's plane
        flex, dev = np.radians(flex_dps) * ti, np.radians(dev_dps) * ti
        hand_dir = _rotate(_rotate(f, back, dev), radial, flex)
        hand_side = _rotate(_rotate(radial, back, dev), radial, flex)
        el, wr = np.zeros(3), 0.27 * f
        idx, pk = wr + 0.085 * hand_dir + 0.025 * hand_side, wr + 0.075 * hand_dir - 0.035 * hand_side
        for j, p in zip(ARM[hand], (el, wr, idx, pk)):
            P[i, j] = p
    return P, t


@pytest.mark.parametrize("hand", ["R", "L"])
@pytest.mark.parametrize("smooth_ms", [0.0, 20.0])
def test_a_known_forearm_spin_comes_back_within_2_percent(hand, smooth_ms):
    P, t = spinning_arm(hand, roll_dps=1500.0)
    vw = virtual_watch_points(P, t, hand, smooth_ms=smooth_ms)
    mid = slice(8, -8)
    assert np.median(vw.roll_rate_dps[mid]) == pytest.approx(1500.0, rel=0.02)  # pronation is + on either wrist
    assert np.max(np.abs(vw.gyro_dps[mid, 1:])) < 0.02 * 1500.0
    assert vw.roll_deg[-1] == pytest.approx(1500.0 * (t[-1] - t[0]), rel=0.03 if smooth_ms else 0.005)


@pytest.mark.parametrize("hand", ["R", "L"])
def test_the_spin_comes_back_while_the_whole_arm_swings_round(hand):
    P, t = spinning_arm(hand, roll_dps=1500.0, swing_dps=600.0)
    vw = virtual_watch_points(P, t, hand)
    mid = slice(8, -8)
    assert np.median(vw.roll_rate_dps[mid]) == pytest.approx(1500.0, rel=0.02)
    # The swing is about an axis across the forearm, so it shows on y and z, never on x.
    assert np.median(np.linalg.norm(vw.gyro_dps[mid, 1:], axis=1)) == pytest.approx(600.0, rel=0.02)


@pytest.mark.parametrize("hand", ["R", "L"])
@pytest.mark.parametrize("flex_dps,dev_dps", [(300.0, 0.0), (-300.0, 0.0), (0.0, 300.0), (300.0, 200.0)])
def test_bending_the_hand_at_the_wrist_is_not_roll(hand, flex_dps, dev_dps):
    P, t = spinning_arm(hand, roll_dps=0.0, flex_dps=flex_dps, dev_dps=dev_dps, seconds=0.2)  # up to 60 degrees
    vw = virtual_watch_points(P, t, hand, smooth_ms=0.0)
    assert np.max(np.abs(vw.roll_rate_dps[2:-2])) < 1.0


def test_roll_still_comes_back_while_the_wrist_bends():
    P, t = spinning_arm("R", roll_dps=1500.0, flex_dps=300.0, dev_dps=200.0, seconds=0.2)
    vw = virtual_watch_points(P, t, "R", smooth_ms=0.0)
    assert np.median(vw.roll_rate_dps[4:-4]) == pytest.approx(1500.0, rel=0.02)


def test_the_watch_axes_follow_the_crown_right_rule():
    P, t = spinning_arm("R", roll_dps=0.0, seconds=0.05)
    x, y, z = np.moveaxis(watch_axes(P, "R")[0], -1, 0)
    f = P[0, 16] - P[0, 14]
    assert x @ f < 0  # right wrist: x runs to the elbow
    PL, _ = spinning_arm("L", roll_dps=0.0, seconds=0.05)
    xl = watch_axes(PL, "L")[0][:, 0]
    assert xl @ (PL[0, 15] - PL[0, 13]) > 0  # left wrist: x runs to the hand
    assert np.allclose(np.cross(x, y), z)


def test_a_mirrored_copy_reads_like_the_right_hander_it_became():
    left = synthetic_swing(hand="L")
    as_right = mirror_swing(left, "L")
    a, b = virtual_watch(left, "L"), virtual_watch(as_right, "R")
    ok = np.isfinite(a.roll_rate_dps) & np.isfinite(b.roll_rate_dps)
    assert np.allclose(a.roll_rate_dps[ok], b.roll_rate_dps[ok], atol=1e-6)
    assert np.allclose(a.speed_dps[ok], b.speed_dps[ok], atol=1e-6)


def test_a_crown_left_watch_is_refused_until_checked():
    P, t = spinning_arm("R", roll_dps=100.0, seconds=0.1)
    with pytest.raises(ValueError, match="crown"):
        virtual_watch_points(P, t, "R", crown="left")


def test_the_virtual_watch_agrees_with_a_watch_that_read_the_same_arm():
    swing = synthetic_swing(t_contact_s=12.0)
    rec, fit = watch_from(swing)
    out = compare_to_watch(swing, rec, fit, t_contact_s=12.0, smooth_ms=0.0)
    assert out["correlation"] > 0.99 and out["roll_rate_correlation"] > 0.99
    assert abs(out["peak_dt_ms"]) < 3.0
    assert out["peak_ratio"] == pytest.approx(1.0, abs=0.03)
    assert out["label"] == "MOCK"  # the made-up swing says MOCK
    assert out["n_samples"] > 100


def test_a_late_watch_shows_as_a_peak_time_difference():
    swing = synthetic_swing(t_contact_s=12.0)
    rec, fit = watch_from(swing, shift_s=0.020)
    out = compare_to_watch(swing, rec, fit, t_contact_s=12.0, smooth_ms=0.0)
    assert out["peak_dt_ms"] == pytest.approx(-20.0, abs=3.0)  # virtual minus real


def test_the_clock_fit_can_come_from_a_sync_json():
    swing = synthetic_swing(t_contact_s=12.0)
    rec, fit = watch_from(swing)
    sync = {"label": "MEASURED", "offset_s": fit.offset_s, "drift_ppm": fit.drift_ppm, "rms_ms": 1.0, "n_impacts": 20}
    out = compare_to_watch(swing, rec, sync, t_contact_s=12.0, smooth_ms=0.0)
    assert out["correlation"] > 0.99
    assert clock_from_sync(sync).to_watch(10.0) == pytest.approx(fit.to_watch(10.0))
    with pytest.raises(VirtualWatchError, match="no clock fit"):
        clock_from_sync({"label": "MEASURED", "error": "no knocks matched"})


def test_compare_refuses_a_mirrored_copy_and_a_window_with_no_watch():
    swing = synthetic_swing(t_contact_s=12.0)
    rec, fit = watch_from(swing)
    with pytest.raises(VirtualWatchError, match="mirrored"):
        compare_to_watch(mirror_swing(swing, "R"), rec, fit, t_contact_s=12.0)
    far = ClockFit(offset_s=500.0, drift_ppm=0.0, drift_fitted=False, x_mean=0.0, sxx=0.0, sigma_s=0.0, n=1)
    with pytest.raises(VirtualWatchError, match="both watches"):
        compare_to_watch(swing, rec, far, t_contact_s=12.0)
