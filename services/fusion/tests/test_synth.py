"""fusion.synth: the simulator draws what its config says, and the same thing every time. Owner: aryan."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fusion import so3, synth
from fusion.config import ARM, BONES, L_WR, R_WR, SLOT, SOLVED, nominal_mounting, pronation_sign
from fusion.synth import SynthConfig, SynthError, make_swing

SOLVED_LIST = list(SOLVED)


@pytest.fixture(scope="module")
def swing() -> synth.SynthSwing:
    return make_swing(1)


def test_the_same_seed_gives_the_same_swing(swing: synth.SynthSwing) -> None:
    again = make_swing(1)
    assert np.array_equal(swing.times, again.times)
    assert np.array_equal(swing.joints, again.joints, equal_nan=True)
    assert np.array_equal(swing.watch.gyro, again.watch.gyro)
    other = make_swing(2)
    assert swing.t_contact != other.t_contact
    assert not np.allclose(swing.true_mounting, other.true_mounting)


def test_frames_are_laid_out_as_a_swing_file_lays_them_out(swing: synth.SynthSwing) -> None:
    gap = np.diff(swing.times)
    first, last = swing.full_rate
    assert np.allclose(gap[first:last], 1 / 240)
    assert np.allclose(gap[:first - 1], 4 / 240) and np.allclose(gap[last + 1:], 4 / 240)
    assert -0.6 <= swing.rel[0] < -0.58 and 0.38 < swing.rel[-1] <= 0.4
    assert -0.15 <= swing.rel[first] < -0.145 and 0.095 < swing.rel[last] <= 0.10
    assert 100 <= len(swing.times) <= 112
    assert swing.joints.shape == (len(swing.times), 33, 3)
    assert swing.label == "MOCK" and swing.watch.mock


def test_the_true_skeleton_has_bones_that_never_change(swing: synth.SynthSwing) -> None:
    P = swing.motion.joints(swing.rel)
    lengths = np.stack([np.linalg.norm(P[:, SLOT[a]] - P[:, SLOT[b]], axis=1) for a, b in BONES], axis=1)
    assert np.allclose(lengths, swing.motion.bone_lengths, atol=1e-12)
    assert np.all(swing.motion.bone_lengths > 0.1) and np.all(swing.motion.bone_lengths < 0.7)
    assert np.allclose(P[:, SLOT[23]] + P[:, SLOT[24]], 0.0, atol=1e-12)  # hip-centred, as a swing file is


def test_the_true_forearm_rotation_follows_the_forearm(swing: synth.SynthSwing) -> None:
    P, R = swing.motion.joints(swing.rel), swing.motion.forearm_R(swing.rel)
    arm = ARM[swing.hand]
    d = P[:, SLOT[arm["wr"]]] - P[:, SLOT[arm["el"]]]
    assert np.allclose(R[:, :, 0], d / np.linalg.norm(d, axis=1, keepdims=True), atol=1e-12)
    assert np.allclose(R @ np.swapaxes(R, -1, -2), np.eye(3), atol=1e-12)
    assert np.allclose(np.linalg.det(R), 1.0)


def test_the_true_turn_rate_is_the_rotation_differenced(swing: synth.SynthSwing) -> None:
    t = swing.rel[10:-10:7]
    h = 1e-5
    back = np.swapaxes(swing.motion.forearm_R(t), -1, -2)
    numeric = so3.log(back @ swing.motion.forearm_R(t + h)) / h
    rate = swing.motion.body_rate(t)
    assert np.allclose(rate, numeric, atol=2e-3 * np.abs(rate).max())


def test_the_true_velocities_are_the_joints_differenced(swing: synth.SynthSwing) -> None:
    t = swing.rel[5:-5:9]
    h = 1e-5
    numeric = (swing.motion.joints(t + h) - swing.motion.joints(t - h)) / (2 * h)
    assert np.allclose(swing.motion.velocities(t), numeric, atol=1e-4)


def test_the_gyro_is_the_true_rate_in_watch_axes_plus_bias() -> None:
    config = SynthConfig(gyro_noise_dps=0.0)
    swing = make_swing(4, config)
    truth = swing.motion.body_rate(swing.watch.t - swing.true_offset_s - swing.t_contact) @ swing.true_mounting
    limit = np.radians(config.gyro_range_dps)
    assert np.allclose(swing.watch.gyro, np.clip(truth + swing.true_bias, -limit, limit), atol=1e-12)
    assert np.linalg.norm(swing.true_bias) <= np.radians(config.gyro_bias_dps) + 1e-12
    assert abs(swing.true_offset_s) <= config.offset_max_s
    assert np.degrees(so3.angle_between(nominal_mounting("R"), swing.true_mounting)) <= config.mount_max_deg + 1e-9
    assert np.allclose(np.diff(swing.watch.t), 1 / config.gyro_hz)


def test_the_noise_has_the_sizes_the_config_asks_for() -> None:
    config = SynthConfig()
    errors, missing, outliers = [], [], []
    for seed in range(4):
        swing = make_swing(seed, config)
        error = swing.joints[:, SOLVED_LIST] - swing.motion.joints(swing.rel)
        errors.append(error[~swing.outlier & ~swing.missing])
        missing.append(swing.missing.mean())
        outliers.append(swing.outlier.mean())
        assert np.isnan(swing.joints[:, SOLVED_LIST][swing.missing]).all()
    error = np.concatenate(errors)
    assert np.allclose(error[:, :2].std(), config.sd_plane, rtol=0.05)
    assert np.isclose(error[:, 2].std(), config.sd_depth, rtol=0.05)
    assert abs(error.mean(axis=0)).max() < 0.003
    assert 0.02 <= np.mean(missing) <= 0.04 and 0.012 <= np.mean(outliers) <= 0.028


def test_variants_of_one_seed_share_everything_but_what_is_asked(swing: synth.SynthSwing) -> None:
    clean = make_swing(1, replace(SynthConfig(), outliers=0.0), base=swing)
    assert not clean.outlier.any()
    same = ~swing.outlier & ~swing.missing
    assert np.array_equal(clean.joints[:, SOLVED_LIST][same], swing.joints[:, SOLVED_LIST][same])
    thrown = swing.outlier & ~swing.missing
    moved = np.linalg.norm(swing.joints[:, SOLVED_LIST][thrown] - clean.joints[:, SOLVED_LIST][thrown], axis=1)
    assert thrown.any() and np.allclose(moved, SynthConfig().outlier_m)
    assert np.array_equal(clean.watch.gyro, swing.watch.gyro) and clean.motion is swing.motion
    with pytest.raises(SynthError):
        make_swing(2, SynthConfig(), base=swing)


def test_markov_depth_noise_carries_over_and_keeps_its_size() -> None:
    config = SynthConfig(markov_depth=True, outliers=0.0, missing=0.0)
    lag, size, plane_lag = [], [], []
    for seed in range(4):
        swing = make_swing(seed, config)
        first, last = swing.full_rate
        error = (swing.joints[:, SOLVED_LIST] - swing.motion.joints(swing.rel))[first:last + 1]
        depth, plane = error[..., 2], error[..., 0]
        lag.append(np.mean(depth[1:] * depth[:-1]) / np.mean(depth * depth))
        plane_lag.append(np.mean(plane[1:] * plane[:-1]) / np.mean(plane * plane))
        size.append(np.sqrt(np.mean(depth * depth)))
    assert abs(np.mean(lag) - config.markov_rho) < 0.04
    assert abs(np.mean(plane_lag)) < 0.06
    assert np.isclose(np.mean(size), config.sd_depth, rtol=0.15)


def test_a_left_hander_is_the_right_hander_in_a_mirror() -> None:
    right, left = make_swing(5, SynthConfig(hand="R")), make_swing(5, SynthConfig(hand="L"))
    t = np.linspace(-0.3, 0.2, 7)
    R, L = right.motion.joints(t), left.motion.joints(t)
    swapped = [SLOT[j + 1] if j % 2 else SLOT[j - 1] for j in SOLVED]  # 11 <-> 12, 13 <-> 14, ...
    assert np.allclose(L, R[:, swapped] * np.array([-1.0, 1.0, 1.0]), atol=1e-12)
    assert left.hand == "L" and np.isclose(left.peak_wrist_speed, right.peak_wrist_speed)
    speed = np.linalg.norm(left.motion.velocities(t), axis=2).max(axis=0)
    assert speed[SLOT[L_WR]] > 1.5 * speed[SLOT[R_WR]]  # the racket is in the left hand
    mine, theirs = left.motion.body_rate(t), right.motion.body_rate(t)
    assert np.allclose(np.linalg.norm(mine, axis=1), np.linalg.norm(theirs, axis=1), atol=1e-6 * np.abs(mine).max())
    # Pronation is the same movement for both hands, so the signed roll about the forearm's own axis agrees.
    assert np.allclose(mine[:, 0] * pronation_sign("L"), theirs[:, 0] * pronation_sign("R"),
                       atol=1e-6 * np.abs(mine).max())


def test_swings_are_as_fast_as_the_config_says_and_some_clip() -> None:
    config = SynthConfig()
    swings = [make_swing(seed) for seed in range(15)]
    for swing in swings:
        assert config.wrist_speed[0] - 0.05 <= swing.peak_wrist_speed <= config.wrist_speed[1] + 0.05
        assert config.roll_rate_dps[0] - 5 <= swing.peak_roll_dps <= config.roll_rate_dps[1] + 5
        at_limit = np.abs(swing.watch.gyro).max() >= np.radians(config.gyro_range_dps) * (1 - 1e-9)
        assert swing.clipped == bool(at_limit)
        assert np.abs(swing.watch.gyro).max() <= np.radians(config.gyro_range_dps) + 1e-12
    clipped = [s.clipped for s in swings]
    assert any(clipped) and not all(clipped)
    assert all(s.peak_roll_dps > 1800 for s in swings if s.clipped)


def test_the_other_landmarks_ride_with_their_segments(swing: synth.SynthSwing) -> None:
    truth = swing.motion.landmarks(swing.rel)
    assert truth.shape == (len(swing.times), 33, 3) and np.isfinite(truth).all()
    assert np.allclose(truth[:, SOLVED_LIST], swing.motion.joints(swing.rel))
    nose_to_shoulder = np.linalg.norm(truth[:, 0] - truth[:, 11], axis=1)
    index_to_wrist = np.linalg.norm(truth[:, 20] - truth[:, 16], axis=1)
    assert np.ptp(nose_to_shoulder) < 1e-9 and np.ptp(index_to_wrist) < 1e-9
