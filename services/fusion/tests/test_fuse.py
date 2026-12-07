"""fusion.core.fuse: what comes back, what is refused, and the error bars' plumbing. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from fusion import io, readoff, skeleton, synth
from fusion.config import ARM, BONES, SLOT, SOLVED, FusionConfig, FusionError, WatchWindow
from fusion.core import FusionResult, fuse
from fusion.sources import Points3D, Range
from fusion.tests.helpers import swing_dict

SOLVED_LIST = list(SOLVED)


@pytest.fixture(scope="module")
def swing() -> synth.SynthSwing:
    return synth.make_swing(2)


@pytest.fixture(scope="module")
def with_gyro(swing: synth.SynthSwing) -> FusionResult:
    return fuse(swing.times, swing.joints, watch=swing.watch, hand=swing.hand)


@pytest.fixture(scope="module")
def camera_only(swing: synth.SynthSwing) -> FusionResult:
    return fuse(swing.times, swing.joints, hand=swing.hand)


def bone_lengths(P: np.ndarray) -> np.ndarray:
    return np.stack([np.linalg.norm(P[..., SLOT[a], :] - P[..., SLOT[b], :], axis=-1) for a, b in BONES], axis=-1)


def arm_error(swing: synth.SynthSwing, joints: np.ndarray, axis: slice = slice(None)) -> float:
    lo, hi = swing.full_rate
    arm = [SLOT[j] for j in (ARM[swing.hand]["sh"], ARM[swing.hand]["el"], ARM[swing.hand]["wr"])]
    truth = swing.motion.joints(swing.rel[lo:hi + 1])[:, arm]
    return float(np.sqrt(np.mean((joints[lo:hi + 1][:, SOLVED_LIST][:, arm] - truth)[..., axis] ** 2)))


# ---- what comes back --------------------------------------------------------------------------------------------

def test_the_result_has_every_part_and_says_what_it_is(swing: synth.SynthSwing, with_gyro: FusionResult,
                                                      camera_only: FusionResult) -> None:
    K = len(swing.times)
    for result in (with_gyro, camera_only):
        assert result.joints.shape == (K, 33, 3) and result.velocities.shape == (K, 33, 3)
        assert result.bone_lengths.shape == (12,) and np.array_equal(result.times, swing.times)
        assert result.report_only is True and result.diagnostics["report_only"] is True
        assert result.label == "MOCK" and result.diagnostics["label"] == "MOCK"
        assert result.diagnostics["converged"] and result.diagnostics["frames"] == K
        assert result.diagnostics["numerical_jacobians"] == []
        assert {"cost", "iterations", "outliers", "saturated_s", "noise", "unknowns", "bandwidth", "factors",
                "sources"} <= set(result.diagnostics)
    assert with_gyro.forearm_R.shape == (K, 3, 3) and with_gyro.mounting_R.shape == (3, 3)
    assert with_gyro.gyro_bias.shape == (3,)
    assert with_gyro.diagnostics["sources"] == ["camera", "bones", "motion", "gyro"]
    assert with_gyro.diagnostics["gyro_gaps_used"] == with_gyro.diagnostics["gyro_gaps"] == K - 1
    assert camera_only.forearm_R is None and camera_only.mounting_R is None and camera_only.gyro_bias is None
    assert camera_only.diagnostics["sources"] == ["camera", "bones", "motion"]
    assert camera_only.diagnostics["bandwidth"] < with_gyro.diagnostics["bandwidth"]


def test_every_output_bone_has_exactly_its_length(with_gyro: FusionResult, camera_only: FusionResult) -> None:
    for result in (with_gyro, camera_only):
        lengths = bone_lengths(result.joints[:, SOLVED_LIST])
        assert np.abs(lengths - result.bone_lengths).max() <= 1e-9
        centre = 0.5 * (result.joints[:, 23] + result.joints[:, 24])
        assert np.abs(centre).max() < 0.01  # the hips stay centred, as a swing file has them


def test_missing_joints_are_filled_and_the_other_landmarks_ride_along(swing: synth.SynthSwing,
                                                                     with_gyro: FusionResult) -> None:
    raw = swing.joints
    gone = np.isnan(raw[:, SOLVED_LIST]).any(axis=2)
    assert gone.any()
    assert np.isfinite(with_gyro.joints[:, SOLVED_LIST]).all()
    assert np.isfinite(with_gyro.velocities[:, SOLVED_LIST]).all()
    others = [j for j in range(33) if j not in SOLVED]
    assert np.isnan(with_gyro.velocities[:, others]).all()
    carried = np.isfinite(with_gyro.joints[:, others]).all(axis=2)
    assert carried.mean() > 0.8
    assert not carried[np.isnan(raw[:, others]).any(axis=2)].any()  # a landmark the camera lost stays lost
    # The index finger rides with the forearm: it keeps its distance from the wrist.
    hand = ARM[swing.hand]
    finger, wrist = (20, hand["wr"]) if swing.hand == "R" else (19, hand["wr"])
    both = np.isfinite(raw[:, wrist]).all(axis=1) & np.isfinite(with_gyro.joints[:, finger]).all(axis=1)
    assert both.sum() > 50
    before = np.linalg.norm(raw[both, finger] - raw[both, wrist], axis=1)
    after = np.linalg.norm(with_gyro.joints[both, finger] - with_gyro.joints[both, wrist], axis=1)
    assert np.allclose(before, after, atol=1e-9)


def test_carry_and_project_leave_a_true_pose_alone(swing: synth.SynthSwing) -> None:
    truth = swing.motion.landmarks(swing.rel)
    P = truth[:, SOLVED_LIST]
    assert np.allclose(skeleton.carry(truth, P), truth, atol=1e-9)
    assert np.allclose(skeleton.project(P, swing.motion.bone_lengths), P, atol=1e-9)
    rng = np.random.default_rng(0)
    bent = skeleton.project(P + rng.normal(size=P.shape) * 0.03, swing.motion.bone_lengths)
    assert np.abs(bone_lengths(bent) - swing.motion.bone_lengths).max() < 1e-9
    assert np.allclose(skeleton.project(bent, swing.motion.bone_lengths), bent, atol=1e-9)


def test_fused_is_closer_to_the_truth_than_raw(swing: synth.SynthSwing, with_gyro: FusionResult,
                                               camera_only: FusionResult) -> None:
    truth = swing.motion.joints(swing.rel)
    raw_err = np.sqrt(np.nanmean((swing.joints[:, SOLVED_LIST] - truth) ** 2))
    for result in (with_gyro, camera_only):
        assert np.sqrt(np.mean((result.joints[:, SOLVED_LIST] - truth) ** 2)) < 0.4 * raw_err
    assert arm_error(swing, with_gyro.joints) < arm_error(swing, camera_only.joints)


def test_inputs_are_left_alone_and_the_answer_repeats(swing: synth.SynthSwing, camera_only: FusionResult) -> None:
    times, joints = swing.times.copy(), swing.joints.copy()
    again = fuse(times, joints, hand=swing.hand)
    assert np.array_equal(times, swing.times) and np.array_equal(joints, swing.joints, equal_nan=True)
    assert np.array_equal(again.joints, camera_only.joints, equal_nan=True)
    assert again.diagnostics["cost"] == camera_only.diagnostics["cost"]


def test_zero_joints_are_read_as_missing(swing: synth.SynthSwing, camera_only: FusionResult) -> None:
    zeros = np.where(np.isnan(swing.joints), 0.0, swing.joints)
    again = fuse(swing.times, zeros, hand=swing.hand)
    assert np.allclose(again.joints[:, SOLVED_LIST], camera_only.joints[:, SOLVED_LIST], atol=1e-12)


# ---- between frames, and numbers with error bars ----------------------------------------------------------------

def test_at_gives_the_frames_back_and_a_rigid_pose_between_them(swing: synth.SynthSwing,
                                                               with_gyro: FusionResult) -> None:
    k = swing.full_rate[0] + 20
    P, V = with_gyro.at(float(swing.times[k]))
    assert np.allclose(P, with_gyro.joints[k, SOLVED_LIST], atol=1e-9)
    assert np.allclose(V, with_gyro.velocities[k, SOLVED_LIST], atol=1e-12)
    middle = 0.5 * float(swing.times[k] + swing.times[k + 1])
    P, V = with_gyro.at(middle)
    assert np.abs(bone_lengths(P) - with_gyro.bone_lengths).max() < 1e-9
    assert np.allclose(P, 0.5 * (with_gyro.joints[k, SOLVED_LIST] + with_gyro.joints[k + 1, SOLVED_LIST]), atol=2e-3)
    for t in (swing.times[0] - 0.01, swing.times[-1] + 0.01, float("nan")):
        with pytest.raises(FusionError, match="outside the swing"):
            with_gyro.at(float(t))


def test_read_offs_come_with_a_standard_deviation_and_a_unit(swing: synth.SynthSwing, with_gyro: FusionResult,
                                                            camera_only: FusionResult) -> None:
    off = with_gyro.read_off(swing.t_contact)
    assert set(off) == {"elbow_angle_deg", "shoulder_past_hip_deg", "wrist_speed_mps", "wrist_height_m",
                        "forearm_cross_rate_dps", "forearm_direction", "forearm_roll_rate_dps"}
    assert "forearm_roll_rate_dps" not in camera_only.read_off(swing.t_contact)
    for name, (value, sd, unit) in off.items():
        assert np.isfinite(sd) and sd > 0 and unit == readoff.UNITS[name]
    P, V = with_gyro.at(swing.t_contact)
    assert np.isclose(off["elbow_angle_deg"][0], readoff.elbow_angle_deg(P, swing.hand))
    assert np.isclose(off["wrist_speed_mps"][0], readoff.wrist_speed_mps(V, swing.hand))
    assert np.allclose(off["forearm_direction"][0], readoff.forearm_direction(P, swing.hand))
    assert np.isclose(np.linalg.norm(off["forearm_direction"][0]), 1.0)
    # The gyro tightens what it measures and leaves the legs' business alone.
    alone = camera_only.read_off(swing.t_contact)
    assert off["forearm_direction"][1] < alone["forearm_direction"][1]
    assert off["forearm_cross_rate_dps"][1] < alone["forearm_cross_rate_dps"][1]
    # Between two frames the motion prior's own doubt is added, so the stated sd cannot shrink there.
    k = swing.full_rate[0] + 20
    at_frame = with_gyro.read_off(float(swing.times[k]))["wrist_speed_mps"][1]
    between = with_gyro.read_off(0.5 * float(swing.times[k] + swing.times[k + 1]))["wrist_speed_mps"][1]
    assert between > 0.8 * at_frame
    with pytest.raises(FusionError, match="outside the swing"):
        with_gyro.read_off(swing.times[-1] + 1.0)


def test_the_delta_method_matches_a_direct_derivative(swing: synth.SynthSwing, camera_only: FusionResult) -> None:
    """Wrist height at a frame is the wrist's y less the hip centre's: its variance is one line of algebra on the
    covariance of three joints, once the last step onto the bone lengths is left out (rigid=False)."""
    k = swing.full_rate[0] + 30
    lay, system = camera_only._layout, camera_only._solution.system
    wrist, lh, rh = SLOT[ARM[swing.hand]["wr"]], SLOT[23], SLOT[24]
    G = np.zeros((lay.m, 1))
    first = k * lay.m
    G[lay.index("p", np.array([k * 12 + wrist]))[0, 1] - first, 0] = 1.0
    G[lay.index("p", np.array([k * 12 + lh]))[0, 1] - first, 0] = -0.5
    G[lay.index("p", np.array([k * 12 + rh]))[0, 1] - first, 0] = -0.5
    direct = float(np.sqrt(system.covariance(G, np.zeros((lay.ns, 1)), first)[0, 0]))
    stated = camera_only.read_off(float(swing.times[k]), rigid=False)["wrist_height_m"][1]
    assert np.isclose(stated, direct, rtol=1e-4)
    assert np.isclose(camera_only.read_off(float(swing.times[k]))["wrist_height_m"][1], direct, rtol=0.25)


def test_shared_unknowns_have_error_bars_and_the_unseen_turn_keeps_the_prior(with_gyro: FusionResult,
                                                                           camera_only: FusionResult) -> None:
    assert np.all(with_gyro.shared_sd("L") > 0) and np.all(with_gyro.shared_sd("L") < 0.02)
    mounting = np.sort(np.degrees(with_gyro.shared_sd("Rm")))
    # No factor sees the watch's turn about the forearm's own axis: that direction stays at the 30 degree prior.
    assert 25.0 < mounting[2] <= 30.5 and mounting[1] < 8.0
    assert np.all(np.degrees(with_gyro.shared_sd("bg")) <= 1.0 + 1e-6)
    with pytest.raises(FusionError, match="not a shared block"):
        camera_only.shared_sd("Rm")
    assert with_gyro.block("L").shape == (12, 1) and with_gyro.block("R").shape == (len(with_gyro.times), 3, 3)
    with pytest.raises(FusionError, match="not a block"):
        camera_only.block("R")


# ---- what is refused --------------------------------------------------------------------------------------------

def test_bad_inputs_are_refused_in_plain_words(swing: synth.SynthSwing) -> None:
    t, J = swing.times, swing.joints
    with pytest.raises(FusionError, match="hand must be"):
        fuse(t, J, hand="right")
    with pytest.raises(FusionError, match="at least 4 frame times"):
        fuse(t[:3], J[:3])
    with pytest.raises(FusionError, match="increasing"):
        fuse(t[::-1], J)
    with pytest.raises(FusionError, match=r"joints must have shape"):
        fuse(t, J[:, :12])
    with pytest.raises(FusionError, match="visibility must have shape"):
        fuse(t, J, visibility=np.ones((len(t), 5)))
    with pytest.raises(FusionError, match="label must be"):
        fuse(t, J, label="REAL")
    with pytest.raises(FusionError, match="fewer than 4 frames"):
        hidden = J.copy()
        hidden[3:, 16] = np.nan
        fuse(t, hidden)
    with pytest.raises(FusionError, match="watch window needs"):
        WatchWindow(t=np.array([0.0, 0.0]), gyro=np.zeros((2, 3)))
    assert issubclass(FusionError, ValueError)


def test_a_mock_watch_makes_the_result_mock_whatever_the_label(swing: synth.SynthSwing) -> None:
    """Recorded inputs give a PREDICTED result (it is the estimator's output), with the inputs' MEASURED kept
    beside it in the result, the diagnostics and the swing file it writes. A MOCK watch makes everything MOCK."""
    short = slice(swing.full_rate[0], swing.full_rate[0] + 24)
    truth = np.full((24, 33, 3), np.nan)
    truth[:, SOLVED_LIST] = swing.motion.joints(swing.rel[short])
    recorded = fuse(swing.times[short], truth, label="MEASURED")
    assert recorded.label == "PREDICTED" and recorded.inputs_label == "MEASURED"
    assert recorded.diagnostics["label"] == "PREDICTED" and recorded.diagnostics["inputs_label"] == "MEASURED"
    note = recorded.to_swing_json({"frames": [{} for _ in range(24)]})["metadata"]["fusion"]
    assert note["label"] == "PREDICTED" and note["inputs_label"] == "MEASURED"
    mocked = fuse(swing.times[short], truth, watch=swing.watch, label="MEASURED")
    assert mocked.label == mocked.inputs_label == mocked.diagnostics["label"] == "MOCK"


# ---- options ----------------------------------------------------------------------------------------------------

def test_visibility_sets_how_far_a_joint_is_trusted(swing: synth.SynthSwing, camera_only: FusionResult) -> None:
    sure = fuse(swing.times, swing.joints, visibility=np.ones((len(swing.times), 33)), hand=swing.hand)
    assert np.allclose(sure.joints[:, SOLVED_LIST], camera_only.joints[:, SOLVED_LIST], atol=1e-9)
    wrist = ARM[swing.hand]["wr"]
    doubt = np.ones((len(swing.times), 33))
    doubt[:, wrist] = 0.0
    unsure = fuse(swing.times, swing.joints, visibility=doubt, hand=swing.hand)
    seen = np.isfinite(swing.joints[:, wrist]).all(axis=1)

    def pull(result: FusionResult) -> float:  # how closely the fused wrist follows the raw one across the image
        return float(np.mean(np.abs(result.joints[seen, wrist, :2] - swing.joints[seen, wrist, :2])))

    assert pull(unsure) > 1.05 * pull(camera_only)


def test_a_left_hander_is_fused_as_well_as_a_right_hander() -> None:
    swing = synth.make_swing(6, synth.SynthConfig(hand="L"))
    result = fuse(swing.times, swing.joints, watch=swing.watch, hand="L")
    truth = swing.motion.joints(np.array(0.0))
    off = result.read_off(swing.t_contact)
    u = readoff.forearm_direction(truth, "L")
    assert np.degrees(np.arccos(np.clip(off["forearm_direction"][0] @ u, -1, 1))) < 4.0
    true_roll = np.degrees(swing.motion.body_rate(np.array(0.0))[0])  # pronation is + for a left-hander's own axes
    assert abs(off["forearm_roll_rate_dps"][0] - true_roll) < 4.0 * off["forearm_roll_rate_dps"][1]
    assert abs(off["elbow_angle_deg"][0] - readoff.elbow_angle_deg(truth, "L")) < 4.0 * off["elbow_angle_deg"][1]
    lo, hi = swing.full_rate
    arm = [SLOT[j] for j in (11, 13, 15)]
    true_arm = swing.motion.joints(swing.rel[lo:hi + 1])[:, arm]
    raw_arm = swing.joints[lo:hi + 1][:, SOLVED_LIST][:, arm]
    fused_arm = result.joints[lo:hi + 1][:, SOLVED_LIST][:, arm]
    assert np.sqrt(np.mean((fused_arm - true_arm) ** 2)) < 0.3 * np.sqrt(np.nanmean((raw_arm - true_arm) ** 2))


def test_the_clock_offset_can_be_solved_and_is_reported() -> None:
    swing = synth.make_swing(2, synth.SynthConfig(offset_max_s=0.012))
    result = fuse(swing.times, swing.joints, watch=swing.watch, hand=swing.hand,
                  config=FusionConfig(estimate_offset=True))
    found, sd = result.diagnostics["clock_offset_s"], result.diagnostics["clock_offset_sd_s"]
    assert result.diagnostics["converged"] and 0 < sd < swing.watch.sync_unc_s
    # The offset fuse() solves is what to add to a frame time to get the watch's time: the simulator's own offset.
    assert abs(found - swing.true_offset_s) < abs(swing.true_offset_s)
    assert "clock_offset_s" not in fuse(swing.times, swing.joints, watch=swing.watch).diagnostics


def test_a_range_sensor_plugs_in_and_helps(swing: synth.SynthSwing, camera_only: FusionResult) -> None:
    rng = np.random.default_rng(5)
    wrist = ARM[swing.hand]["wr"]
    lo, hi = swing.full_rate
    when = np.repeat(swing.times[lo:hi:2] + 0.0007, 2)
    origin = np.tile(np.array([[0.2, 1.2, -3.0], [-1.5, 0.3, -2.5]]), (len(when) // 2, 1))
    truth = swing.motion.joints(when - swing.t_contact)[:, SLOT[wrist]]
    distance = np.linalg.norm(truth - origin, axis=1) + rng.normal(size=len(when)) * 0.005
    result = fuse(swing.times, swing.joints, hand=swing.hand,
                  sources=[Range(when, np.full(len(when), wrist), origin, distance, 0.005)])
    assert result.diagnostics["sources"][-1] == "range" and result.diagnostics["factors"]["range"] == len(when)
    wrist_truth = swing.motion.joints(swing.rel[lo:hi + 1])[:, SLOT[wrist], 2]

    def depth_error(r: FusionResult) -> float:
        return float(np.sqrt(np.mean((r.joints[lo:hi + 1, wrist, 2] - wrist_truth) ** 2)))

    assert depth_error(result) < 0.6 * depth_error(camera_only)


def test_points_outside_the_swing_or_on_other_joints_are_handled(swing: synth.SynthSwing) -> None:
    short = slice(swing.full_rate[0], swing.full_rate[0] + 24)
    truth = np.full((24, 33, 3), np.nan)
    truth[:, SOLVED_LIST] = swing.motion.joints(swing.rel[short])
    times = swing.times[short]
    when = np.array([times[0] - 1.0, times[5] + 0.001, times[-1] + 1.0])
    point = swing.motion.joints(when - swing.t_contact)[:, SLOT[16]]
    result = fuse(times, truth, sources=[Points3D(when, np.full(3, 16), point, np.eye(3) * 1e-4)])
    assert result.diagnostics["factors"]["points3d"] == 1
    with pytest.raises(FusionError, match="not among the 12"):
        fuse(times, truth, sources=[Points3D(when, np.full(3, 0), point, np.eye(3) * 1e-4)])
    with pytest.raises(FusionError, match="Points3D needs"):
        Points3D(when, np.full(2, 16), point, np.eye(3))


# ---- the swing file out -----------------------------------------------------------------------------------------

def test_a_swing_file_goes_in_and_a_fused_one_comes_out(swing: synth.SynthSwing, camera_only: FusionResult) -> None:
    base = swing_dict(swing)
    arrays = io.load_swing_json(base)
    assert arrays.hand == swing.hand and arrays.label == "MOCK" and arrays.full_rate == swing.full_rate
    assert np.isclose(arrays.t_contact, swing.t_contact) and np.array_equal(arrays.times, swing.times)
    assert np.array_equal(np.isnan(arrays.joints), np.isnan(swing.joints))
    result = fuse(arrays.times, arrays.joints, arrays.visibility, None, arrays.hand, label=arrays.label)
    assert np.allclose(result.joints[:, SOLVED_LIST], camera_only.joints[:, SOLVED_LIST], atol=1e-9)
    out = result.to_swing_json(base)
    assert out["id"] == "sim-2-fused" and base["id"] == "sim-2" and len(out["frames"]) == len(base["frames"])
    assert "fusion" not in base["metadata"]  # the swing that went in is not touched
    note = out["metadata"]["fusion"]
    assert note["label"] == "MOCK" and note["report_only"] is True and set(note["bone_lengths_m"]) and note["converged"]
    k = swing.full_rate[0] + 3
    written = np.array(out["frames"][k]["joints"])
    assert written.shape == (33, 3)
    assert np.allclose(written[SOLVED_LIST], result.joints[k, SOLVED_LIST], atol=1e-5)
    lost = np.isnan(result.joints[k]).any(axis=1)
    assert np.all(written[lost] == 0.0)
    # The racket points keep their place on the forearm's line: tip, throat, wrist and elbow stay in a row.
    wrist, elbow = written[ARM[swing.hand]["wr"]], written[ARM[swing.hand]["el"]]
    tip = np.array(out["frames"][k]["racketTip"])
    assert np.linalg.norm(np.cross(tip - wrist, wrist - elbow)) < 1e-4
    assert np.isclose(np.linalg.norm(tip - wrist), 2.0 * np.linalg.norm(
        swing.joints[k, ARM[swing.hand]["wr"]] - swing.joints[k, ARM[swing.hand]["el"]]), atol=1e-4)
    with pytest.raises(FusionError, match="base_swing must be the swing"):
        result.to_swing_json({"frames": base["frames"][:10]})
