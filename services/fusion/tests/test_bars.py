"""The pass bars F1 to F13 on a few simulated swings: fast versions of `python -m fusion.validate`. Owner: aryan.

15 swings are fused with and without the gyro (conftest.py), and the dearer variants on the first 5. A bar on
an error ratio is asserted as registered. The calibration bars F4 and F5 are bands on the spread of a z-score,
which 15 swings cannot place to better than about 0.2, so here they are checked to be of the right order and
the registered bands are left to validate's 200 swings. Where validate shows a registered bar FAILING, the
test below says so with a strict xfail and the measured values: it is a known miss, not a hidden one, and the
suite goes red if it ever starts passing unnoticed. F5.3 (also a FAIL in validate) needs the Markov runs on
200 swings and has no fast twin here.
Every number is MOCK.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from fusion import checks, core, synth
from fusion.config import ARM, SLOT, SOLVED
from fusion.core import fuse
from fusion.layout import BlockSpec, Factor, FactorSource, Layout, State

Runs = list[dict[str, checks.Score]]


def test_f1_fused_beats_raw_with_the_gyro(table: dict[str, checks.Check]) -> None:
    assert table["F1a"].verdict == "PASS" and table["F1a"].bar == "<= 0.6"
    assert table["F1b"].verdict == "PASS" and table["F1b"].bar == "<= 0.5"
    assert 0.05 < table["F1d"].value < 0.10  # the raw joints are as noisy as the brief says


def test_f2_fused_beats_raw_with_the_camera_alone(table: dict[str, checks.Check]) -> None:
    assert table["F2"].verdict == "PASS" and table["F2"].bar == "<= 0.75"


def test_f3_the_gyro_sharpens_the_forearm_direction(table: dict[str, checks.Check]) -> None:
    assert table["F3a"].verdict == "PASS" and table["F3a"].bar == "<= 0.7"


@pytest.mark.parametrize("variant", ["gyro", "camera"])
def test_f4_error_bars_are_of_the_right_order(runs: Runs, variant: str) -> None:
    """z = (estimate - truth) / stated sd should have spread 1 and mean 0. On 15 swings: within a wide band."""
    scores = [r[variant] for r in runs]
    for name in checks.Z_NAMES:
        sd, mean = checks.z_stats(scores, name)
        assert 0.35 < sd < 1.8, (name, sd)
        assert abs(mean) < 0.6, (name, mean)
        assert all(s.sd[name] > 0 and np.isfinite(s.err[name]) for s in scores)


@pytest.mark.xfail(strict=True, reason="bar F4 FAILS: sd of z for the wrist speed is 0.45 with the gyro and 0.50 "
                   "without on these 15 swings (0.5554 and 0.6354 on validate's 200), against 0.85 to 1.2. The "
                   "stated sd is too wide, not too narrow")
def test_f4_registered_band_wrist_speed(table: dict[str, checks.Check]) -> None:
    assert table["F4.3"].verdict == "PASS" and table["F4c.3"].verdict == "PASS"


@pytest.mark.xfail(strict=True, reason="bar F4 FAILS: |mean of z| for the shoulder-past-hip turn is 0.37 with the "
                   "gyro and 0.40 without on these 15 swings (0.4784 and 0.5201 on validate's 200), against 0.2")
def test_f4_registered_mean_shoulder_turn(table: dict[str, checks.Check]) -> None:
    assert table["F4.6"].verdict == "PASS" and table["F4c.6"].verdict == "PASS"


@pytest.mark.xfail(strict=True, reason="bar F4 FAILS: |mean of z| for the wrist speed, camera alone, is 0.30 on these "
                   "15 swings (0.2052 on validate's 200), against 0.2")
def test_f4_registered_mean_wrist_speed_camera_alone(table: dict[str, checks.Check]) -> None:
    assert table["F4c.4"].verdict == "PASS"


def test_f4_the_arithmetic_is_right_when_the_model_is_right() -> None:
    """With the truth drawn from the motion prior itself, the same code gives z a spread near 1."""
    lines = {c.id: c.value for c in checks.model_truth_check(12)}
    assert 0.55 < lines["M1.1"] < 1.6 and 0.55 < lines["M1.3"] < 1.6
    assert lines["M1.2"] < 0.75 and lines["M1.4"] < 0.75


def test_f5_the_depth_bias_model_is_kept_under_markov_noise_and_calibrates_better(extra_runs: Runs) -> None:
    plain = [r["markov_plain"] for r in extra_runs]
    bias = [r["markov_bias"] for r in extra_runs]
    assert all(s.noise["depth_bias_sd_m"] > 0 for s in bias)
    assert all(s.noise["depth_bias_sd_m"] == 0 for s in plain)
    names = ("elbow_angle_deg", "shoulder_past_hip_deg")  # the read-offs that lean on depth

    def spread(scores: list[checks.Score]) -> float:
        return float(np.sqrt(np.mean([s.z(n) ** 2 for s in scores for n in names])))

    assert spread(plain) > 1.5  # white noise in the model, Markov noise in the data: error bars too narrow
    assert spread(bias) < 0.75 * spread(plain)
    assert pooled(bias) < pooled(plain)


def pooled(scores: list[checks.Score]) -> float:
    return checks.pooled_rms(scores, "fused_sq") / checks.pooled_rms(scores, "raw_sq")


def test_f5_white_noise_does_not_switch_the_depth_bias_model_on(runs: Runs, table: dict[str, checks.Check]) -> None:
    assert table["F5w"].value <= 0.2
    assert all(r["gyro"].noise["depth_bias_gain"] != 0.0 for r in runs)  # it was tried on every swing


def test_f6_bones_are_exact_and_their_lengths_are_right(table: dict[str, checks.Check]) -> None:
    assert table["F6a"].verdict == "PASS" and table["F6a"].value <= 1e-9
    assert table["F6b"].verdict == "PASS" and table["F6b"].bar == "<= 0.01"


def test_f7_the_mounting_is_found_as_far_as_it_can_be_seen(runs: Runs) -> None:
    """Bar F7 (median error within 6 degrees) is met on validate's 200 swings (5.5 degrees). The error is made of
    a part the data can see, the forearm's axis in watch axes, and a part no factor can see, the watch's turn
    about the forearm's own axis, which stays where the prior put it. On a small sample the second part is luck,
    so here each part is checked for what the estimator can do about it."""
    calm = [r["gyro"] for r in runs if not r["gyro"].clipped]
    assert len(calm) >= 10
    assert np.median([s.mount_axis_err_deg for s in calm]) <= 6.0
    beyond_luck = [s.mount_twist_err_deg - s.mount_twist_floor_deg for s in calm]
    assert np.median(np.abs(beyond_luck)) < 1.5
    assert np.median([s.mount_err_deg for s in calm]) < np.median([s.mount_twist_floor_deg for s in calm]) + 2.0


def test_f8_outliers_cost_little(extra_runs: Runs) -> None:
    check = {c.id: c for c in checks.table(extra_runs)}["F8"]
    assert check.verdict == "PASS" and check.bar == "<= 1.15"
    assert sum(r["dirty"].outliers_flagged for r in extra_runs) > sum(r["clean"].outliers_flagged for r in extra_runs)


def test_f9_a_clipped_gyro_does_no_harm_and_is_counted(runs: Runs, table: dict[str, checks.Check]) -> None:
    clipped = [r for r in runs if r["gyro"].clipped]
    assert clipped, "none of the test swings clips the gyro"
    assert table["F9a"].verdict == "PASS" and table["F9a"].bar == "<= 1.05"
    assert table["F9b"].verdict == "PASS"
    assert all(r["gyro"].saturated_s > 0 for r in clipped)
    assert all(r["gyro"].saturated_s == 0 for r in runs if not r["gyro"].clipped)
    swing = synth.make_swing(clipped[0]["gyro"].seed)
    result = fuse(swing.times, swing.joints, watch=swing.watch, hand=swing.hand)
    assert result.diagnostics["gyro_gaps_used"] < result.diagnostics["gyro_gaps"]  # no gyro factor where it clips
    assert result.diagnostics["factors"]["turn_prior"] > 0 and result.diagnostics["converged"]
    assert np.isclose(result.diagnostics["saturated_s"], clipped[0]["gyro"].saturated_s)


def test_f10_one_swing_takes_well_under_three_seconds(runs: Runs, table: dict[str, checks.Check]) -> None:
    assert table["F10a"].verdict == "PASS" and table["F10a"].bar == "<= 3"
    assert np.median([r["gyro"].cpu_seconds for r in runs]) <= 3.0  # processor time: not fooled by a busy machine
    assert all(s.converged for r in runs for s in r.values())
    assert 100 <= len(synth.make_swing(0).times) <= 112


def test_f11_a_rigid_forearm_at_a_constant_rate() -> None:
    check = checks.rigid_forearm_check()
    assert check.verdict == "PASS" and check.bar == "<= 0.1" and check.value < 0.1


def test_f12_points_in_3d_halve_the_arm_depth_error(runs: Runs, extra_runs: Runs) -> None:
    both = [{**runs[i], **extra} for i, extra in enumerate(extra_runs)]  # the same seeds, camera alone
    check = {c.id: c for c in checks.table(both)}["F12"]
    assert check.verdict == "PASS" and check.bar == "<= 0.5"


def test_r2_rehearsal_the_camera_only_forearm_agrees_with_a_held_out_gyro(runs: Runs) -> None:
    """The court check R2, run on simulated swings (MOCK): fused with the camera alone, the forearm's turn rate
    across its own axis agrees with the gyro better than the raw joints' does, in at least 80% of swings."""
    held = [r["camera"].held_out for r in runs]
    assert all(h is not None and h["frames"] >= 30 for h in held)
    assert np.mean([h["fused_rms_dps"] < h["raw_rms_dps"] for h in held]) >= 0.8
    assert np.median([h["fused_corr"] for h in held]) > 0.8
    assert all(r["gyro"].held_out is None for r in runs)  # with the gyro in the fit, nothing is held out


# ---- bar F13: a brand-new source, written here, in under 40 lines and without touching core.py -------------------

class WristDepthGauge(FactorSource):
    """A toy sensor: the racket wrist's depth in every frame, but with an unknown zero of its own."""

    name = "wrist_depth_gauge"

    def __init__(self, depth: np.ndarray, hand: str = "R", sd: float = 0.004) -> None:
        self.depth, self.wrist, self.sd = np.asarray(depth, dtype=float), SLOT[ARM[hand]["wr"]], sd

    def blocks(self, times: np.ndarray, start: State) -> list[BlockSpec]:
        return [BlockSpec("gauge_zero", np.zeros((1, 1)))]  # one shared unknown: the gauge's zero error, m

    def factors(self, layout: Layout) -> list[Factor]:
        frames = np.arange(layout.K)
        zero = np.zeros(layout.K, dtype=np.int64)
        seen = self.depth.reshape(-1, 1)
        along = np.zeros((layout.K, 1, 3))
        along[:, 0, 2] = 1.0
        return [Factor(self.name, ("p", "gauge_zero"), (frames * 12 + self.wrist, zero),
                       residual=lambda p, b: p[:, 2:3] + b - seen,
                       jacobian=lambda p, b: (along, np.ones((layout.K, 1, 1))), sd=self.sd, linear=True),
                Factor("gauge_zero_prior", ("gauge_zero",), (zero[:1],), residual=lambda b: b,
                       jacobian=lambda b: (np.ones((1, 1, 1)),), sd=0.2, linear=True)]


def test_f13_a_new_source_plugs_in_without_touching_core() -> None:
    assert len(inspect.getsource(WristDepthGauge).splitlines()) < 40
    assert "gauge" not in Path(core.__file__).read_text(encoding="utf-8")
    swing = synth.make_swing(0, synth.SynthConfig(gyro=False))
    wrist = SLOT[ARM[swing.hand]["wr"]]
    truth = swing.motion.joints(swing.rel)[:, wrist, 2]
    zero_error = 0.05
    gauge = WristDepthGauge(truth + zero_error + np.random.default_rng(1).normal(size=len(truth)) * 0.004)
    plain = fuse(swing.times, swing.joints, hand=swing.hand)
    with_gauge = fuse(swing.times, swing.joints, hand=swing.hand, sources=[gauge])
    solved = list(SOLVED)

    def wrist_depth_error(result: core.FusionResult) -> float:
        return float(np.sqrt(np.mean((result.joints[:, solved][:, wrist, 2] - truth) ** 2)))

    assert with_gauge.diagnostics["sources"] == ["camera", "bones", "motion", "wrist_depth_gauge"]
    assert with_gauge.diagnostics["factors"]["wrist_depth_gauge"] == len(swing.times)
    assert with_gauge.diagnostics["converged"]
    assert wrist_depth_error(with_gauge) < 0.6 * wrist_depth_error(plain)
    # The source's own unknown is solved with everything else, and comes with an error bar.
    found, sd = with_gauge.block("gauge_zero")[0, 0], with_gauge.shared_sd("gauge_zero")[0]
    assert abs(found - zero_error) < 4.0 * sd and sd < 0.02


def test_f13_the_command_line_check_agrees() -> None:
    check = checks.toy_source_check()
    assert check.verdict == "PASS" and check.value < 40
