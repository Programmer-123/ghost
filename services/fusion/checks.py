"""The pass bars, measured: fuse simulated swings and score each against the truth. Owner: aryan.

Shared by the tests (a few swings) and by `python -m fusion.validate` (200 swings). Every swing here comes
from fusion/synth.py, so every number this file makes is MOCK.

    run_seed(seed)              one simulated swing fused every way the bars need -> {variant: Score}
    table(runs)                 the bars F1 to F10 and F12 from many seeds -> list of Check
    rigid_forearm_check()       bar F11
    Check                       one line of the table: id, plain words, value, bar, PASS / FAIL / REPORT, label

The variants of one seed share the same motion, frame times and base noise (the simulator draws each from its
own stream), so two variants differ only in the thing being tested.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from fusion import readoff, so3, synth
from fusion.config import ARM, BONES, MOCK, SLOT, SOLVED, FusionConfig, WatchWindow, nominal_mounting, pronation_sign
from fusion.core import FusionResult, fuse
from fusion.layout import FactorSource
from fusion.sources.points import Points3D

# name -> what the simulator changes, whether the gyro is given, and what the estimator changes
VARIANTS: dict[str, str] = {
    "gyro": "the standard swing, camera and gyro",
    "camera": "the standard swing, camera alone",
    "clean": "no outliers, camera and gyro",
    "dirty": "5% outliers, camera and gyro",
    "markov_plain": "Markov depth noise, camera and gyro, white-noise model",
    "markov_bias": "Markov depth noise, camera and gyro, depth-bias model",
    "points": "the standard swing, camera alone, plus 3D points on the racket arm",
}
Z_NAMES = ("elbow_angle_deg", "wrist_speed_mps", "shoulder_past_hip_deg")  # the read-offs bars F4 and F5 name
POINTS_HZ, POINTS_SD_M = 60.0, 0.01  # bar F12's extra sensor


@dataclass(frozen=True)
class Check:
    """One line of the checks table."""

    id: str
    words: str
    value: float | str
    bar: str
    verdict: str  # PASS, FAIL or REPORT (no bar)
    label: str = MOCK

    def line(self) -> str:
        value = self.value if isinstance(self.value, str) else f"{self.value:.4g}"
        return f"{self.id:<5} {self.verdict:<6} {value:>12}  bar: {self.bar:<22} {self.words}  [{self.label}]"


@dataclass(frozen=True)
class Score:
    """One fuse of one simulated swing, set against the truth."""

    seed: int
    variant: str
    n: int  # racket-arm joints scored: shoulder, elbow, wrist over the full-rate frames where the raw joint exists
    raw_sq: np.ndarray  # (3,) the raw joints' summed squared error along x, y, z (m^2)
    fused_sq: np.ndarray  # (3,) the same for the fused joints
    direction_err_deg: float  # the forearm direction at contact, against the truth
    err: dict[str, float]  # read-off name -> estimate less truth, at contact
    sd: dict[str, float]  # read-off name -> the standard deviation the estimator states
    bone_dev_m: float  # the worst gap between an output bone and its estimated length, over all frames
    bone_err_m: np.ndarray  # (12,) estimated length less true length
    mount_err_deg: float  # NaN without the gyro
    mount_axis_err_deg: float  # the part of it the data can see: the forearm's axis in the watch's own axes
    mount_twist_err_deg: float  # the part no factor sees: a turn about the forearm's own axis
    mount_twist_floor_deg: float  # the error of a perfect estimator that, like this one, must guess that turn
    saturated_s: float
    clipped: bool
    peak_roll_dps: float
    seconds: float  # wall-clock time of the fuse() call
    cpu_seconds: float  # processor time of the fuse() call
    iterations: int
    converged: bool
    outliers_flagged: int
    noise: dict[str, float]

    def z(self, name: str) -> float:
        return self.err[name] / self.sd[name] if self.sd[name] > 0 else float("nan")


def _twist_deg(R: np.ndarray) -> float:
    """The turn about the x axis in R, taking R as a turn about x followed or preceded by one across it."""
    w = 0.5 * np.sqrt(max(1.0 + float(np.trace(R)), 0.0))
    x = 0.5 * np.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 0.0)) * (1.0 if R[2, 1] >= R[1, 2] else -1.0)
    return float(np.degrees(2.0 * np.arctan2(x, w)))


def truth_at_contact(swing: synth.SynthSwing) -> dict[str, float | np.ndarray]:
    """The true read-offs at the moment of contact."""
    P, V = swing.motion.joints(np.array(0.0)), swing.motion.velocities(np.array(0.0))
    hand = swing.hand
    return {
        "elbow_angle_deg": float(readoff.elbow_angle_deg(P, hand)),
        "shoulder_past_hip_deg": float(readoff.shoulder_past_hip_deg(P, hand)),
        "wrist_speed_mps": float(readoff.wrist_speed_mps(V, hand)),
        "wrist_height_m": float(readoff.wrist_height_m(P, hand)),
        "forearm_cross_rate_dps": float(readoff.forearm_cross_rate_dps(P, V, hand)),
        "forearm_roll_rate_dps": float(np.degrees(swing.motion.body_rate(np.array(0.0))[0]) * pronation_sign(hand)),
        "forearm_direction": readoff.forearm_direction(P, hand),
    }


def score(swing: synth.SynthSwing, result: FusionResult, variant: str = "", seconds: float = float("nan"),
          cpu_seconds: float = float("nan")) -> Score:
    """Set one fused swing against the simulator's truth."""
    solved = list(SOLVED)
    a = ARM[swing.hand]
    arm = [SLOT[a["sh"]], SLOT[a["el"]], SLOT[a["wr"]]]
    lo, hi = swing.full_rate
    true = swing.motion.joints(swing.rel[lo:hi + 1])[:, arm]
    raw = swing.joints[lo:hi + 1][:, solved][:, arm]
    fused = result.joints[lo:hi + 1][:, solved][:, arm]
    seen = np.isfinite(raw).all(axis=2)
    raw_sq = np.sum(np.where(seen[..., None], (np.nan_to_num(raw) - true) ** 2, 0.0), axis=(0, 1))
    fused_sq = np.sum(np.where(seen[..., None], (fused - true) ** 2, 0.0), axis=(0, 1))
    truth = truth_at_contact(swing)
    got = result.read_off(swing.t_contact)
    err: dict[str, float] = {}
    sd: dict[str, float] = {}
    for name, (value, s, _) in got.items():
        if name == "forearm_direction":
            continue
        d = float(value) - float(truth[name])
        if name == "shoulder_past_hip_deg":
            d = (d + 180.0) % 360.0 - 180.0
        err[name], sd[name] = d, float(s)
    u, v = np.asarray(got["forearm_direction"][0]), np.asarray(truth["forearm_direction"])
    direction = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), float(u @ v))))
    P = result.joints[:, solved]
    lengths = np.stack([np.linalg.norm(P[:, SLOT[i]] - P[:, SLOT[j]], axis=1) for i, j in BONES], axis=1)
    mount = axis = twist = floor = float("nan")
    if result.mounting_R is not None:
        D = result.mounting_R @ swing.true_mounting.T
        mount = float(np.degrees(np.linalg.norm(so3.log(D))))
        e1 = np.array([1.0, 0.0, 0.0])
        ua, ub = result.mounting_R.T @ e1, swing.true_mounting.T @ e1
        axis = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(ua, ub)), float(ua @ ub))))
        twist = abs(_twist_deg(D))
        nominal = swing.watch.mounting if swing.watch is not None and swing.watch.mounting is not None else \
            nominal_mounting(swing.hand)
        floor = abs(_twist_deg(swing.true_mounting @ nominal.T))
    diag = result.diagnostics
    return Score(
        seed=swing.seed, variant=variant, n=int(seen.sum()), raw_sq=raw_sq, fused_sq=fused_sq,
        direction_err_deg=direction, err=err, sd=sd,
        bone_dev_m=float(np.max(np.abs(lengths - result.bone_lengths))),
        bone_err_m=result.bone_lengths - swing.motion.bone_lengths,
        mount_err_deg=mount, mount_axis_err_deg=axis, mount_twist_err_deg=twist, mount_twist_floor_deg=floor,
        saturated_s=float(diag["saturated_s"]), clipped=swing.clipped, peak_roll_dps=swing.peak_roll_dps,
        seconds=seconds, cpu_seconds=cpu_seconds, iterations=int(diag["iterations"]),
        converged=bool(diag["converged"]), outliers_flagged=int(diag["outliers"]),
        noise={k: float(v) for k, v in diag["noise"].items() if isinstance(v, (int, float)) and not isinstance(v, bool)})


def arm_points(swing: synth.SynthSwing, rate_hz: float = POINTS_HZ, sd_m: float = POINTS_SD_M) -> Points3D:
    """A MOCK second sensor for bar F12: the racket arm's three joints in 3D at its own rate and time stamps,
    with the same small noise on every axis."""
    rng = np.random.default_rng([swing.seed, 4])
    first = swing.times[0] + rng.uniform(0.0, 1.0 / rate_hz)
    t = np.arange(first, swing.times[-1], 1.0 / rate_hz)
    a = ARM[swing.hand]
    joints = np.array([a["sh"], a["el"], a["wr"]])
    truth = swing.motion.joints(t - swing.t_contact)[:, [SLOT[j] for j in joints]]
    points = truth + rng.normal(size=truth.shape) * sd_m
    return Points3D(np.repeat(t, 3), np.tile(joints, len(t)), points.reshape(-1, 3), np.eye(3) * sd_m**2)


def _setup(name: str, base: synth.SynthSwing, sim: synth.SynthConfig, config: FusionConfig
           ) -> tuple[synth.SynthSwing, WatchWindow | None, FusionConfig, list[FactorSource]]:
    if name in ("gyro", "camera", "points"):
        swing = base
    elif name == "clean":
        swing = synth.make_swing(base.seed, replace(sim, outliers=0.0), base=base)
    elif name == "dirty":
        swing = synth.make_swing(base.seed, replace(sim, outliers=0.05), base=base)
    elif name in ("markov_plain", "markov_bias"):
        swing = synth.make_swing(base.seed, replace(sim, markov_depth=True), base=base)
    else:
        raise ValueError(f"no variant is called {name!r}; the variants are {sorted(VARIANTS)}")
    if name == "markov_plain":
        config = replace(config, depth_bias=False)
    elif name == "markov_bias":
        config = replace(config, depth_bias=True)
    watch = None if name in ("camera", "points") else swing.watch
    sources: list[FactorSource] = [arm_points(swing)] if name == "points" else []
    return swing, watch, config, sources


def run_seed(seed: int, variants: Sequence[str] = tuple(VARIANTS), config: FusionConfig = FusionConfig(),
             sim: synth.SynthConfig = synth.SynthConfig()) -> dict[str, Score]:
    """Simulate swing number `seed` and fuse it every way asked: {variant: Score}."""
    base = synth.make_swing(seed, sim)
    out: dict[str, Score] = {}
    for name in variants:
        swing, watch, cfg, sources = _setup(name, base, sim, config)
        wall, cpu = time.perf_counter(), time.process_time()
        result = fuse(swing.times, swing.joints, watch=watch, hand=swing.hand, config=cfg, sources=sources)
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
        out[name] = score(swing, result, name, wall, cpu)
    return out


__all__ = ["Check", "Score", "VARIANTS", "Z_NAMES", "arm_points", "run_seed", "score", "truth_at_contact"]
