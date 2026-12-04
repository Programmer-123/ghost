"""The pass bars, measured: fuse simulated swings and score each against the truth. Owner: aryan.

Shared by the tests (a few swings) and by `python -m fusion.validate` (200 swings). Every swing here comes
from fusion/synth.py, so every number this file makes is MOCK.

    run_seed(seed)              one simulated swing fused every way the bars need -> {variant: Score}
    table(runs)                 the bars F1 to F10 and F12 from many seeds -> list of Check
    rigid_forearm_check()       bar F11
    toy_source_check()          bar F13
    model_truth_check()         REPORT: the error bars when the truth is drawn from the model itself
    smoothing_bias_check(runs)  REPORT: how much of the mean error at contact is the smoother's own bias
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
from fusion.config import (ARM, BONES, GROUP_OF, MOCK, SLOT, SOLVED, FusionConfig, WatchWindow, nominal_mounting,
                           pronation_sign)
from fusion.core import FusionResult, fuse
from fusion.layout import Factor, FactorSource, Layout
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
        tag = f"  [{self.label}]" if self.label else ""  # no label on a line that carries no number about a swing
        return f"{self.id:<5} {self.verdict:<6} {value:>12}  bar: {self.bar:<22} {self.words}{tag}"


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
    held_out: dict[str, float] | None  # check R2 rehearsed: the camera-only fuse against the (MOCK) gyro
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
    from fusion.real import held_out_gyro  # here, because fusion.real imports this module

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
    held = None
    if result.forearm_R is None and swing.watch is not None:  # fused without the watch: the gyro is held out
        held = held_out_gyro(swing.times, swing.joints, result, swing.watch, swing.hand)
    return Score(
        seed=swing.seed, variant=variant, n=int(seen.sum()), raw_sq=raw_sq, fused_sq=fused_sq,
        direction_err_deg=direction, err=err, sd=sd, held_out=held,
        bone_dev_m=float(np.max(np.abs(lengths - result.bone_lengths))),
        bone_err_m=result.bone_lengths - swing.motion.bone_lengths,
        mount_err_deg=mount, mount_axis_err_deg=axis, mount_twist_err_deg=twist, mount_twist_floor_deg=floor,
        saturated_s=float(diag["saturated_s"]), clipped=swing.clipped, peak_roll_dps=swing.peak_roll_dps,
        seconds=seconds, cpu_seconds=cpu_seconds, iterations=int(diag["iterations"]),
        converged=bool(diag["converged"]), outliers_flagged=int(diag["outliers"]),
        noise={k: float(v) for k, v in diag["noise"].items()
               if isinstance(v, (int, float)) and not isinstance(v, bool)})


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


# ---- the table ----------------------------------------------------------------------------------------------------

def pooled_rms(scores: Sequence[Score], which: str, axes: slice = slice(None)) -> float:
    """Root mean square error (m) over every scored joint of every swing: which = "raw_sq" or "fused_sq"."""
    return float(np.sqrt(sum(float(getattr(s, which)[axes].sum()) for s in scores) / max(sum(s.n for s in scores), 1)))


def z_stats(scores: Sequence[Score], name: str) -> tuple[float, float]:
    """(sd, mean) of z = (estimate - truth) / stated sd over the swings."""
    z = np.array([s.z(name) for s in scores])
    return float(np.std(z, ddof=1)), float(np.mean(z))


def _le(id_: str, words: str, value: float, limit: float) -> Check:
    return Check(id_, words, value, f"<= {limit:g}", "PASS" if value <= limit else "FAIL")


def _between(id_: str, words: str, value: float, lo: float, hi: float) -> Check:
    return Check(id_, words, value, f"{lo:g} to {hi:g}", "PASS" if lo <= value <= hi else "FAIL")


def _report(id_: str, words: str, value: float | str) -> Check:
    return Check(id_, words, value, "none", "REPORT")


Z_WORDS = {"elbow_angle_deg": "elbow angle", "wrist_speed_mps": "wrist speed",
           "shoulder_past_hip_deg": "shoulder-past-hip turn"}


def _calibration(id_: str, scores: Sequence[Score], what: str, sd_band: tuple[float, float] | None,
                 mean_limit: float | None) -> list[Check]:
    out = []
    for i, name in enumerate(Z_NAMES):
        sd, mean = z_stats(scores, name)
        words = f"{what}: {Z_WORDS[name]} at contact, sd of z"
        out.append(_between(f"{id_}.{2 * i + 1}", words, sd, *sd_band) if sd_band else
                   _report(f"{id_}.{2 * i + 1}", words, sd))
        words = f"{what}: {Z_WORDS[name]} at contact, |mean of z|"
        out.append(_le(f"{id_}.{2 * i + 2}", words, abs(mean), mean_limit) if mean_limit is not None else
                   _report(f"{id_}.{2 * i + 2}", words, abs(mean)))
    return out


def table(runs: Sequence[dict[str, Score]]) -> list[Check]:
    """The pass bars F1 to F10 and F12 from many seeds, each run a dict from run_seed(). A variant that is
    missing from the runs leaves its lines out."""
    def have(*names: str) -> bool:
        return all(all(n in r for n in names) for r in runs)

    def col(name: str) -> list[Score]:
        return [r[name] for r in runs]

    out: list[Check] = []
    n = len(runs)
    if have("gyro"):
        g = col("gyro")
        out.append(_le("F1a", f"racket-arm position error, fused / raw, camera and gyro ({n} swings)",
                       pooled_rms(g, "fused_sq") / pooled_rms(g, "raw_sq"), 0.60))
        out.append(_le("F1b", "the same along the depth axis alone",
                       pooled_rms(g, "fused_sq", slice(2, 3)) / pooled_rms(g, "raw_sq", slice(2, 3)), 0.50))
        out.append(_report("F1c", "racket-arm position error, fused, camera and gyro (m)", pooled_rms(g, "fused_sq")))
        out.append(_report("F1d", "racket-arm position error, raw (m)", pooled_rms(g, "raw_sq")))
    if have("camera"):
        c = col("camera")
        out.append(_le("F2", "racket-arm position error, fused / raw, camera alone",
                       pooled_rms(c, "fused_sq") / pooled_rms(c, "raw_sq"), 0.75))
    if have("gyro", "camera"):
        g, c = col("gyro"), col("camera")
        with_gyro = float(np.sqrt(np.mean([s.direction_err_deg**2 for s in g])))
        alone = float(np.sqrt(np.mean([s.direction_err_deg**2 for s in c])))
        out.append(_le("F3a", "forearm direction error at contact, with gyro / camera alone", with_gyro / alone, 0.70))
        out.append(_report("F3b", "forearm direction error at contact, with gyro (deg, root mean square)", with_gyro))
        out.append(_report("F3c", "forearm direction error at contact, camera alone (deg, root mean square)", alone))
    if have("gyro"):
        out += _calibration("F4", col("gyro"), "white noise, camera and gyro", (0.85, 1.20), 0.2)
    if have("camera"):
        out += _calibration("F4c", col("camera"), "white noise, camera alone", (0.85, 1.20), 0.2)
    if have("gyro"):
        for i, name in enumerate(("wrist_height_m", "forearm_cross_rate_dps", "forearm_roll_rate_dps")):
            sd, mean = z_stats(col("gyro"), name)
            out.append(_report(f"F4r.{2 * i + 1}", f"white noise, camera and gyro: {name}, sd of z", sd))
            out.append(_report(f"F4r.{2 * i + 2}", f"white noise, camera and gyro: {name}, |mean of z|", abs(mean)))
    if have("markov_plain"):
        out += _calibration("F5p", col("markov_plain"), "Markov depth noise, white-noise model", None, None)
    if have("markov_bias"):
        b = col("markov_bias")
        out += _calibration("F5", b, "Markov depth noise, depth-bias model (the default)", (0.80, 1.30), None)
        kept = float(np.mean([s.noise.get("depth_bias_sd_m", 0.0) > 0.0 for s in b]))
        out.append(_report("F5k", "Markov depth noise: share of swings where the depth-bias model was kept", kept))
    if have("gyro"):
        g = col("gyro")
        kept = float(np.mean([s.noise.get("depth_bias_sd_m", 0.0) > 0.0 for s in g]))
        out.append(_report("F5w", "white noise: share of swings where the depth-bias model was kept", kept))
        out.append(_le("F6a", "worst gap between an output bone and its length, any frame (m)",
                       max(s.bone_dev_m for s in g), 1e-6))
        out.append(_le("F6b", "bone lengths against the truth, median absolute error (m)",
                       float(np.median(np.abs(np.concatenate([s.bone_err_m for s in g])))), 0.01))
        calm = [s for s in g if not s.clipped]
        if calm:
            out.append(_le("F7a", f"mounting rotation error, median over the {len(calm)} swings that do not clip (deg)",
                           float(np.median([s.mount_err_deg for s in calm])), 6.0))
            out.append(_report("F7b", "its part the data can see: the forearm's axis in watch axes (deg, median)",
                               float(np.median([s.mount_axis_err_deg for s in calm]))))
            out.append(_report("F7c", "its part no factor sees: the turn about the forearm's own axis (deg, median)",
                               float(np.median([s.mount_twist_err_deg for s in calm]))))
            out.append(_report("F7d", "the same turn for a perfect estimator with the same prior (deg, median)",
                               float(np.median([s.mount_twist_floor_deg for s in calm]))))
    if have("clean", "dirty"):
        out.append(_le("F8", "racket-arm error with 5% outliers / with none, camera and gyro",
                       pooled_rms(col("dirty"), "fused_sq") / pooled_rms(col("clean"), "fused_sq"), 1.15))
    if have("gyro", "camera"):
        pairs = [(r["gyro"], r["camera"]) for r in runs if r["gyro"].clipped]
        if pairs:
            ratio = pooled_rms([p[0] for p in pairs], "fused_sq") / pooled_rms([p[1] for p in pairs], "fused_sq")
            out.append(_le("F9a", f"the {len(pairs)} swings that clip the gyro: arm error with gyro / camera alone",
                           ratio, 1.05))
            least = min(p[0].saturated_s for p in pairs)
            out.append(Check("F9b", "the smallest saturated_s reported on a swing that clips (s)", least, "> 0",
                             "PASS" if least > 0.0 else "FAIL"))
        else:
            out.append(_report("F9", "no simulated swing clipped the gyro", "none"))
    if have("gyro"):
        g = col("gyro")
        out.append(_le("F10a", "one swing with gyro, median wall-clock seconds on one thread",
                       float(np.median([s.seconds for s in g])), 3.0))
        out.append(_report("F10b", "one swing with gyro, median processor seconds",
                           float(np.median([s.cpu_seconds for s in g]))))
        out.append(_report("F10c", "solver iterations with gyro, mean", float(np.mean([s.iterations for s in g]))))
        every = [s for r in runs for s in r.values()]
        out.append(_report("F10d", "share of all solves that converged", float(np.mean([s.converged for s in every]))))
    if have("points", "camera"):
        depth = slice(2, 3)
        out.append(_le("F12", "arm depth error with 3D points added / camera alone",
                       pooled_rms(col("points"), "fused_sq", depth)
                       / pooled_rms(col("camera"), "fused_sq", depth), 0.50))
    if have("camera"):
        held = [s.held_out for s in col("camera") if s.held_out is not None]
        if held:
            out.append(_report("R2m.a", f"check R2 rehearsed on {len(held)} simulated swings: share where the "
                               "camera-only fused forearm agrees with the held-out gyro better than the raw joints",
                               float(np.mean([h["fused_rms_dps"] < h["raw_rms_dps"] for h in held]))))
            out.append(_report("R2m.b", "the same: fused against gyro, root mean square (deg/s), median swing",
                               float(np.median([h["fused_rms_dps"] for h in held]))))
            out.append(_report("R2m.c", "the same: raw joints against gyro, root mean square (deg/s), median swing",
                               float(np.median([h["raw_rms_dps"] for h in held]))))
    return out


# ---- bar F11: a rigid forearm turning at a known constant rate ------------------------------------------------------

def rigid_forearm(rate_dps: float = 600.0, frames: int = 110, fps: float = 240.0, hand: str = "R"
                  ) -> tuple[np.ndarray, np.ndarray, WatchWindow, np.ndarray]:
    """(frame times, joints (K, 33, 3), watch window, the true forearm rotations (K, 3, 3)) for bar F11.

    A still body from the simulator; its racket forearm turns about the elbow at a constant rate, about an axis
    60 degrees off its own length, so it both swings and rolls. No noise anywhere, and the watch sits exactly at
    the nominal mounting."""
    motion = synth.make_motion(np.random.default_rng([11, 0]), synth.SynthConfig(hand=hand))
    times = 10.0 + np.arange(frames) / fps
    pose = motion.joints(np.array(0.0))
    R0 = motion.forearm_R(np.array(0.0))
    axis = R0 @ np.array([np.cos(np.radians(60.0)), np.sin(np.radians(60.0)), 0.0])
    turn = so3.exp(axis * (np.radians(rate_dps) * (times - times[0]))[:, None])
    a = ARM[hand]
    el, wr = SLOT[a["el"]], SLOT[a["wr"]]
    P = np.broadcast_to(pose, (frames, 12, 3)).copy()
    P[:, wr] = P[:, el] + (turn @ (pose[wr] - pose[el]))
    joints = np.full((frames, 33, 3), np.nan)
    joints[:, list(SOLVED)] = P
    nominal = nominal_mounting(hand)
    tg = np.arange(times[0] - 0.05, times[-1] + 0.05, 0.01)
    body_rate = R0.T @ axis * np.radians(rate_dps)  # constant in the forearm's own axes
    watch = WatchWindow(t=tg, gyro=np.broadcast_to(nominal.T @ body_rate, (len(tg), 3)).copy(), mounting=nominal,
                        mock=True, source="fusion.checks.rigid_forearm (MOCK)")
    return times, joints, watch, turn @ R0


def rigid_forearm_check() -> Check:
    """Bar F11: the forearm's orientation is recovered to 0.1 degrees in every frame."""
    times, joints, watch, truth = rigid_forearm()
    result = fuse(times, joints, watch=watch)
    err = np.degrees(np.linalg.norm(so3.log(np.swapaxes(truth, -1, -2) @ result.forearm_R), axis=1))
    return _le("F11", "a rigid forearm turning at a constant 600 deg/s: worst orientation error (deg)",
               float(err.max()), 0.1)


# ---- bar F13: a new source in a few lines -------------------------------------------------------------------------

class AnkleHeight(FactorSource):
    """A toy source: something (a floor sensor, say) gives the height of each ankle in every frame."""

    name = "ankle_height"

    def __init__(self, height: np.ndarray, sd: float = 0.003) -> None:
        self.height, self.sd = np.asarray(height, dtype=float), sd  # (K, 2) m: left and right ankle

    def factors(self, layout: Layout) -> list[Factor]:
        frame = np.repeat(np.arange(layout.K), 2)
        ankle = np.tile([SLOT[27], SLOT[28]], layout.K)
        target = self.height.reshape(-1, 1)
        up = np.zeros((len(frame), 1, 3))
        up[:, 0, 1] = 1.0
        return [Factor(self.name, ("p",), (frame * 12 + ankle,), residual=lambda p: p[:, 1:2] - target,
                       jacobian=lambda p: (up,), sd=self.sd, linear=True)]


def toy_source_check(seed: int = 0) -> Check:
    """Bar F13, as far as a command can show it: the toy source above is under 40 lines, plugs into fuse() through
    `sources` alone, and pulls the ankles to the heights it gives. (The tests add another one of their own.)"""
    import inspect

    lines = len(inspect.getsource(AnkleHeight).splitlines())
    swing = synth.make_swing(seed, synth.SynthConfig(gyro=False))
    truth = swing.motion.joints(swing.rel)[:, [SLOT[27], SLOT[28]], 1]
    solved = list(SOLVED)

    def ankle_error(result: FusionResult) -> float:
        return float(np.sqrt(np.mean((result.joints[:, solved][:, [SLOT[27], SLOT[28]], 1] - truth) ** 2)))

    plain = fuse(swing.times, swing.joints, hand=swing.hand)
    with_toy = fuse(swing.times, swing.joints, hand=swing.hand, sources=[AnkleHeight(truth)])
    works = "ankle_height" in with_toy.diagnostics["sources"] and ankle_error(with_toy) < 0.5 * ankle_error(plain)
    return Check("F13", "a toy source added through fuse(sources=...) without touching core.py: its lines of code",
                 float(lines), "< 40, and it works", "PASS" if lines < 40 and works else "FAIL")


# ---- the machinery on its own: truth drawn from the model -----------------------------------------------------------

def model_truth_swing(seed: int, q: dict[str, float], sd_plane: float = 0.015, kappa: float = 4.0
                      ) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """(times, noisy joints (K, 33, 3), the frame read off, true joints (12, 3) and velocities (12, 3) there).

    Every joint's path is drawn from the motion prior itself (white noise on acceleration of strength q), out
    from a simulated swing's pose and velocities at contact, and seen through white noise. There are no bones in
    this world: it tests the error bars' arithmetic, not the model of a body."""
    rng = np.random.default_rng([seed, 7])
    cfg = synth.SynthConfig()
    motion = synth.make_motion(np.random.default_rng([seed, 0]), cfg)
    times, t_contact, _ = synth.frame_times(np.random.default_rng([seed, 1]), cfg)
    c = int(np.argmin(np.abs(times - t_contact)))
    K = len(times)
    qj = np.array([q[GROUP_OF[j]] for j in SOLVED])[:, None]
    P, V = np.zeros((K, 12, 3)), np.zeros((K, 12, 3))
    P[c], V[c] = motion.joints(np.array(times[c] - t_contact)), motion.velocities(np.array(times[c] - t_contact))
    for step in (1, -1):  # forwards from the middle frame, then backwards (the same process with time reversed)
        k = c
        while 0 <= k + step < K:
            dt = abs(times[k + step] - times[k])
            a, b = rng.normal(size=(12, 3)), rng.normal(size=(12, 3))
            wp = np.sqrt(qj) * dt**1.5 / np.sqrt(3.0) * a
            wv = np.sqrt(qj) * (np.sqrt(3.0) / 2.0 * dt**0.5 * a + 0.5 * dt**0.5 * b)
            P[k + step] = P[k] + step * dt * V[k] + wp
            V[k + step] = V[k] + step * wv
            k += step
    joints = np.full((K, 33, 3), np.nan)
    joints[:, list(SOLVED)] = P + rng.normal(size=P.shape) * np.array([sd_plane, sd_plane, kappa * sd_plane])
    return times, joints, c, P[c], V[c]


def model_truth_check(swings: int = 60) -> list[Check]:
    """Calibration when the truth is a draw from the model's own prior and the scales are known: sd of z should be
    1 and its mean 0, whatever a real swing does. REPORT lines: no bar was registered for this."""
    q = {"arm": 60.0, "trunk": 2.0, "leg": 0.2}
    config = FusionConfig(sd_plane=0.015, kappa=4.0, q=q, depth_bias=False, bone_sd=1e3, bone_prior_sd=1e3,
                          hip_centre_sd=None)
    names = ("elbow_angle_deg", "wrist_speed_mps")
    z: dict[str, list[float]] = {name: [] for name in names}
    for seed in range(swings):
        times, joints, c, P, V = model_truth_swing(seed, q)
        got = fuse(times, joints, config=config).read_off(float(times[c]), rigid=False)
        truth = {"elbow_angle_deg": float(readoff.elbow_angle_deg(P, "R")),
                 "wrist_speed_mps": float(readoff.wrist_speed_mps(V, "R"))}
        for name in names:
            z[name].append((got[name][0] - truth[name]) / got[name][1])
    out = []
    for i, name in enumerate(names):
        out.append(_report(f"M1.{2 * i + 1}", f"truth drawn from the model itself ({swings} draws): {Z_WORDS[name]}, "
                           "sd of z", float(np.std(z[name], ddof=1))))
        out.append(_report(f"M1.{2 * i + 2}", f"truth drawn from the model itself: {Z_WORDS[name]}, |mean of z|",
                           abs(float(np.mean(z[name])))))
    return out


# ---- where the mean of z comes from: the smoother's own bias ------------------------------------------------------

def smoothing_bias_check(runs: Sequence[dict[str, Score]], swings: int = 60) -> list[Check]:
    """REPORT lines that take bar F4's mean of z apart, on the first `swings` runs that have the camera-only fuse.

    Each swing's noise-free truth is fused with the scales that were fitted on the noisy swing. Whatever error
    is left at contact has nothing to do with noise: it is what a prior that treats every moment of the swing
    alike does to a swing whose middle is its fastest part. That error is then taken off the noisy fuse's error
    before z is formed again."""
    scores = [r["camera"] for r in runs if "camera" in r][:swings]
    if len(scores) < 2:
        return []
    own: dict[str, list[float]] = {name: [] for name in Z_NAMES}
    for s in scores:
        swing = synth.make_swing(s.seed, synth.SynthConfig(gyro=False))
        given = FusionConfig(sd_plane=s.noise["sd_plane_m"], kappa=s.noise["kappa"], depth_bias=False,
                             q={"arm": s.noise["q_arm"], "trunk": s.noise["q_trunk"], "leg": s.noise["q_leg"]})
        got = fuse(swing.times, swing.motion.landmarks(swing.rel), hand=swing.hand, config=given)
        got = got.read_off(swing.t_contact)
        truth = truth_at_contact(swing)
        for name in Z_NAMES:
            d = float(got[name][0]) - float(truth[name])
            own[name].append((d + 180.0) % 360.0 - 180.0 if name == "shoulder_past_hip_deg" else d)
    out = []
    n = len(scores)
    for i, name in enumerate(Z_NAMES):
        err = np.array([s.err[name] for s in scores])
        sd = np.array([s.sd[name] for s in scores])
        bias = np.array(own[name])
        z = (err - bias) / sd
        unit = readoff.UNITS[name]
        what = Z_WORDS[name]
        out += [
            _report(f"S1.{4 * i + 1}", f"camera alone, {n} swings: {what}, mean error at contact ({unit})",
                    float(err.mean())),
            _report(f"S1.{4 * i + 2}", f"the same swings with no noise and the same scales: {what}, mean error "
                    f"({unit}): the smoother's own bias", float(bias.mean())),
            _report(f"S1.{4 * i + 3}", f"{what}: sd of z once each swing's own bias is taken off",
                    float(np.std(z, ddof=1))),
            _report(f"S1.{4 * i + 4}", f"{what}: |mean of z| once it is taken off", abs(float(np.mean(z)))),
        ]
    return out


__all__ = ["AnkleHeight", "Check", "Score", "VARIANTS", "Z_NAMES", "arm_points", "model_truth_check",
           "model_truth_swing", "pooled_rms", "rigid_forearm", "rigid_forearm_check", "run_seed", "score",
           "smoothing_bias_check", "table", "toy_source_check", "truth_at_contact", "z_stats"]
