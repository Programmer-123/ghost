"""Every ASSUMED setting of the teachloop simulation, in one place. Owner: aryan.

Nothing here was measured. Each value is a guess chosen to make a plausible toy world, and the results of the
experiment and the power study depend on them. The ones that drive the result most are marked DRIVER. Change a
value here (or pass a replaced copy with dataclasses.replace) and every module picks it up; nothing else in the
package holds a magic number for the people, the cues or the robot.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

ASSUMED = "ASSUMED"


@dataclass(frozen=True)
class TaskParams:
    """The planar pushing task (metres, seconds, radians)."""

    dt: float = 0.05  # control step
    steps: int = 160  # 8 s per episode
    half_size: float = 0.05  # the box is a 10 cm square
    limit_c: float = 0.04  # limit-surface length: how hard the box is to turn compared with sliding it
    pusher_radius: float = 0.015
    v_max: float = 0.40  # the fastest the pusher can move
    coast: float = 0.75  # each step the box keeps this share of last step's motion (damped sliding)
    goal: tuple[float, float, float] = (0.35, 0.0, 0.0)  # x, y, heading
    start_y: float = 0.04  # box start y drawn from +-start_y
    start_theta: float = 0.30  # box start heading drawn from +-start_theta
    pusher_start: tuple[float, float] = (-0.20, 0.08)  # pusher start x, and y drawn from +-this
    tol_pos: float = 0.03  # success: box centre within 3 cm of the goal
    tol_angle: float = 0.15  # and heading within 0.15 rad (8.6 degrees)


@dataclass(frozen=True)
class ExpertParams:
    """The hand-written controller every simulated person is a noisy, habit-bent copy of."""

    cruise: float = 0.20  # pushing speed far from the goal
    slow_gain: float = 1.2  # near the goal speed = slow_gain * distance left + slow_floor
    slow_floor: float = 0.03
    k_theta: float = 0.15  # metres of contact offset per radian of heading error
    k_lateral: float = 6.0  # desired heading per metre of sideways error
    max_heading: float = 0.35
    max_offset_frac: float = 0.8  # contact offset at most this share of the half side
    approach_gain: float = 4.0


@dataclass(frozen=True)
class PopulationParams:
    """The simulated people and how they learn. DRIVER marks the values the verdict depends on most."""

    faults: tuple[str, ...] = ("off_centre", "stops_short", "too_fast", "inconsistent", "jerky")
    habits_min: int = 1
    habits_max: int = 2
    severity_low: float = 0.4  # a planted habit's severity is drawn from U(low, high); 1 is the worst modelled
    severity_high: float = 1.0
    noise_low: float = 0.010  # motor noise (m/s) of the most skilled person
    noise_high: float = 0.045  # of the least skilled
    noise_rho: float = 0.8  # motor noise is smooth: AR(1) with this step-to-step correlation
    practice_noise: float = 0.10  # DRIVER: share of motor noise practice removes per 50 demos
    practice_habit: float = 0.08  # DRIVER: share of every habit practice removes per 50 demos
    cue_mean: float = 0.60  # DRIVER: share of the targeted habit a correct cue removes, on average
    cue_sd: float = 0.25  # DRIVER: person-to-person spread of that share
    wrong_cue: float = 0.03  # share of each real habit a cue on a habit the person lacks removes
    list_dilution: float = 0.5  # DRIVER: a list of five cues at once lands at this share of one cue's effect
    # habit size -> behaviour (metres, m/s, probabilities)
    off_centre_bias: float = 0.030
    stops_short_dist: float = 0.06
    too_fast_speed: float = 1.0  # cruise multiplied by (1 + this * severity)
    too_fast_slow: float = 4.0  # slow-down gain multiplied by (1 + this * severity)
    inconsistent_bias: float = 0.035  # per-demo random offset, +- this * severity
    inconsistent_heading: float = 0.8  # per-demo random heading gain spread
    jerky_pause: float = 0.15  # chance per step of starting a pause, times severity
    jerky_noise: float = 0.05  # extra jittery noise (m/s), times severity


@dataclass(frozen=True)
class CoachParams:
    """Coach (c): the rules ranking. Severity scales map a measured feature to 0..1."""

    cue_belief: float = 0.6  # the share of a habit the coach believes one cue removes (its own prior, not the truth)
    sensitivity: float = 45.0  # DRIVER: robot success points per unit of habit severity removed (prior)
    practice_prior: float = 3.0  # points of robot gain expected from practice alone per block
    forecast_sd: float = 12.0  # spread of the forecast, points; the 90 % interval is +-1.645 sd
    probe_demos: int = 10  # demos after the cue before the coach re-measures
    switch_ratio: float = 0.3  # switch cue when the targeted feature fell by less than this share of predicted
    # feature -> (reference value of an expert, the excess that counts as severity 1)
    scales: dict[str, tuple[float, float]] = field(default_factory=lambda: {
        "off_centre": (0.010, 0.150),
        "stops_short": (0.000, 0.050),
        "too_fast": (0.140, 0.160),
        "inconsistent": (0.050, 0.100),
        "jerky": (0.010, 0.300),
    })


@dataclass(frozen=True)
class LearnerParams:
    """The robot: k-nearest-neighbour behaviour cloning."""

    k: int = 7
    eval_starts: int = 100  # held-out start states per robot test
    eval_seed: int = 20270319  # the same held-out starts for every robot
    feature_scale: tuple[float, ...] = (0.05, 0.05, 0.10, 0.10, 0.20)


@dataclass(frozen=True)
class Params:
    task: TaskParams = field(default_factory=TaskParams)
    expert: ExpertParams = field(default_factory=ExpertParams)
    population: PopulationParams = field(default_factory=PopulationParams)
    coach: CoachParams = field(default_factory=CoachParams)
    learner: LearnerParams = field(default_factory=LearnerParams)


def as_report(params: Params) -> dict[str, Any]:
    """Every setting as a labelled JSON-ready dict."""
    out: dict[str, Any] = {"label": ASSUMED}
    for name, part in asdict(params).items():
        out[name] = {"label": ASSUMED, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in part.items()}}
    scales = out["coach"]["scales"]
    out["coach"]["scales"] = {k: {"reference": v[0], "excess_at_one": v[1], "label": ASSUMED}
                              for k, v in scales.items()}
    return out
