"""The MOCK simulator: a session whose causal slopes, confounding, noise and drift are planted. Owner: aryan.

Every number it makes is MOCK. It mirrors model/synthetic.py: the same ten blocks (BLOCKS), the same feature
means and spreads (BASE), and a ball that follows that generator's rules, written here as straight lines (SLOPES:
least squares on model.synthetic.session gives the same numbers, and a test checks it). It adds what that
generator lacks:

    mishit      an unmeasured number m per hit, standard normal. It moves the MEASURED value of one feature by
                mishit_x spreads and the outcome by g metres, so hits covary through m as well as through the
                swing. g is set so that the within slope of that outcome on that feature is planted_bias times
                too big:  within = (b v + l g) / (v + l^2 + e^2) = (1 + planted_bias) b, with v the feature's
                true variance inside a block, l the mishit's push on the measured value and e the noise sd.
    noise       measurement noise of a known sd on every feature (noise_sd spreads), which flattens slopes.
    drift       a straight-line change across the session in the outcomes and the features.
    block noise each block's outcomes move together by a random amount (block_sd), as a warming ball would.
    spill-over  each instruction also moves a second feature by spill spreads (SPILL): a compound treatment.

The ball's causal rule uses the TRUE features (before the mishit's push and the noise):

    y = y0 + sum_j b_j (x_true_j - base_j) + g m + block noise + drift + hit noise
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from model.data import FEATURES, OUTCOMES
from model.synthetic import BASE, BLOCKS

from causal.core import NORMAL, CausalError, Hits
from causal.plan import INSTRUCTIONS, kind_of

LABEL = "MOCK"
# Causal slopes, outcome -> feature -> change in the outcome per unit of the feature. Linearised from
# model/synthetic.py at its 5 m hitting spot (launch angle to wall height: 0.0895 m per degree).
SLOPES: dict[str, dict[str, float]] = {
    "speed_launch_mps": {"hand_speed_mps": 4.2},
    "wall_y_m": {"forearm_roll_deg": -0.0224, "contact_height_m": 1.90, "hand_speed_mps": 0.018},
    "wall_x_m": {"hand_vs_front_foot_m": 3.50, "shoulder_turn_deg": -0.0134},
}
Y0 = {"speed_launch_mps": 42.0, "wall_y_m": 1.32, "wall_x_m": 0.90}
HIT_NOISE = {"speed_launch_mps": 1.06, "wall_y_m": 0.061, "wall_x_m": 0.114}  # one ball's own noise sd
# The second feature each instruction also moves, in that feature's spreads: instruction -> (feature, sign).
SPILL: dict[str, tuple[str, float]] = {
    "slow": ("shoulder_turn_deg", -1.0), "hard": ("shoulder_turn_deg", +1.0),
    "early": ("elbow_deg", +1.0), "late": ("elbow_deg", -1.0),
    "open": ("contact_height_m", +1.0), "closed": ("contact_height_m", -1.0),
    "big-turn": ("hand_speed_mps", +1.0), "arm-only": ("hand_speed_mps", -1.0),
}


@dataclass(frozen=True)
class World:
    """What is planted. world() is the default MOCK world; each check changes one or two knobs with replace()."""

    per_block: int = 19
    strength: float = 1.0  # every instruction's planned shift times this
    weak: dict[str, float] = field(default_factory=dict)  # instruction -> its target's shift in spreads instead
    planted_bias: float = 1.0  # the within slope of confound_y on confound_x is (1 + this) times the causal one
    confound_x: str = "forearm_roll_deg"
    confound_y: str = "wall_y_m"
    mishit_x: float = 0.5  # the mishit's push on the measured feature, in the feature's true spreads
    noise_sd: float = 0.3  # measurement noise on every feature, in the feature's true spreads
    spill: float = 0.5  # each instruction's push on its second feature, in that feature's spreads
    block_sd: dict[str, float] = field(default_factory=lambda: {"speed_launch_mps": 0.5, "wall_y_m": 0.04,
                                                                "wall_x_m": 0.04})
    feature_block_sd: float = 0.0  # block noise on the features, in spreads (a re-seated strap would add some)
    drift: dict[str, float] = field(default_factory=lambda: {"speed_launch_mps": 0.5, "wall_y_m": 0.04,
                                                             "wall_x_m": 0.0})  # first hit to last, outcome units
    feature_drift: float = 0.0  # the same for every feature, in spreads
    effects: float = 1.0  # every causal slope times this (0 = the swing does nothing to the ball)
    blocks: tuple[str, ...] = tuple(BLOCKS)  # the plan, in played order


def world(**changes: object) -> World:
    return replace(World(), **changes)


def clean_world(**changes: object) -> World:
    """No confounding, no measurement noise, no spill-over, no drift: the model's world is the causal one.
    Block noise stays, because real blocks have it."""
    base = World(planted_bias=0.0, noise_sd=0.0, spill=0.0, drift={}, feature_drift=0.0)
    return replace(base, **changes)


@dataclass(frozen=True)
class Truth:
    """What was planted, for the checks."""

    slopes: dict[str, dict[str, float]]  # the causal slopes in force (SLOPES times effects)
    mishit_y: float  # g: metres of confound_y per unit of mishit
    within_plim: float  # what the within slope of confound_y on confound_x tends to with many hits
    noise_sd: dict[str, float]  # feature -> the planted measurement noise sd, in the feature's unit
    feature_shift: np.ndarray  # (blocks, features) each block's planted shift of the true features from normal
    outcome_shift: np.ndarray  # (blocks, outcomes) what those shifts do to the ball through the causal slopes
    measured_within_sd: dict[str, float]  # feature -> spread of the measured value inside a block
    block_mean_sd: dict[str, float]  # outcome -> sd of a block's mean about its expectation


def planned_shifts(w: World) -> np.ndarray:
    """(blocks, features): the true shift each block's instruction plants, spill-over included."""
    out = np.zeros((len(w.blocks), len(FEATURES)))
    for b, name in enumerate(w.blocks):
        kind = kind_of(name)
        if kind == NORMAL:
            continue
        if name not in BLOCKS:
            raise CausalError(f"the simulator has no block called {name!r}: use the names in model.synthetic.BLOCKS")
        for f, shift in BLOCKS[name].items():
            out[b, FEATURES.index(f)] += w.strength * shift
        if kind in INSTRUCTIONS:
            inst = INSTRUCTIONS[kind]
            if kind in w.weak:
                out[b, FEATURES.index(inst.target)] = inst.sign * w.weak[kind] * BASE[inst.target][1]
            f, sign = SPILL[kind]
            out[b, FEATURES.index(f)] += sign * w.spill * BASE[f][1]
    return out


def truth(w: World) -> Truth:
    sd = np.array([BASE[f][1] for f in FEATURES])
    slopes = {o: {f: w.effects * v for f, v in SLOPES.get(o, {}).items()} for o in OUTCOMES}
    j = FEATURES.index(w.confound_x)
    b = slopes[w.confound_y].get(w.confound_x, 0.0)
    v, lam, e = sd[j] ** 2, w.mishit_x * sd[j], w.noise_sd * sd[j]
    g = 0.0
    if w.planted_bias and lam > 0:
        g = ((1.0 + w.planted_bias) * b * (v + lam ** 2 + e ** 2) - b * v) / lam
    elif w.planted_bias:
        raise CausalError("a planted bias needs mishit_x above 0: the mishit has to move the measured feature")
    lam_used = lam if w.planted_bias else 0.0
    within = (b * v + lam_used * g) / (v + lam_used ** 2 + e ** 2)
    shifts = planned_shifts(w)
    B = np.array([[slopes[o].get(f, 0.0) for f in FEATURES] for o in OUTCOMES])  # (outcomes, features)
    meas = {f: float(np.sqrt(sd[i] ** 2 * (1.0 + w.noise_sd ** 2) + (lam_used ** 2 if i == j else 0.0)))
            for i, f in enumerate(FEATURES)}
    block_mean = {}
    for k, o in enumerate(OUTCOMES):
        var = HIT_NOISE[o] ** 2 + float(((B[k] * sd) ** 2).sum()) + (g ** 2 if o == w.confound_y else 0.0)
        block_mean[o] = float(np.sqrt(w.block_sd.get(o, 0.0) ** 2 + var / w.per_block))
    return Truth(slopes=slopes, mishit_y=float(g), within_plim=float(within),
                 noise_sd={f: float(w.noise_sd * sd[i]) for i, f in enumerate(FEATURES)}, feature_shift=shifts,
                 outcome_shift=shifts @ B.T, measured_within_sd=meas, block_mean_sd=block_mean)


def block_times(w: World) -> np.ndarray:
    """Each block's mean place in the session, on the same -0.5 to 0.5 scale simulate() uses for the drift."""
    n = len(w.blocks) * w.per_block
    when = np.linspace(-0.5, 0.5, n)
    return when.reshape(len(w.blocks), w.per_block).mean(axis=1)


def iv_plim(w: World, outcome: str, targets: tuple[str, ...]) -> np.ndarray:
    """What the block-indicator instrument estimate tends to with many hits in this world: least squares of the
    expected block means of the outcome on those of the targeted features, with an intercept and a time trend
    (as analysis.instruments controls). It differs from the causal slopes when a spill-over moves a feature
    that is left out of `targets` and that feature moves the ball: the exclusion restriction is then broken."""
    tr = truth(w)
    k = OUTCOMES.index(outcome)
    cols = [FEATURES.index(f) for f in targets]
    t = block_times(w)
    y = tr.outcome_shift[:, k] + w.drift.get(outcome, 0.0) * t
    sd = np.array([BASE[f][1] for f in targets])
    A = np.column_stack([np.ones(len(t)), t, tr.feature_shift[:, cols] + w.feature_drift * np.outer(t, sd)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef[2:]


def simulate(w: World, seed: int, session: str = "mock-causal") -> tuple[Hits, Truth]:
    """One MOCK session in this world. The same world and seed give the same hits."""
    rng = np.random.default_rng(seed)
    tr = truth(w)
    nb, n_each, p = len(w.blocks), w.per_block, len(FEATURES)
    n = nb * n_each
    block = np.repeat(np.arange(nb), n_each)
    when = np.linspace(-0.5, 0.5, n)  # each hit's place in the session, for the drift
    mu = np.array([BASE[f][0] for f in FEATURES])
    sd = np.array([BASE[f][1] for f in FEATURES])
    x_true = (mu + tr.feature_shift[block] + rng.normal(size=(n, p)) * sd
              + (w.feature_block_sd * sd) * rng.normal(size=(nb, p))[block] + w.feature_drift * sd * when[:, None])
    mishit = rng.normal(size=n)
    x_meas = x_true + rng.normal(size=(n, p)) * (w.noise_sd * sd)
    j = FEATURES.index(w.confound_x)
    if w.planted_bias:
        x_meas[:, j] += w.mishit_x * sd[j] * mishit
    Y = np.zeros((n, len(OUTCOMES)))
    for k, o in enumerate(OUTCOMES):
        b = np.array([tr.slopes[o].get(f, 0.0) for f in FEATURES])
        Y[:, k] = (Y0[o] + (x_true - mu) @ b + w.block_sd.get(o, 0.0) * rng.normal(size=nb)[block]
                   + w.drift.get(o, 0.0) * when + HIT_NOISE[o] * rng.normal(size=n))
        if o == w.confound_y:
            Y[:, k] += tr.mishit_y * mishit
    times = np.array([when[block == b].mean() for b in range(nb)])
    hits = Hits(session=session, label=LABEL, features=tuple(FEATURES), outcomes=tuple(OUTCOMES), X=x_meas, Y=Y,
                block=block, names=tuple(w.blocks), kinds=tuple(kind_of(b) for b in w.blocks), times=times,
                noise_sd=dict(tr.noise_sd))
    return hits, tr


__all__ = ["HIT_NOISE", "LABEL", "SLOPES", "SPILL", "Truth", "World", "Y0", "block_times", "clean_world", "iv_plim",
           "planned_shifts", "simulate", "truth", "world"]
