"""What the next block is worth: Bayesian linear regression, D-optimal design and decision information. Owner: aryan.

Model. For each wall outcome (height, sideways): y = b0 + z . b + e, e ~ N(0, s2), where z is the nine features
standardised on the warm-up block (centre: its mean; scale: its spread, never below half the plan's nominal
spread in model/synthetic.py BASE). The prior is conjugate, normal-inverse-gamma: (b0, b) | s2 ~ N(0, s2 V0) and
s2 ~ InvGamma(a0, b0'). The posterior after rows D (a column of ones, then z) and outcomes y is exact:

    V = (V0^-1 + D'D)^-1,   m = V D'y,   a = a0 + n/2,   b' = b0' + (y'y - y'D m) / 2.

For choosing blocks the noise is held at its posterior mean s2 = b' / (a - 1), so the coefficients are
N(m, s2 V), and one more block with rows D_new gives V_new = (V^-1 + D_new'D_new)^-1 whatever its balls do.

A block is a known shift of the feature distribution (block_model): an unplayed block's swings are drawn about
the warm-up's mean plus the plan's intended shift (model/synthetic.py BLOCKS) times how strongly this player
made the changes already played, with the warm-up's spreads; the shift itself is uncertain by half its size.

D-optimal: E[log det(V^-1 + D_new'D_new)] - log det(V^-1), averaged over draws of the block's swings. The same for
both outcomes, because they share their rows and prior.
Decision information: the expected drop, in bits, of the entropy of the decision (DecisionModel: which fix is
best for each reference fault) after the block, by Monte Carlo: draw coefficients from the posterior, simulate
the block's balls, update the posterior, and measure the decision's entropy with inner draws.
Closed form for two options decided by the sign of c . b: with mu = c.m, s^2 = c'Sc now and t^2 = c'S_new c after,
the updated mean of c.b is N(mu, s^2 - t^2) before the balls are seen, so

    IG = h(Phi(mu / s)) - E_u[ h(Phi(u / t)) ],   u ~ N(mu, s^2 - t^2),

h the binary entropy; the expectation is a one-dimensional Gauss-Hermite sum (two_option_gain). O2 checks the
Monte Carlo against it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from model.fix import SIZE_STEPS
from model.synthetic import BASE
from onboarding.plan import INTENT, FixOption

SLOPE_PRIOR = 10.0  # prior variance of a standardised slope, in units of s2: a slope's prior sd is about 3 s
INTERCEPT_PRIOR = 1e6  # the intercept's prior variance, in units of s2: as good as flat
NOISE_PRIOR_SD = 0.1  # m: the prior guess of one ball's scatter about the line
NOISE_PRIOR_A = 2.0  # the weakest inverse-gamma prior with a finite mean
MIN_SCALE_SHARE = 0.5  # a feature's scale never drops below half the plan's nominal spread
SHIFT_SD_SHARE = 0.5  # an unplayed block's shift is uncertain by half its size
UNKNOWN_SHIFT_SD = 1.5  # a block the plan doesn't name: its shift is unknown, 1.5 spreads per feature
EXECUTION_CLIP = (0.25, 2.0)
GH_NODES = 80  # Gauss-Hermite nodes for the closed form
LOG2 = math.log(2.0)


class BayesError(ValueError):
    """The regression or the design can't be computed from what was given."""


# ---- standardising and the conjugate posterior ------------------------------------------------------------------

@dataclass(frozen=True)
class Scale:
    """The warm-up's centre and spread per feature, fixed for the rest of the session."""

    features: tuple[str, ...]
    centre: np.ndarray
    scale: np.ndarray

    def z(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, float) - self.centre) / self.scale

    def rows(self, X: np.ndarray) -> np.ndarray:
        """The design rows: a column of ones, then the standardised features."""
        Z = self.z(X)
        return np.concatenate([np.ones(Z.shape[:-1] + (1,)), Z], axis=-1)


def warmup_scale(X_warmup: np.ndarray, features: tuple[str, ...]) -> Scale:
    X = np.asarray(X_warmup, float)
    if X.ndim != 2 or len(X) < 2:
        raise BayesError("the warm-up block needs at least two clean drives to set each feature's scale")
    nominal = np.array([BASE[c][1] if c in BASE else 0.0 for c in features])
    sd = X.std(axis=0, ddof=1)
    scale = np.maximum(sd, MIN_SCALE_SHARE * nominal)
    scale = np.where(scale > 1e-12, scale, 1.0)
    return Scale(features=tuple(features), centre=X.mean(axis=0), scale=scale)


@dataclass(frozen=True)
class Posterior:
    """Normal-inverse-gamma posterior: coefficients | s2 ~ N(m, s2 V), s2 ~ InvGamma(a, b)."""

    m: np.ndarray
    V: np.ndarray
    a: float
    b: float

    @property
    def s2(self) -> float:
        return self.b / (self.a - 1.0)

    @property
    def cov(self) -> np.ndarray:
        return self.s2 * self.V


def prior_precision(d: int) -> np.ndarray:
    return np.diag([1.0 / INTERCEPT_PRIOR] + [1.0 / SLOPE_PRIOR] * (d - 1))


def fit(D: np.ndarray, y: np.ndarray) -> Posterior:
    """The exact conjugate posterior for rows D (ones first) and outcomes y, from the prior above."""
    D, y = np.asarray(D, float), np.asarray(y, float)
    if D.ndim != 2 or len(D) != len(y):
        raise BayesError(f"rows {D.shape} and outcomes {y.shape} don't match")
    P = prior_precision(D.shape[1]) + D.T @ D
    V = np.linalg.inv(P)
    V = 0.5 * (V + V.T)
    m = V @ (D.T @ y)
    a0 = NOISE_PRIOR_A
    b0 = (a0 - 1.0) * NOISE_PRIOR_SD ** 2
    b = b0 + 0.5 * float(y @ y - y @ (D @ m))
    return Posterior(m=m, V=V, a=a0 + 0.5 * len(y), b=max(b, 1e-6 * b0))


def updated_V(V: np.ndarray, D_new: np.ndarray) -> np.ndarray:
    W = np.linalg.inv(np.linalg.inv(V) + D_new.T @ D_new)
    return 0.5 * (W + W.T)


def _chol(S: np.ndarray) -> np.ndarray:
    S = 0.5 * (S + S.T)
    try:
        return np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        e, Q = np.linalg.eigh(S)
        return Q * np.sqrt(np.maximum(e, 0.0))


# ---- blocks -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class BlockModel:
    """What a block's swings are expected to look like, in the features' own units."""

    name: str
    mean: np.ndarray
    spread: np.ndarray  # one swing's spread about the block's mean
    shift_sd: np.ndarray  # how unsure the block's mean is
    played: bool


def intent_vector(name: str, features: tuple[str, ...]) -> np.ndarray | None:
    """The plan's intended shift for a block, or None for a block the plan doesn't name."""
    if name not in INTENT:
        return None
    return np.array([INTENT[name].get(c, 0.0) for c in features], dtype=float)


def execution_ratio(played: dict[str, np.ndarray], scale: Scale, warmup: str) -> float:
    """How strongly this player made the plan's changes so far: the median, over played blocks with an intended
    shift, of the observed shift projected on the intended one (1.0 before any)."""
    ratios = []
    for name, X in played.items():
        want = intent_vector(name, scale.features)
        if name == warmup or want is None or not np.any(want) or len(X) == 0:
            continue
        w = want / scale.scale
        got = (np.asarray(X, float).mean(axis=0) - scale.centre) / scale.scale
        ratios.append(float(got @ w / (w @ w)))
    if not ratios:
        return 1.0
    return float(np.clip(np.median(ratios), *EXECUTION_CLIP))


def block_model(name: str, played: dict[str, np.ndarray], scale: Scale, warmup: str) -> BlockModel:
    """A played block as it was; an unplayed one from the plan's intent and this player's execution ratio."""
    if name in played and len(played[name]) >= 2:
        X = np.asarray(played[name], float)
        spread = np.maximum(X.std(axis=0, ddof=1), 1e-9)
        return BlockModel(name, X.mean(axis=0), spread, spread / math.sqrt(len(X)), True)
    want = intent_vector(name, scale.features)
    if want is None:
        return BlockModel(name, scale.centre.copy(), scale.scale.copy(), UNKNOWN_SHIFT_SD * scale.scale, False)
    shift = execution_ratio(played, scale, warmup) * want
    return BlockModel(name, scale.centre + shift, scale.scale.copy(), SHIFT_SD_SHARE * np.abs(shift), False)


def block_rows(block: BlockModel, scale: Scale, shift_noise: np.ndarray, swing_noise: np.ndarray) -> np.ndarray:
    """Design rows for draws of a block's swings: shift_noise (draws, 1, p) and swing_noise (draws, hits, p) are
    standard normals, shared between candidate blocks so their scores are compared on the same draws."""
    X = block.mean + shift_noise * block.shift_sd + swing_noise * block.spread
    return scale.rows(X)


def d_optimal_gain(V: np.ndarray, designs: np.ndarray) -> float:
    """E[log det(V^-1 + D'D)] - log det(V^-1) over the design draws (natural log)."""
    P = np.linalg.inv(V)
    base = np.linalg.slogdet(P)[1]
    return float(np.mean([np.linalg.slogdet(P + D.T @ D)[1] for D in designs]) - base)


# ---- the decision -----------------------------------------------------------------------------------------------

@dataclass
class DecisionModel:
    """Which fix option is best for each reference fault, under coefficients for wall height and wall sideways.

    For fault f, option k and size s, the change moves the fix's column by dz (standardised), so the wall point
    moves by (b_x[k], b_y[k]) * dz; the gain is the miss before minus the miss after, against the target, and each
    option keeps its best size (as model/fix.py search keeps each fix's best size). An option with no room
    (dz NaN at every size) can't be chosen; a fault with no option at all is labelled -1."""

    faults: tuple[str, ...]
    options: list[FixOption]
    z_faults: np.ndarray  # (F, p) the reference faults' swings, standardised
    col: np.ndarray  # (K,) each option's column among the features
    dz: np.ndarray  # (F, K, S) standardised column change, NaN where the size isn't allowed
    target: tuple[float, float]  # (wall sideways from the forehand wall, wall height), m

    def decide(self, beta_y: np.ndarray, beta_x: np.ndarray) -> np.ndarray:
        """Labels (..., F): the best option's index for each fault, -1 when none can be chosen."""
        tx, ty = self.target
        wy = beta_y[..., :1] + beta_y[..., 1:] @ self.z_faults.T  # (..., F)
        wx = beta_x[..., :1] + beta_x[..., 1:] @ self.z_faults.T
        by = beta_y[..., 1 + self.col]  # (..., K)
        bx = beta_x[..., 1 + self.col]
        dwy = by[..., None, :, None] * self.dz  # (..., F, K, S)
        dwx = bx[..., None, :, None] * self.dz
        miss0 = np.hypot(wx - tx, wy - ty)[..., :, None, None]
        miss1 = np.hypot(wx[..., :, None, None] + dwx - tx, wy[..., :, None, None] + dwy - ty)
        gain = np.where(np.isnan(self.dz), -np.inf, miss0 - miss1)
        best = gain.max(axis=-1)  # (..., F, K)
        labels = best.argmax(axis=-1)
        none = ~np.isfinite(best).any(axis=-1)
        return np.where(none, -1, labels)

    def names(self, labels: np.ndarray) -> list[str | None]:
        return [None if k < 0 else self.options[int(k)].name for k in labels]


def decision_model(faults: tuple[str, ...], fault_means: np.ndarray, options: list[FixOption], scale: Scale,
                   own_low: np.ndarray, own_high: np.ndarray, target: tuple[float, float]) -> DecisionModel:
    """The decision for these reference faults (fault_means: (F, p) in the features' units), with each option's
    sizes taken as model/fix.py sizes_for takes them: SIZE_STEPS of the room between the fault's value and the
    player's own 10th or 90th percentile, capped by the edit's largest size, none below the edit's smallest."""
    feats = scale.features
    col = np.array([feats.index(o.column) for o in options], dtype=int)
    F, K, S = len(faults), len(options), len(SIZE_STEPS)
    dz = np.full((F, K, S), np.nan)
    for f in range(F):
        for k, o in enumerate(options):
            j = col[k]
            now = float(fault_means[f, j])
            room = (own_high[j] - now) if o.sign > 0 else (now - own_low[j])
            room = min(room, o.max_abs)
            if room < o.min_change:
                continue
            dz[f, k] = o.sign * room * np.asarray(SIZE_STEPS) / scale.scale[j]
    return DecisionModel(faults=tuple(faults), options=list(options), z_faults=scale.z(fault_means), col=col,
                         dz=dz, target=target)


# ---- information ------------------------------------------------------------------------------------------------

def entropy_bits(labels: np.ndarray, n_labels: int) -> np.ndarray:
    """Entropy (bits) of the labels along axis -2 (draws), for each entry of the last axis (faults), with the
    Miller-Madow correction for a finite number of draws: plug-in + (labels seen - 1) / (2 N ln 2).
    labels run from -1 to n_labels - 1."""
    counts = np.stack([(labels == k).sum(axis=-2) for k in range(-1, n_labels)], axis=-1).astype(float)
    n = counts.sum(axis=-1, keepdims=True)
    p = counts / n
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(p > 0, p * np.log2(p), 0.0)
    seen = (counts > 0).sum(axis=-1)
    return h.sum(axis=-1) + (seen - 1) / (2.0 * n[..., 0] * LOG2)


Decide = Callable[..., np.ndarray]


@dataclass(frozen=True)
class MC:
    """Monte Carlo sizes: designs (draws of the block's swings) x outer (draws of its balls) x inner (draws of the
    coefficients after the update)."""

    designs: int = 4
    outer: int = 8
    inner: int = 128
    now: int = 4096  # draws for the decision's entropy before the block
    chunk: int = 2_000_000  # most numbers held at once in the inner step


def decision_entropy(posts: list[Posterior], decide: Decide, n_labels: int, rng: np.random.Generator,
                     draws: int = MC.now) -> np.ndarray:
    """The decision's entropy (bits) per label column under the posteriors as they are, from `draws` draws."""
    d = posts[0].m.shape[0]
    now = [p.m + rng.standard_normal((draws, d)) @ _chol(p.cov).T for p in posts]
    return entropy_bits(decide(*now), n_labels)


def decision_information(posts: list[Posterior], designs: np.ndarray, decide: Decide, n_labels: int,
                         rng: np.random.Generator, outer: int, inner: int, now_draws: int = MC.now,
                         chunk: int = MC.chunk, h_now: float | None = None) -> float:
    """Expected information gain in bits; see decision_information_se for the arguments."""
    return decision_information_se(posts, designs, decide, n_labels, rng, outer, inner, now_draws, chunk, h_now)[0]


def decision_information_se(posts: list[Posterior], designs: np.ndarray, decide: Decide, n_labels: int,
                            rng: np.random.Generator, outer: int, inner: int, now_draws: int = MC.now,
                            chunk: int = MC.chunk, h_now: float | None = None) -> tuple[float, float]:
    """Expected information gain (bits) about decide's labels from one block with these design draws, summed over
    the label columns (faults): the entropy now minus the mean entropy after the block's simulated balls. posts
    are independent outcomes sharing the rows (their V is the same). h_now: the entropy now, when the caller has
    it already (it is the same for every candidate block). Returns (gain, standard error of the mean entropy after
    the block over its outer draws; the entropy now, from its own larger sample, is left out of the error)."""
    d = posts[0].m.shape[0]
    if h_now is None:
        h_now = float(decision_entropy(posts, decide, n_labels, rng, max(now_draws, inner)).sum())
    V = posts[0].V
    afters: list[np.ndarray] = []
    for D in designs:
        V_new = updated_V(V, D)
        P_old = np.linalg.inv(V)
        means, roots = [], []
        for p in posts:
            beta = p.m + rng.standard_normal((outer, d)) @ _chol(p.cov).T  # (outer, d)
            y = beta @ D.T + math.sqrt(p.s2) * rng.standard_normal((outer, len(D)))  # the block's balls
            means.append((V_new @ (P_old @ p.m[:, None] + D.T @ y.T)).T)  # (outer, d) posterior means
            roots.append(_chol(p.s2 * V_new))
        step = max(1, chunk // max(1, inner * 200))
        for start in range(0, outer, step):
            stop = min(outer, start + step)
            # fresh inner draws for every outer draw: inner draws shared between outer draws would bias every
            # entropy the same way (the shared sample's own quirks never average out)
            draws = [m[start:stop, None, :] + rng.standard_normal((stop - start, inner, d)) @ L.T
                     for m, L in zip(means, roots)]
            h = entropy_bits(decide(*draws), n_labels).sum(axis=-1)  # (outer chunk,)
            afters.append(h)
    after = np.concatenate(afters)
    se = float(after.std(ddof=1) / math.sqrt(len(after))) if len(after) > 1 else math.nan
    return h_now - float(after.mean()), se


def binary_entropy_bits(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-300, 1.0 - 1e-16)
    q = 1.0 - p
    return -(p * np.log2(p) + np.where(q > 0, q * np.log2(np.maximum(q, 1e-300)), 0.0))


def two_option_gain(m: np.ndarray, S: np.ndarray, c: np.ndarray, D: np.ndarray, s2: float,
                    nodes: int = GH_NODES) -> float:
    """The closed form: information (bits) one block with rows D gives about sign(c . b), b ~ N(m, S), noise s2."""
    m, S, c, D = (np.asarray(x, float) for x in (m, S, c, D))
    s_now = float(c @ S @ c)
    S_new = np.linalg.inv(np.linalg.inv(S) + D.T @ D / s2)
    t2 = float(c @ S_new @ c)
    v = max(s_now - t2, 0.0)
    mu = float(c @ m)
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    u = mu + math.sqrt(v) * x
    after = float((w * binary_entropy_bits(ndtr(u / math.sqrt(t2)))).sum() / math.sqrt(2.0 * math.pi))
    return float(binary_entropy_bits(np.array([ndtr(mu / math.sqrt(s_now))]))[0]) - after


__all__ = [
    "BayesError", "BlockModel", "DecisionModel", "MC", "Posterior", "Scale", "block_model", "block_rows",
    "binary_entropy_bits", "d_optimal_gain", "decision_entropy", "decision_information",
    "decision_information_se", "decision_model", "entropy_bits",
    "execution_ratio", "fit", "intent_vector", "two_option_gain", "updated_V", "warmup_scale",
]
