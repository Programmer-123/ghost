"""Tests a law fixed before the court data exists: wall-height scatter grows with forearm roll rate. Owner: aryan.

The idea. At contact the forearm is rolling at rho radians a second. If the player meets the ball dt too
early or too late, the racket face is off by rho x dt. A share of that reaches the ball's launch angle,
and the launch angle moves the ball up or down the front wall. So a player with a timing jitter of s_t
seconds should scatter more on the swings where the forearm rolls faster:

    H-scatter:   Var(e) = s0^2 + (c rho)^2,     c = share x k_launch x s_t

    e          wall height (wall_y_m) minus the ridge model's prediction from the nine features, the hit's
               own block held out (model.evaluate's split and learner), metres
    rho        |roll_rate_dps| at contact, in radians a second
    s0         the scatter that has nothing to do with the roll rate, metres
    k_launch   metres of wall height per radian of launch angle, from flying the repo's own ball
               (coach.rules_fix.fly_to_front_wall) at the session's median launch
    share      how much of a roll of the forearm reaches the launch angle. ASSUMED: 0.3, varied by half
               either way (coach/rules_fix.py ELEV_MODELS and AIM_K_SPREAD), so s_t is reported as a range
    s_t        the timing jitter, seconds

What is fitted: a and b, both at least 0, in e_i ~ N(0, a + b rho_i^2), by maximum likelihood. Then
c = sqrt(b) and s_t = c / (share x k_launch).

The primary test, fixed in advance: the likelihood ratio for b = 0, with its p value from shuffling rho
among the hits of the same block. The shuffle keeps each block's own scatter and its own roll rates, and
breaks only the hit-by-hit link the law is about. alpha = 0.05.

Beside it, all report only:
  - b's 95% interval (profile likelihood), and a bootstrap that redraws hits within blocks
  - the ceiling: all the scatter seen caps the jitter, whatever the spread of rho
  - the power this very session had to see a 2 ms slip planted in the residuals, which decides between
    "falsified" and "could not tell". Planted that way, the slip never reaches the roll-angle feature, so even a
    FALSIFIED verdict does not falsify a player jitter (B2)
  - a block-level check (blocks' mean rho^2 against their residual variance): weak, and its power is printed
  - the same law with hand speed squared added to the variance: faster swings scatter for other reasons too
  - the law on residuals centred within blocks, and on residuals of a model that is not shown the forearm's
    roll angle. The second matters most: the nine features include that angle, so a watch that reads it at
    the true moment of contact already explains the timing slip, and what is left grows with the watch
    clock's error and not the player's jitter (docs/frontier/MECHANICS.md, limits)
  - the direct check, when a watch window exists for every hit: the sd of (contact minus peak roll rate)

    python -m mechanics.scatter --session NAME [NAME ...] | --synthetic [--null] [--windows PATH] [--json PATH]
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2

from coach.hits import HitTable, finite
from coach.rules_fix import AIM_K_SPREAD, ELEV_MODELS, FixError, fly_to_front_wall
from mechanics import io as mio
from mechanics.errors import MechanicsError, ScatterError
from mechanics.labels import ASSUMED, WIDTH, fit_width, label_for, stamp
from mechanics.localfit import LocalFitError, local_fit
from model.data import Dataset, ModelDataError, dataset
from model.evaluate import held_out_predictions, lobo
from physics.ball import COURT_LENGTH_M

OUTCOME = "wall_y_m"
RHO_COLUMN = "roll_rate_dps"
ROLL_COLUMN = "forearm_roll_deg"
SPEED_COLUMN = "hand_speed_mps"
ALPHA = 0.05
JITTER_TEST_S = 0.002  # the jitter the falsification rule asks about
POWER_BAR = 0.80  # "would have been seen": the session's power for that jitter must reach this
CHI2_95 = float(chi2.ppf(0.95, 1))
U_GRID = np.linspace(0.0, 0.99, 34)  # share of the variance the roll term carries at the mean rho^2
SHARE_MID = abs(ELEV_MODELS[ROLL_COLUMN][0])  # the repo's ASSUMED degrees of launch per degree of forearm roll
SHARES = (SHARE_MID * (1 - AIM_K_SPREAD), SHARE_MID, SHARE_MID * (1 + AIM_K_SPREAD))
SHARE_BASIS = (f"coach/rules_fix.py: {SHARE_MID:g} degrees of launch per degree of forearm roll (ELEV_MODELS), "
               f"varied by {100 * AIM_K_SPREAD:.0f}% either way (AIM_K_SPREAD)")
PEAK_WINDOW_S = (-0.150, 0.100)  # where the roll rate's peak is looked for: measure/watch.py's own span
MIN_HITS = 30
MIN_BLOCK_HITS = 5


@dataclass(frozen=True)
class ScatterSettings:
    """Every choice of the scatter analysis. All of them are fixed here, before the court data exists."""

    alpha: float = ALPHA
    perms: int = 999  # shuffles of rho within blocks for the primary test
    boot: int = 400  # bootstrap redraws of hits within blocks
    jitter_s: float = JITTER_TEST_S
    power_bar: float = POWER_BAR
    power_runs: int = 300  # simulated sessions for each power figure
    power_perms: int = 199  # shuffles inside each simulated session
    speed_perms: int = 499  # shuffles for the hand-speed sensitivity
    seed: int = 20261205


DEFAULT = ScatterSettings()


# ---- units ------------------------------------------------------------------------------------------------------

def dps_to_rad_s(dps: Any) -> np.ndarray:
    """|roll rate| in radians a second from degrees a second."""
    return np.abs(np.asarray(dps, dtype=float)) * math.pi / 180.0


def jitter_to_c(s_t_s: float, share: float, k_launch: float) -> float:
    """c in metres per (radian a second) for a timing jitter of s_t seconds: share x k_launch x s_t."""
    return float(share) * float(k_launch) * float(s_t_s)


def c_to_jitter(c: float, share: float, k_launch: float) -> float:
    """The timing jitter in seconds that a fitted c stands for, at one share."""
    return float(c) / (float(share) * float(k_launch))


def roll_scatter_m(c: float, rho_rad_s: float) -> float:
    """The sd of wall height, metres, that the roll term alone gives at one roll rate: c x rho."""
    return float(c) * float(rho_rad_s)


# ---- the variance law --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class LawFit:
    """Maximum-likelihood fit of e_i ~ N(0, a + b rho_i^2) with a, b >= 0."""

    n: int
    a: float  # m^2
    b: float  # m^2 s^2 / rad^2
    u: float  # the share of the variance the roll term carries at the mean rho^2
    lr: float  # 2 x (log-likelihood - log-likelihood with b = 0)
    mean_rho2: float

    @property
    def c(self) -> float:
        return math.sqrt(self.b)

    @property
    def s0(self) -> float:
        return math.sqrt(self.a)


def profile_loglik(e2: np.ndarray, x_rel: np.ndarray, u: np.ndarray = U_GRID) -> np.ndarray:
    """The log-likelihood of e_i ~ N(0, s2 ((1 - u) + u x_i)) with s2 at its best value, for each u (constants
    dropped). e2: (..., n) squared residuals. x_rel: (n,) rho^2 over its mean. Returns (..., len(u))."""
    g = (1.0 - u)[None, :] + x_rel[:, None] * u[None, :]  # (n, G)
    n = x_rel.shape[0]
    s2 = (e2 @ (1.0 / g)) / n
    return -0.5 * n * np.log(s2) - 0.5 * np.log(g).sum(axis=0)


def grid_lr(e2: np.ndarray, x_rel: np.ndarray) -> np.ndarray:
    """The likelihood-ratio statistic for b = 0 with the best u taken on U_GRID. The observed data and every
    shuffle use this same statistic, so the test is fair whatever the grid."""
    lp = profile_loglik(e2, x_rel)
    return 2.0 * (lp.max(axis=-1) - lp[..., 0])


def _check(e: np.ndarray, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e, rho = np.asarray(e, dtype=float), np.asarray(rho, dtype=float)
    if e.ndim != 1 or e.shape != rho.shape:
        raise ScatterError("the residuals and the roll rates must be two lists of the same length, one per hit")
    if not (np.isfinite(e).all() and np.isfinite(rho).all()):
        raise ScatterError("a residual or a roll rate is not a finite number: drop that hit first")
    if len(e) < 3 or not np.any(e != 0) or not np.any(rho > 0):
        raise ScatterError("the law needs at least 3 hits with some scatter and some roll rate")
    return e, np.abs(rho)


def fit_law(e: np.ndarray, rho: np.ndarray) -> LawFit:
    """Fit a and b (both >= 0) in e_i ~ N(0, a + b rho_i^2) by maximum likelihood. rho in rad/s, e in metres."""
    e, rho = _check(e, rho)
    e2, x = e * e, rho * rho
    m = float(x.mean())
    x_rel = x / m
    lp = profile_loglik(e2, x_rel)
    k = int(np.argmax(lp))
    lo = float(U_GRID[max(k - 1, 0)])
    hi = float(U_GRID[k + 1]) if k + 1 < len(U_GRID) else 1.0 - 1e-9

    def neg(u: float) -> float:
        return -float(profile_loglik(e2, x_rel, np.array([u]))[0])

    best = minimize_scalar(neg, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
    u, top = float(best.x), -float(best.fun)
    if lp[k] > top:
        u, top = float(U_GRID[k]), float(lp[k])
    if lp[0] >= top - 1e-12:
        u, top = 0.0, float(lp[0])
    s2 = float(np.mean(e2 / ((1.0 - u) + u * x_rel)))
    return LawFit(n=len(e), a=s2 * (1.0 - u), b=s2 * u / m, u=u, lr=max(0.0, 2.0 * (top - float(lp[0]))), mean_rho2=m)


def _loglik(a: float, b: float, e2: np.ndarray, x: np.ndarray) -> float:
    v = a + b * x
    return -0.5 * float(np.sum(np.log(v) + e2 / v))


def _best_over_a(b: float, e2: np.ndarray, x: np.ndarray) -> float:
    """The log-likelihood at this b with a at its best value (a >= 0)."""
    var = float(e2.mean())
    res = minimize_scalar(lambda t: -_loglik(math.exp(t), b, e2, x),
                          bounds=(math.log(var * 1e-10), math.log(var * 10.0)),
                          method="bounded", options={"xatol": 1e-10})
    return -float(res.fun)


def b_interval(e: np.ndarray, rho: np.ndarray, fit: LawFit | None = None, cut: float = CHI2_95) -> tuple[float, float]:
    """b's 95% interval by profile likelihood: every b whose best log-likelihood is within cut / 2 of the top.
    The low end is 0 when b = 0 is that close."""
    e, rho = _check(e, rho)
    e2, x = e * e, rho * rho
    fit = fit_law(e, rho) if fit is None else fit
    top = max(_loglik(max(fit.a, 1e-300), fit.b, e2, x), _best_over_a(fit.b, e2, x) if fit.b > 0 else -math.inf)
    at_zero = _loglik(float(e2.mean()), 0.0, e2, x)
    top = max(top, at_zero)

    def over(b: float) -> float:
        return 2.0 * (top - (_best_over_a(b, e2, x) if b > 0 else at_zero)) - cut

    low = 0.0 if over(0.0) <= 0 or fit.b <= 0 else float(brentq(over, 0.0, fit.b, xtol=fit.b * 1e-9))
    high = max(fit.b, 0.01 * float(e2.mean()) / float(x.mean()))
    for _ in range(60):
        if over(high) > 0:
            break
        high *= 2.0
    high = float(brentq(over, fit.b, high, xtol=high * 1e-9)) if over(high) > 0 else math.inf
    return low, high


# ---- shuffling within blocks -----------------------------------------------------------------------------------------

def block_codes(blocks: Any) -> np.ndarray:
    """Whole numbers 0, 1, 2, ... for the blocks, in the order they first appear."""
    names = [str(b) for b in np.asarray(blocks).tolist()]
    first = {name: i for i, name in enumerate(dict.fromkeys(names))}
    return np.array([first[name] for name in names], dtype=int)


def within_block_orders(codes: np.ndarray, perms: int, rng: np.random.Generator) -> np.ndarray:
    """(perms, n): for every hit, the hit whose place it takes, drawn so that hits only swap inside a block."""
    n = len(codes)
    shuffled = np.argsort(rng.random((perms, n)) + codes[None, :], axis=1)  # block by block, random inside
    home = np.argsort(codes, kind="stable")  # block by block, in the hits' own order
    orders = np.empty((perms, n), dtype=int)
    orders[:, home] = shuffled
    return orders


def permutation_p(e2: np.ndarray, x_rel: np.ndarray, codes: np.ndarray, perms: int,
                  rng: np.random.Generator) -> tuple[float, float]:
    """(p, observed statistic) of the primary test: the share of within-block shuffles whose likelihood ratio
    is at least the observed one, counting the observed order as one of them."""
    seen = float(grid_lr(e2, x_rel))
    shuffled = grid_lr(e2[within_block_orders(codes, perms, rng)], x_rel)
    return float((1 + np.sum(shuffled >= seen - 1e-12)) / (perms + 1)), seen


def primary_test(e: np.ndarray, rho: np.ndarray, blocks: Any, perms: int = DEFAULT.perms,
                 seed: int = DEFAULT.seed) -> dict[str, Any]:
    """The pre-registered test: likelihood ratio for b = 0, p from shuffling rho within blocks."""
    e, rho = _check(e, rho)
    x = rho * rho
    p, seen = permutation_p(e * e, x / x.mean(), block_codes(blocks), perms, np.random.default_rng(seed))
    return {"statistic": "likelihood ratio for b = 0 (best u on a fixed grid)", "lr": seen, "p": p,
            "shuffles": perms, "shuffled": "rho, among the hits of the same block", "seed": seed}


def bootstrap_c(e: np.ndarray, rho: np.ndarray, codes: np.ndarray, draws: int, rng: np.random.Generator) -> np.ndarray:
    """(draws,) c refitted on hits redrawn with replacement inside each block (each hit keeps its own rho)."""
    n = len(e)
    order = np.argsort(codes, kind="stable")
    sizes = np.bincount(codes)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    pick = np.empty((draws, n), dtype=int)
    for start, size in zip(starts, sizes):
        pick[:, start:start + size] = order[start + rng.integers(0, size, (draws, size))]
    e2, x = (e * e)[pick], (rho * rho)[pick]  # (draws, n)
    m = x.mean(axis=1, keepdims=True)
    g = (1.0 - U_GRID)[None, None, :] + (x / m)[:, :, None] * U_GRID[None, None, :]  # (draws, n, G)
    s2 = (e2[:, :, None] / g).mean(axis=1)
    lp = -0.5 * n * np.log(s2) - 0.5 * np.log(g).sum(axis=1)
    k = np.argmax(lp, axis=1)
    rows = np.arange(draws)
    return np.sqrt(s2[rows, k] * U_GRID[k] / m[:, 0])


# ---- the session's own power, and the block-level check --------------------------------------------------------------

def block_means(e: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """(n,) each hit's block mean of e."""
    return (np.bincount(codes, weights=e) / np.bincount(codes))[codes]


def simulated_sessions(e: np.ndarray, rho: np.ndarray, codes: np.ndarray, b: float, runs: int,
                       rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    """(runs, n) made-up residuals for this session's own hits, blocks and roll rates under a law with this b:
    each block keeps its mean, and the scatter around it is normal with variance a' + b rho^2, where a' is what
    is left of the within-block scatter seen once b's part is taken out. The flag says b's part alone is more
    than all the scatter seen (a' is then set to 1% of it)."""
    means = block_means(e, codes)
    within = float(np.mean((e - means) ** 2))
    x = rho * rho
    left = within - b * float(x.mean())
    over = left <= 0.01 * within
    a = max(left, 0.01 * within)
    return means[None, :] + np.sqrt(a + b * x)[None, :] * rng.normal(size=(runs, len(e))), bool(over)


def session_power(e: np.ndarray, rho: np.ndarray, codes: np.ndarray, b: float, settings: ScatterSettings,
                  rng: np.random.Generator) -> dict[str, Any]:
    """How often the primary test would reject at alpha, on made-up sessions built from this one with a law of
    this b planted (simulated_sessions)."""
    sims, over = simulated_sessions(e, rho, codes, b, settings.power_runs, rng)
    x = rho * rho
    x_rel = x / x.mean()
    ps = np.array([permutation_p(row * row, x_rel, codes, settings.power_perms, rng)[0] for row in sims])
    return {"power": float(np.mean(ps < settings.alpha)), "runs": settings.power_runs,
            "more_than_all_the_scatter_seen": over}


def _ranks(v: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(v, axis=-1), axis=-1).astype(float)


def _rank_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ra, rb = _ranks(a), _ranks(b)
    ra, rb = ra - ra.mean(axis=-1, keepdims=True), rb - rb.mean(axis=-1, keepdims=True)
    return (ra * rb).sum(axis=-1) / np.sqrt((ra * ra).sum(axis=-1) * (rb * rb).sum(axis=-1))


def block_level(e: np.ndarray, rho: np.ndarray, codes: np.ndarray, rng: np.random.Generator,
                draws: int = 20000) -> dict[str, Any]:
    """The secondary check: across blocks, does the residual variance rise with the mean rho^2? Rank
    correlation, one-sided, p from shuffling the blocks. With about ten blocks it can see only a large effect."""
    counts = np.bincount(codes)
    keep = np.flatnonzero(counts >= MIN_BLOCK_HITS)
    if len(keep) < 4:
        return {"available": False, "why": f"needs at least 4 blocks of {MIN_BLOCK_HITS} hits, there are {len(keep)}"}
    x = np.array([np.mean(rho[codes == b] ** 2) for b in keep])
    v = np.array([np.var(e[codes == b], ddof=1) for b in keep])
    seen = float(_rank_corr(x, v))
    null = _rank_corr(np.broadcast_to(x, (draws, len(x))), rng.permuted(np.broadcast_to(v, (draws, len(v))), axis=1))
    return {"available": True, "blocks": int(len(keep)), "rank_correlation": seen,
            "p_one_sided": float((1 + np.sum(null >= seen - 1e-12)) / (draws + 1)),
            "mean_rho2_spread_across_blocks": float(np.std(x) / np.mean(x)),
            "note": "weak by design: the roll rate barely differs from block to block, and there are few blocks"}


def block_level_power(e: np.ndarray, rho: np.ndarray, codes: np.ndarray, b: float, settings: ScatterSettings,
                      rng: np.random.Generator) -> float | None:
    """The block-level check's own power for a law with this b, on the same kind of made-up sessions."""
    counts = np.bincount(codes)
    keep = np.flatnonzero(counts >= MIN_BLOCK_HITS)
    if len(keep) < 4:
        return None
    sims, _ = simulated_sessions(e, rho, codes, b, settings.power_runs, rng)
    x = np.array([np.mean(rho[codes == k] ** 2) for k in keep])
    v = np.stack([np.var(sims[:, codes == k], axis=1, ddof=1) for k in keep], axis=1)  # (runs, blocks)
    seen = _rank_corr(np.broadcast_to(x, v.shape), v)
    null = np.sort(_rank_corr(np.broadcast_to(x, (20000, len(x))),
                              rng.permuted(np.broadcast_to(np.arange(len(x), dtype=float), (20000, len(x))), axis=1)))
    p = 1.0 - np.searchsorted(null, seen - 1e-12, side="left") / len(null)
    return float(np.mean(p < settings.alpha))


# ---- sensitivity: hand speed in the variance ------------------------------------------------------------------------

def _triangle(step: float = 0.05) -> np.ndarray:
    """(G, 2) pairs (u, w) with u, w >= 0 and u + w <= 0.95."""
    values = np.arange(0.0, 0.95 + 1e-9, step)
    return np.array([(u, w) for u in values for w in values if u + w <= 0.95 + 1e-9])


def _profile2(e2: np.ndarray, x_rel: np.ndarray, v_rel: np.ndarray, uw: np.ndarray) -> np.ndarray:
    """Profile log-likelihood of Var = s2 ((1 - u - w) + u x + w v) for each (u, w). x_rel may be (..., n)."""
    g = (1.0 - uw[:, 0] - uw[:, 1]) + x_rel[..., None] * uw[:, 0] + v_rel[:, None] * uw[:, 1]  # (..., n, G)
    n = e2.shape[-1]
    s2 = (e2[:, None] / g).mean(axis=-2)
    return -0.5 * n * np.log(s2) - 0.5 * np.log(g).sum(axis=-2)


def speed_sensitivity(e: np.ndarray, rho: np.ndarray, speed: np.ndarray, codes: np.ndarray, perms: int,
                      rng: np.random.Generator) -> dict[str, Any]:
    """The law with hand speed squared added: Var(e) = a + b rho^2 + d v^2. Is b still there?

    The likelihood ratio is for b = 0 with d free. Its p comes from shuffling rho among hits of the same block
    AND the same third of that block's hand speeds, so a link between roll rate and hand speed is kept."""
    e, rho = _check(e, rho)
    speed = np.asarray(speed, dtype=float)
    e2, x, v = e * e, rho * rho, speed * speed
    x_rel, v_rel = x / x.mean(), v / v.mean()
    grid = _triangle()
    no_roll = grid[:, 0] == 0

    def stat(xr: np.ndarray) -> np.ndarray:
        lp = _profile2(e2, xr, v_rel, grid)
        return 2.0 * (lp.max(axis=-1) - lp[..., no_roll].max(axis=-1))

    def neg(p: np.ndarray) -> float:
        u, w = float(np.clip(p[0], 0.0, 0.999)), float(np.clip(p[1], 0.0, 0.999))
        if u + w > 0.999:
            return 1e30
        return -float(_profile2(e2, x_rel, v_rel, np.array([[u, w]]))[0])

    lp = _profile2(e2, x_rel, v_rel, grid)
    best = minimize(neg, grid[int(np.argmax(lp))], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
    u, w = (float(np.clip(z, 0.0, 0.999)) for z in best.x)
    if -best.fun < lp.max():
        u, w = (float(z) for z in grid[int(np.argmax(lp))])
    s2 = float(np.mean(e2 / ((1.0 - u - w) + u * x_rel + w * v_rel)))
    strata = codes.copy() * 3
    for b in np.unique(codes):  # thirds of each block's own hand speeds
        idx = np.flatnonzero(codes == b)
        third = np.minimum((3 * np.argsort(np.argsort(speed[idx]))) // max(len(idx), 1), 2)
        strata[idx] += third
    seen = float(stat(x_rel))
    orders = within_block_orders(block_codes(strata), perms, rng)
    shuffled = np.concatenate([stat(x_rel[chunk]) for chunk in np.array_split(orders, max(perms // 50, 1))])
    return {"a_m2": s2 * (1.0 - u - w), "b": s2 * u / float(x.mean()), "c": math.sqrt(s2 * u / float(x.mean())),
            "d_m2_per_m2s2": s2 * w / float(v.mean()), "lr_for_b": seen,
            "p": float((1 + np.sum(shuffled >= seen - 1e-12)) / (perms + 1)), "shuffles": perms,
            "shuffled": "rho, among hits of the same block and the same third of its hand speeds",
            "rho_speed_correlation": float(np.corrcoef(rho, speed)[0, 1])}


# ---- from hit tables to residuals ------------------------------------------------------------------------------------

def out_of_fold_residuals(ds: Dataset) -> np.ndarray:
    """(n,) wall height minus the ridge's prediction for each hit, the model fitted WITHOUT that hit's block
    (model.evaluate.lobo and held_out_predictions: the repo's own split and learner). Never in-sample."""
    one = replace(ds, outcomes=(OUTCOME,), Y=ds.y(OUTCOME)[:, None]) if ds.outcomes != (OUTCOME,) else ds
    try:
        split = lobo(one)
    except ModelDataError as exc:
        raise ScatterError(f"blocks can't be held out: {exc}") from exc
    pred = held_out_predictions(one, split, models=("ridge",))["ridge"]["mean"][:, 0]
    if not np.isfinite(pred).all():
        raise ScatterError(f"{int((~np.isfinite(pred)).sum())} hits got no held-out prediction "
                           f"({'; '.join(split.skipped) or 'a block could not be held out'}): the law needs every "
                           "hit predicted from the other blocks")
    return one.Y[:, 0] - pred


def wall_height_per_launch_rad(table: HitTable, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Metres of wall height per radian of launch angle at these hits' median launch: the repo's ball flown
    half a degree higher and half a degree lower from the usual contact point."""
    def median(column: str, low: float = -math.inf, high: float = math.inf) -> float | None:
        values = [v for v in (finite(r.get(column)) for r in rows) if v is not None and low <= v <= high]
        return float(np.median(values)) if values else None

    p0 = np.asarray(table.geometry.contact, dtype=float).copy()
    height, back = median("contact_height_m", 0.1, 2.5), median("contact_z_m", 0.5, COURT_LENGTH_M)
    if height is not None:
        p0[1] = height
    if back is not None:
        p0[2] = back
    speed, elev, az = median("speed_launch_mps"), median("launch_elev_deg"), median("launch_dir_deg")
    if speed is None or elev is None:
        raise ScatterError(f"session {table.session} has no launch speed or no launch angle on its hits, so the "
                           "flight from launch angle to wall height can't be worked out")
    az = 0.0 if az is None else az
    half = 0.5
    try:
        up = fly_to_front_wall(p0, speed, elev + half, az)[1]
        down = fly_to_front_wall(p0, speed, elev - half, az)[1]
    except FixError as exc:
        raise ScatterError(f"the median launch of {table.session} never reaches the front wall: {exc}") from exc
    return {"k_launch_m_per_rad": float((up - down) / (2.0 * math.radians(half))), "hits": len(rows),
            "median_launch": {"speed_mps": speed, "elev_deg": elev, "dir_deg": az},
            "contact_point_m": [float(v) for v in p0]}


@dataclass(frozen=True)
class ScatterData:
    """What the law is fitted on: one entry per usable hit."""

    ds: Dataset
    e: np.ndarray  # out-of-fold residuals of wall height, metres
    rho: np.ndarray  # |roll rate| at contact, rad/s
    speed: np.ndarray  # hand speed at contact, m/s
    codes: np.ndarray  # block numbers
    k_launch: float  # metres of wall height per radian of launch angle
    k_by_session: dict[str, dict[str, Any]]
    mock: bool


def scatter_data(tables: HitTable | list[HitTable]) -> ScatterData:
    """The model's clean drives from these hit tables, with their out-of-fold residuals of wall height."""
    tables = [tables] if isinstance(tables, HitTable) else list(tables)
    try:
        ds = dataset(tables)
    except ModelDataError as exc:
        raise ScatterError(f"no usable hits: {exc}") from exc
    if ds.n < MIN_HITS:
        raise ScatterError(f"only {ds.n} usable hits; the law needs at least {MIN_HITS} clean drives with the watch on")
    rho = dps_to_rad_s([r[RHO_COLUMN] for r in ds.rows])
    if not np.any(rho > 0):
        raise ScatterError("every roll rate is zero: the watch numbers are missing from these hits")
    by_session = {t.session: wall_height_per_launch_rad(t, [r for r in ds.rows if str(r.get("session")) == t.session]
                                                        or ds.rows) for t in tables}
    weights = np.array([v["hits"] for v in by_session.values()], dtype=float)
    k = float(np.average([v["k_launch_m_per_rad"] for v in by_session.values()], weights=weights))
    return ScatterData(ds=ds, e=out_of_fold_residuals(ds), rho=rho,
                       speed=np.array([float(r[SPEED_COLUMN]) for r in ds.rows]), codes=block_codes(ds.groups),
                       k_launch=k, k_by_session=by_session, mock=any(t.mock for t in tables))


# ---- the direct check ------------------------------------------------------------------------------------------------

def peak_roll_time(t_s: np.ndarray, roll_rate_dps: np.ndarray, window_s: float = 0.030) -> float | None:
    """When |roll rate| peaks, in seconds from contact, on a watch series around one hit. The series is smoothed
    by the chain's local fit and the peak is refined by a parabola. None when the peak sits on the span's edge."""
    t, y = np.asarray(t_s, dtype=float), np.asarray(roll_rate_dps, dtype=float)
    lo, hi = max(float(t[0]), PEAK_WINDOW_S[0]), min(float(t[-1]), PEAK_WINDOW_S[1])
    at = np.arange(lo, hi + 1e-12, 0.001)
    if len(at) < 5:
        return None
    try:
        curve = np.abs(local_fit(t, at, window_s).value(y))
    except LocalFitError:
        return None
    k = int(np.argmax(curve))
    if k == 0 or k == len(at) - 1:
        return None
    y0, y1, y2 = curve[k - 1], curve[k], curve[k + 1]
    den = y0 - 2.0 * y1 + y2
    return float(at[k] + (0.5 * (y0 - y2) / den if den < 0 else 0.0) * 0.001)


def direct_check(windows: list[dict[str, Any]]) -> dict[str, Any]:
    """The sd of (contact time minus the time of peak roll rate) over the hits, in seconds.

    windows: one per hit, {"block", "t_s" (seconds from contact), "roll_rate_dps"}. Each block's own mean is
    taken out first (a cue can move the timing of a whole block). The result holds the player's jitter, the
    watch clock's error against the sound, and the error of finding a peak on 100 samples a second, so it is
    an UPPER bound on the jitter."""
    lead, blocks, lost = [], [], 0
    for w in windows:
        when = peak_roll_time(w["t_s"], w["roll_rate_dps"])
        if when is None:
            lost += 1
            continue
        lead.append(-when)  # contact minus peak: + = the peak came before contact
        blocks.append(str(w.get("block")))
    if len(lead) < 10:
        return {"available": False, "why": f"only {len(lead)} of {len(windows)} watch windows hold a roll-rate peak"}
    lead_s, codes = np.array(lead), block_codes(blocks)
    centred = lead_s - block_means(lead_s, codes)
    dof = max(len(lead_s) - len(np.unique(codes)), 1)
    robust = 1.4826 * float(np.median(np.abs(centred - np.median(centred))))
    return {"available": True, "hits": int(len(lead_s)), "no_peak_found": int(lost),
            "mean_lead_ms": 1000 * float(lead_s.mean()), "sd_ms": 1000 * math.sqrt(float(np.sum(centred ** 2)) / dof),
            "robust_sd_ms": 1000 * robust,
            "reading": "an upper bound on the timing jitter: it also holds the watch clock's error and the error "
                       "of finding a peak on 100 samples a second"}


# ---- the report ------------------------------------------------------------------------------------------------------

def verdict(p: float, b_low: float, power_mid: float, settings: ScatterSettings = DEFAULT) -> tuple[str, str]:
    """(code, words) of the court test: SUPPORTED, FALSIFIED or NOT DECIDED. The words never claim the test sees
    the player's timing jitter: with the roll angle among the nine features it mainly sees the watch clock (B2)."""
    powered = power_mid >= settings.power_bar
    if p < settings.alpha:
        code, words = "SUPPORTED", (f"the scatter left after the nine features grows with the roll rate (p = "
                                    f"{p:.3f} < {settings.alpha}). This rho-scaled scatter includes the watch "
                                    "clock's per-hit error times the roll rate (B2), so it is not the player's timing "
                                    "jitter; the row for the model not shown the roll angle is the read of the player")
    elif b_low == 0.0 and powered:
        code, words = "FALSIFIED", (f"no rho-scaled scatter is left after the nine features (p = {p:.3f}, b's "
                                    "interval includes 0) while this session's simulated power for a "
                                    f"{1000 * settings.jitter_s:g} ms slip was "
                                    f"{100 * power_mid:.0f}%. This does not falsify a player jitter: "
                                    "the simulated power plants the slip where the nine features cannot absorb it, "
                                    "and a slip the watch's roll angle sees is absorbed by them (B2)")
    elif powered:
        code, words = "NOT DECIDED", (f"the test and the interval disagree: p = {p:.3f} finds no growth with "
                                      "the roll rate, but b's 95% interval excludes 0, with simulated power "
                                      f"{100 * power_mid:.0f}% (the bar is "
                                      f"{100 * settings.power_bar:.0f}%): no verdict")
    else:
        code, words = "NOT DECIDED", (f"no growth with the roll rate was seen (p = {p:.3f}), but this session's "
                                      f"simulated power for a {1000 * settings.jitter_s:g} ms slip is only "
                                      f"{100 * power_mid:.0f}% (the bar is "
                                      f"{100 * settings.power_bar:.0f}%): it could not tell either way")
    return code, words


def _law_block(e: np.ndarray, rho: np.ndarray, codes: np.ndarray, k_launch: float, settings: ScatterSettings,
               rng: np.random.Generator) -> dict[str, Any]:
    """One fit with its test and its jitter at the middle share (used for the sensitivities)."""
    fit = fit_law(e, rho)
    x = rho * rho
    p, seen = permutation_p(e * e, x / x.mean(), codes, settings.perms, rng)
    return {"s0_m": fit.s0, "c_m_s_per_rad": fit.c, "share_of_variance_at_mean_rho": fit.u, "lr": seen, "p": p,
            "jitter_ms_at_mid_share": 1000 * c_to_jitter(fit.c, SHARES[1], k_launch)}


def scatter_report(tables: HitTable | list[HitTable], settings: ScatterSettings = DEFAULT,
                   windows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The whole scatter-law report for these hit tables: MOCK for a made-up table, PREDICTED for court data."""
    data = scatter_data(tables)
    e, rho, codes, k = data.e, data.rho, data.codes, data.k_launch
    rng = np.random.default_rng(settings.seed)
    fit = fit_law(e, rho)
    test = primary_test(e, rho, codes, settings.perms, settings.seed)
    b_low, b_high = b_interval(e, rho, fit)
    boot = bootstrap_c(e, rho, codes, settings.boot, rng)
    low_share, mid_share, high_share = SHARES
    mean_rho = float(rho.mean())
    within = np.sqrt(np.mean((rho - block_means(rho, codes)) ** 2)) / mean_rho
    total_sd = math.sqrt(float(np.mean(e * e)))
    ceiling_c = total_sd / math.sqrt(fit.mean_rho2)
    ceiling_c_95 = ceiling_c * math.sqrt(len(e) / float(chi2.ppf(0.05, len(e))))
    power = {name: session_power(e, rho, codes, jitter_to_c(settings.jitter_s, share, k) ** 2, settings, rng)
             for name, share in (("low_share", low_share), ("mid_share", mid_share), ("high_share", high_share))}
    b_mid = jitter_to_c(settings.jitter_s, mid_share, k) ** 2
    reject = test["p"] < settings.alpha
    code, words = verdict(test["p"], b_low, power["mid_share"]["power"], settings)
    blind = None
    if ROLL_COLUMN in data.ds.features and len(data.ds.features) > 1:
        blind_e = out_of_fold_residuals(data.ds.with_features(tuple(f for f in data.ds.features if f != ROLL_COLUMN)))
        blind = _law_block(blind_e - block_means(blind_e, codes), rho, codes, k, settings, rng)
    label = label_for(data.mock)
    report: dict[str, Any] = {
        "what": "the scatter law: does wall-height scatter grow with the forearm's roll rate at contact?",
        "hypothesis": "Var(e) = s0^2 + (c rho)^2 with c = share x k_launch x s_t",
        "sessions": list(data.ds.sessions),
        "data": {"hits_used": int(data.ds.n), "blocks": int(len(np.unique(codes))),
                 "hits_per_block": {str(g): int(n) for g, n in data.ds.counts.get("blocks", {}).items()},
                 "dropped": data.ds.counts.get("dropped", {}), "residual_sd_m": total_sd,
                 "residuals": "out of fold: ridge on the nine features, the hit's own block held out"},
        "roll_rate": {"mean_rad_s": mean_rho, "mean_dps": math.degrees(mean_rho),
                      "spread_within_blocks": float(within), "spread_overall": float(np.std(rho) / mean_rho)},
        "units": {"k_launch_m_per_rad": k, "by_session": data.k_by_session,
                  "share": {"label": ASSUMED, "low": low_share, "mid": mid_share, "high": high_share,
                            "basis": SHARE_BASIS}},
        "fit": {"a_m2": fit.a, "s0_m": fit.s0, "b_m2_s2_per_rad2": fit.b, "c_m_s_per_rad": fit.c,
                "share_of_variance_at_mean_rho": fit.u, "lr_exact": fit.lr,
                "b_interval95": [b_low, b_high if math.isfinite(b_high) else None],
                "c_interval95": [math.sqrt(b_low), math.sqrt(b_high) if math.isfinite(b_high) else None],
                "c_bootstrap95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "bootstrap": f"{settings.boot} redraws of hits within blocks"},
        "primary_test": {**test, "alpha": settings.alpha, "reject": bool(reject)},
        "timing_jitter_ms": {
            "at_mid_share": 1000 * c_to_jitter(fit.c, mid_share, k),
            "range_over_share": [1000 * c_to_jitter(fit.c, high_share, k), 1000 * c_to_jitter(fit.c, low_share, k)],
            "interval95_at_mid_share": [1000 * c_to_jitter(math.sqrt(b_low), mid_share, k),
                                        1000 * c_to_jitter(math.sqrt(b_high), mid_share, k)
                                        if math.isfinite(b_high) else None],
            "assumed": f"share {low_share:g} to {high_share:g} ({ASSUMED})",
            "reading": "the rho-scaled scatter left after the nine features, written as a jitter. It includes the "
                       "watch clock's per-hit error (B2), so it is not the player's timing jitter"},
        "ceiling": {
            "what": "the jitter that would by itself give ALL the scatter seen: the true jitter is below it",
            "jitter_ms_at_mid_share": 1000 * c_to_jitter(ceiling_c, mid_share, k),
            "range_over_share": [1000 * c_to_jitter(ceiling_c, high_share, k),
                                 1000 * c_to_jitter(ceiling_c, low_share, k)],
            "upper95_ms_at_mid_share": 1000 * c_to_jitter(ceiling_c_95, mid_share, k),
            "scatter_a_2ms_jitter_gives_m": roll_scatter_m(math.sqrt(b_mid), mean_rho)},
        "power": {"for_jitter_ms": 1000 * settings.jitter_s, "bar": settings.power_bar, **power,
                  "method": "made-up sessions on this session's own hits, blocks and roll rates, with the law planted "
                            f"({settings.power_runs} sessions, {settings.power_perms} shuffles each)"},
        "verdict": {"code": code, "words": words},
        "secondary_block_level": {**block_level(e, rho, codes, rng),
                                  "power_for_test_jitter_at_mid_share": block_level_power(e, rho, codes, b_mid,
                                                                                          settings, rng)},
        "sensitivity": {
            "hand_speed_in_the_variance": speed_sensitivity(e, rho, data.speed, codes, settings.speed_perms, rng),
            "residuals_centred_within_blocks": _law_block(e - block_means(e, codes), rho, codes, k, settings, rng),
            "model_not_shown_the_roll_angle": blind,
        },
        "direct_check": direct_check(windows) if windows else {
            "available": False, "why": "no watch windows were given (--windows): the sd of contact minus peak roll "
                                       "rate needs the watch's samples around every hit"},
        "settings": {k_: getattr(settings, k_) for k_ in settings.__dataclass_fields__},
        "notes": [
            "Report only: nothing here feeds the coach, the trials or the model.",
            "The nine features include the forearm's roll angle at contact. A watch that reads it at the true "
            "moment already explains a timing slip, so c from the nine-feature residuals also grows with the "
            "watch clock's error. The row 'model not shown the roll angle' is the cleaner estimate of the jitter.",
            f"The share is {ASSUMED}: s_t scales as 1 / share.",
        ],
    }
    direct = report["direct_check"]
    if direct.get("available"):
        implied = report["timing_jitter_ms"]["range_over_share"]
        direct["compared_with_the_law"] = {
            "implied_s_t_ms": report["timing_jitter_ms"]["at_mid_share"], "implied_range_ms": implied,
            "law_within_the_bound": bool(implied[0] <= direct["sd_ms"]),
            "reading": "the direct sd is an upper bound on the jitter plus the watch clock's error, so the "
                       "rho-scaled scatter as a jitter should not exceed it"}
    if power["mid_share"]["power"] < settings.power_bar:
        report["notes"].append("The power to see a 2 ms jitter is under the bar. A roll-rate block in a January "
                               "session (the forearm rolled slower and faster on purpose) would raise it: see "
                               "validate B3. Saturday's plan does not change.")
    return stamp(report, label)


def format_report(r: dict[str, Any], width: int = WIDTH) -> str:
    """The report as plain text, no line longer than `width`."""
    label, fit, test = r["label"], r["fit"], r["primary_test"]
    jit, ceil, power = r["timing_jitter_ms"], r["ceiling"], r["power"]
    share = r["units"]["share"]

    def rng_(pair: list[float | None], fmt: str = "{:.2f}") -> str:
        return " to ".join("no upper end" if v is None else fmt.format(v) for v in pair)

    lines = [
        f"SCATTER LAW  [{label}]  report only  sessions: {', '.join(r['sessions'])}",
        f"H-scatter: {r['hypothesis']}",
        f"{r['data']['hits_used']} clean drives in {r['data']['blocks']} blocks; out-of-fold residual sd "
        f"{r['data']['residual_sd_m']:.4f} m  [{label}]",
        f"roll rate at contact: mean {r['roll_rate']['mean_dps']:.0f} deg/s "
        f"({r['roll_rate']['mean_rad_s']:.2f} rad/s), "
        f"spread within blocks {100 * r['roll_rate']['spread_within_blocks']:.1f}%  [{label}]",
        f"k_launch {r['units']['k_launch_m_per_rad']:.3f} m of wall height per radian of launch angle  [{label}]; "
        f"share {share['low']:g} to {share['high']:g}, middle {share['mid']:g}  [{ASSUMED}]",
        "",
        f"Fit  [{label}]",
        f"  s0 = {fit['s0_m']:.4f} m    c = {fit['c_m_s_per_rad']:.5f} m per rad/s (95% interval "
        f"{rng_(fit['c_interval95'], '{:.5f}')}; bootstrap {rng_(fit['c_bootstrap95'], '{:.5f}')})",
        f"  the roll term carries {100 * fit['share_of_variance_at_mean_rho']:.0f}% of the variance at the mean "
        "roll rate",
        f"Primary test  [{label}]: likelihood ratio {test['lr']:.3f}, p = {test['p']:.4f} from {test['shuffles']} "
        f"shuffles of rho within blocks; alpha {test['alpha']}  ->  "
        f"{'REJECT b = 0' if test['reject'] else 'b = 0 stands'}",
        f"Rho-scaled scatter as a jitter (includes the watch clock's error, B2)  [{label}, share {ASSUMED}]: "
        f"{jit['at_mid_share']:.2f} ms at the middle share "
        f"(95% interval {rng_(jit['interval95_at_mid_share'])} ms); {rng_(jit['range_over_share'])} ms over the "
        "share's range",
        f"Ceiling  [{label}]: a jitter above {ceil['jitter_ms_at_mid_share']:.2f} ms (middle share; "
        f"{rng_(ceil['range_over_share'])} ms over the range) would by itself scatter the ball more than all the "
        f"scatter seen. A {power['for_jitter_ms']:g} ms jitter alone gives "
        f"{ceil['scatter_a_2ms_jitter_gives_m']:.3f} m.",
        f"Power of this session to see a {power['for_jitter_ms']:g} ms jitter  [{label}]: "
        + ", ".join(f"{100 * power[k]['power']:.0f}% at the {k.split('_')[0]} share"
                    for k in ("low_share", "mid_share", "high_share"))
        + f" (bar {100 * power['bar']:.0f}%)",
        f"VERDICT  [{label}]: {r['verdict']['code']}: {r['verdict']['words']}",
        "",
    ]
    sec = r["secondary_block_level"]
    if sec.get("available"):
        pw = sec.get("power_for_test_jitter_at_mid_share")
        lines.append(f"Secondary, block level  [{label}]: rank correlation {sec['rank_correlation']:+.2f} over "
                     f"{sec['blocks']} blocks, one-sided p = {sec['p_one_sided']:.3f}. LOW POWER: it would see a "
                     f"{power['for_jitter_ms']:g} ms jitter "
                     + (f"{100 * pw:.0f}% of the time" if pw is not None else "rarely")
                     + f" (mean rho^2 differs by only {100 * sec['mean_rho2_spread_across_blocks']:.1f}% "
                     "across blocks)")
    else:
        lines.append(f"Secondary, block level: not run ({sec.get('why')})")
    sens = r["sensitivity"]
    hs = sens["hand_speed_in_the_variance"]
    lines.append(f"Sensitivity  [{label}]: with hand speed squared in the variance, c = {hs['c']:.5f}, "
                 f"p = {hs['p']:.3f} "
                 f"(rho and hand speed correlate {hs['rho_speed_correlation']:+.2f})")
    for key, name in (("residuals_centred_within_blocks", "residuals centred within blocks"),
                      ("model_not_shown_the_roll_angle", "model not shown the roll angle, centred within blocks "
                       "(the pre-registered secondary read of the player; REPORT only, no verdict, power not "
                       "computed)")):
        s = sens.get(key)
        if s:
            lines.append(f"Sensitivity  [{label}]: {name}: s0 = {s['s0_m']:.4f} m, c = {s['c_m_s_per_rad']:.5f}, "
                         f"p = {s['p']:.3f}, as a jitter {s['jitter_ms_at_mid_share']:.2f} ms at the middle share")
    d = r["direct_check"]
    if d.get("available"):
        lines.append(f"Direct check  [{label}]: sd of (contact minus peak roll rate) = {d['sd_ms']:.2f} ms over "
                     f"{d['hits']} hits (robust {d['robust_sd_ms']:.2f} ms; the peak leads contact by "
                     f"{d['mean_lead_ms']:+.1f} ms on average). {d['reading']}")
        cmp_ = d.get("compared_with_the_law")
        if cmp_:
            lines.append(f"Direct check against the law  [{label}]: the rho-scaled scatter as a jitter is "
                         f"{cmp_['implied_s_t_ms']:.2f} ms "
                         f"at the middle share ({cmp_['implied_range_ms'][0]:.2f} to {cmp_['implied_range_ms'][1]:.2f}"
                         f" ms over the share); the direct sd {d['sd_ms']:.2f} ms is an upper bound, so the law "
                         + ("fits under it" if cmp_["law_within_the_bound"] else "exceeds it even at the largest "
                            "share"))
    else:
        lines.append(f"Direct check: not run ({d.get('why')})")
    lines += [f"note: {n}" for n in r["notes"]]
    return "\n".join(fit_width(lines, width=width))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mechanics.scatter", description=(
        "Test the scatter law: does wall-height scatter grow with the forearm's roll rate at contact? Report only."))
    parser.add_argument("--session", nargs="+", metavar="NAME", help="one or more sessions to pool (hits.parquet)")
    parser.add_argument("--synthetic", action="store_true", help="run on model.synthetic's made-up session (MOCK)")
    parser.add_argument("--null", action="store_true",
                        help="with --synthetic: the variant where nothing predicts the ball")
    parser.add_argument("--windows", help="JSON of watch windows, one per hit, for the direct check")
    parser.add_argument("--seed", type=int, default=DEFAULT.seed)
    parser.add_argument("--json", help="also write the report to this path")
    args = parser.parse_args(argv)
    if bool(args.session) == bool(args.synthetic):
        parser.error("give --session NAME [NAME ...] or --synthetic, one of the two")
    try:
        tables = mio.synthetic_tables(null=args.null) if args.synthetic else mio.load_tables(args.session)
        windows = mio.read_watch_windows(args.windows) if args.windows else None
        report = scatter_report(tables, replace(DEFAULT, seed=args.seed), windows)
    except MechanicsError as exc:
        print(f"mechanics.scatter: {exc}", file=sys.stderr)
        return 2
    print(format_report(report))
    if args.json:
        print(f"report written to {mio.write_report(args.json, report)}")
    return 0


__all__ = ["ALPHA", "DEFAULT", "JITTER_TEST_S", "LawFit", "OUTCOME", "POWER_BAR", "SHARES", "ScatterData",
           "ScatterSettings", "U_GRID", "b_interval", "block_codes", "block_level", "block_means", "bootstrap_c",
           "c_to_jitter", "direct_check", "dps_to_rad_s", "fit_law", "format_report", "grid_lr", "jitter_to_c", "main",
           "out_of_fold_residuals", "peak_roll_time", "permutation_p", "primary_test", "profile_loglik",
           "roll_scatter_m", "scatter_data", "scatter_report", "session_power", "simulated_sessions",
           "speed_sensitivity", "verdict", "wall_height_per_launch_rad", "within_block_orders"]

if __name__ == "__main__":
    raise SystemExit(main())
