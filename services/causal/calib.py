"""Interventional calibration: does the model predict what an instruction did to the ball? Owner: aryan.

For each instructed block b of a session:

1. Fit the repo's learned model (model.learners.GP, the model evaluate.LEARNED names) on every usable hit of
   that session EXCEPT block b: leave one block out, as model/evaluate.py does.
2. PREDICTED shift = mean of the model's predictions over block b's measured features, minus the model's own
   baseline at that time: its predictions over the normal blocks' features, put through the same straight-line
   drift baseline as the observed shifts (stats.baseline_weights). The model's bias cancels, as in model/fix.py.
3. Observed shift = block b's mean outcome minus the normal baseline (stats.shift_contrasts).

Across blocks (and sessions, each with its own intercept):

    slope      least squares of observed on predicted shifts. 1 = the model's predicted changes are the right
               size, 0 = they tell nothing, below 1 = the model promises more than a deliberate change delivers.
               Its 80% interval uses the scatter of the blocks about the line (t, blocks - sessions - 1 d.o.f.).
    p          one-sided permutation test that observed goes up with predicted. Under "the instructions did
               nothing to the ball" the instructed blocks' observed shifts could have fallen on the blocks in any
               order. So the block means (less a straight-line drift fitted to all blocks) are dealt out again
               among a session's instructed blocks, each block's hits moved with them, and THE WHOLE PROCEDURE
               IS REFITTED each time (every left-out fit and
               every predicted shift), as the repo's own shuffle test does. p is the share of deals whose
               correlation between predicted and observed shifts is at least the real one, counting the real
               one. Shuffling the observed shifts against FIXED predictions (p_naive) is not justified here:
               the plan pairs its instructions (slow/hard, open/closed) and each block's prediction is learned
               largely from its partner's outcome, so the fixed predictions are not exchangeable with a deal.
               How far its size is off is not measured by validate.
    signs      in how many blocks the predicted and observed shifts point the same way.
    ranges     how many observed shifts fall inside the model's stated 80% range for the shift (the GP's joint
               uncertainty about the smooth relation), and inside that range widened by the noise of the balls
               in the two means. Neither range holds block noise.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import stats as st

from coach.baseline import Z80
from model.evaluate import LEARNED, MIN_TRAIN_ROWS
from model.learners import GP

from causal.core import CausalError, Hits
from causal.stats import T_TAIL, baseline_weights, block_means, shift_contrasts

assert LEARNED == "gp", "calib.py fits the repo's learned model, which evaluate.LEARNED says is the GP"
PERMUTATIONS = 20000  # Monte Carlo draws when every ordering is too many
EXACT_UP_TO = 8  # one session with this many instructed blocks or fewer: every ordering (8! = 40,320)
ALPHA = 0.05
NOT_SUPPORTED_BELOW = 0.5  # the pre-registered line: an 80% interval wholly below this


@dataclass(frozen=True)
class ModelShifts:
    """One session, one outcome: predicted and observed shifts of every instructed block that could be scored."""

    outcome: str
    blocks: tuple[int, ...]  # indices into hits.names
    predicted: np.ndarray
    low: np.ndarray  # the model's stated 80% range for the shift (the smooth relation, no ball noise)
    high: np.ndarray
    low_balls: np.ndarray  # the same range widened by the noise of the balls in the block means
    high_balls: np.ndarray
    observed: np.ndarray
    skipped: tuple[str, ...]
    predicted_deals: np.ndarray  # (deals, blocks) predicted shifts with the whole procedure refitted on each deal
    observed_deals: np.ndarray  # (deals, blocks) the observed shifts as dealt
    grid_edge: tuple[str, ...] = ()  # blocks whose GP fit (ranges=True) chose a length or noise at its grid's end


def model_shifts(hits: Hits, outcome: str, drift: bool = True, ranges: bool = True, deals: int = 0,
                 seed: int = 0) -> ModelShifts:
    """Leave each instructed block out, fit the GP on the rest, and predict that block's shift from normal.
    With deals > 0 the same is done for that many re-deals of the observed shifts (the refitted permutation)."""
    y = hits.y(outcome)
    counts = hits.counts()
    normal = [k for k in hits.normal_blocks() if counts[k] > 0]
    W = baseline_weights(hits.times, counts, normal, drift)
    C = shift_contrasts(hits.times, counts, normal, drift)
    means, _ = block_means(y, hits.block, hits.n_blocks)
    observed_all = C @ np.where(np.isfinite(means[:, 0]), means[:, 0], 0.0)
    normal_rows = np.flatnonzero(np.isin(hits.block, normal))
    scored, skipped = [], []
    for b in hits.instructed_blocks():
        n_test, n_train = int(counts[b]), hits.n - int(counts[b])
        if n_test < 2 or n_train < MIN_TRAIN_ROWS:
            skipped.append(f"{hits.names[b]}: {n_test} hits in the block and {n_train} outside it")
        else:
            scored.append(b)
    k = len(scored)
    s = observed_all[scored]
    rng = np.random.default_rng(seed)
    order = rng.permuted(np.tile(np.arange(k), (deals, 1)), axis=1) if deals and k else np.zeros((0, k), dtype=int)
    move = np.zeros((len(order), hits.n_blocks))  # what each deal adds to every hit of each block
    if len(order):
        r = _null_residuals(means[:, 0], counts, hits.times, drift)[scored]
        move[:, scored] = r[order] - r[None, :]
    pred, lo, hi, lo_b, hi_b = (np.full(k, np.nan) for _ in range(5))
    edge: list[str] = []
    pred_deals = np.full((len(order), k), np.nan)
    for i, b in enumerate(scored):
        test = np.flatnonzero(hits.block == b)
        train = np.flatnonzero(hits.block != b)
        rows = np.concatenate([test, normal_rows])
        a = np.concatenate([np.full(len(test), 1.0 / len(test)),
                            -W[b, hits.block[normal_rows]] / counts[hits.block[normal_rows]]])
        var = ball = float("nan")
        if ranges:  # the fitted GP's latent mean is predict_batch's first column (same settings and algebra)
            fit = GP().fit(hits.X[train], y[train])
            where = grid_edge(fit.length, fit.noise, hits.X.shape[1])
            if where:
                edge.append(f"{hits.names[b]} ({where})")
            mean, cov = fit.latent(hits.X[rows])
            pred[i] = float(a @ mean)
            var, ball = max(float(a @ cov @ a), 0.0), fit.s2 * fit.noise * float(a @ a)
        if len(order) or not ranges:
            Ytr = np.column_stack([y[train], y[train][:, None] + move[:, hits.block[train]].T])
            both = a @ GP().predict_batch(hits.X[train], Ytr, hits.X[rows])
            pred_deals[:, i] = both[1:]
            if not ranges:
                pred[i] = both[0]
        lo[i], hi[i] = pred[i] - Z80 * np.sqrt(var), pred[i] + Z80 * np.sqrt(var)
        lo_b[i], hi_b[i] = pred[i] - Z80 * np.sqrt(var + ball), pred[i] + Z80 * np.sqrt(var + ball)
    return ModelShifts(outcome, tuple(scored), pred, lo, hi, lo_b, hi_b, s.copy(), tuple(skipped), pred_deals,
                       s[None, :] + move[:, scored], tuple(edge))


def grid_edge(length: float, noise: float, n_features: int) -> str:
    """Where the GP's likelihood search stopped at an end of its grid (model.learners.GP.LENGTHS, NOISES), in
    words ("" when it did not). The best setting may then lie outside the grid, and the stated range is less
    trustworthy."""
    scale = np.sqrt(max(n_features, 1))
    ends = [("length", length, GP.LENGTHS[0] * scale, GP.LENGTHS[-1] * scale),
            ("noise share", noise, GP.NOISES[0], GP.NOISES[-1])]
    said = [f"{name} at its {'floor' if np.isclose(v, lo) else 'ceiling'}" for name, v, lo, hi in ends
            if np.isclose(v, lo) or np.isclose(v, hi)]
    return ", ".join(said)


def _null_residuals(means: np.ndarray, counts: np.ndarray, times: np.ndarray, drift: bool) -> np.ndarray:
    """What is dealt out again: each block's mean minus the straight line through ALL the block means against
    time (hit-weighted). If the instructions did nothing, every block informs the drift, and what is left
    over can be swapped between instructed blocks (the Freedman-Lane way of permuting beside a nuisance)."""
    ok = (counts > 0) & np.isfinite(means)
    A = np.ones((int(ok.sum()), 1))
    if drift and np.ptp(times[ok]) > 0:
        A = np.column_stack([A, times[ok]])
    w = np.sqrt(counts[ok])
    coef, *_ = np.linalg.lstsq(A * w[:, None], means[ok] * w, rcond=None)
    out = np.zeros(len(means))
    out[ok] = means[ok] - A @ coef
    return out


def _centred(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Each session's values minus that session's mean, along the last axis."""
    out = np.array(values, dtype=float)
    for g in np.unique(groups):
        sel = groups == g
        out[..., sel] -= out[..., sel].mean(axis=-1, keepdims=True)
    return out


def correlation(pred: np.ndarray, obs: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Correlation of observed with predicted shifts along the last axis, each session about its own mean.
    0 where either side does not vary."""
    p, o = _centred(pred, groups), _centred(obs, groups)
    den = np.sqrt((p * p).sum(axis=-1) * (o * o).sum(axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (p * o).sum(axis=-1) / den, 0.0)


def refit_p(pred: np.ndarray, obs: np.ndarray, groups: np.ndarray, pred_deals: np.ndarray,
            obs_deals: np.ndarray) -> float:
    """The refitted permutation p (see the module docstring): (1 + deals at least as correlated) / (1 + deals)."""
    real = float(correlation(pred, obs, groups))
    dealt = correlation(pred_deals, obs_deals, groups)
    return float((1 + (dealt >= real - 1e-12).sum()) / (len(dealt) + 1))


@lru_cache(maxsize=8)
def _orderings(k: int) -> np.ndarray:
    return np.array(list(itertools.permutations(range(k))), dtype=np.int64)


def permutation_p(pred: np.ndarray, obs: np.ndarray, groups: np.ndarray, seed: int = 0,
                  draws: int = PERMUTATIONS) -> tuple[float, str]:
    """One-sided p that observed goes up with predicted: observed shifts shuffled inside each session. (p, how)."""
    pred, obs, groups = np.asarray(pred, float), np.asarray(obs, float), np.asarray(groups)
    ids = list(dict.fromkeys(groups.tolist()))
    pt = np.concatenate([pred[groups == g] - pred[groups == g].mean() for g in ids])
    ot = [obs[groups == g] - obs[groups == g].mean() for g in ids]
    real = float(pt @ np.concatenate(ot))
    tol = 1e-12 * max(1.0, abs(real))
    if len(ids) == 1 and len(pt) <= EXACT_UP_TO:
        stat = ot[0][_orderings(len(pt))] @ pt
        return float((stat >= real - tol).mean()), f"every one of the {len(stat):,} orderings"
    rng = np.random.default_rng(seed)
    shuffled = np.concatenate([rng.permuted(np.tile(o, (draws, 1)), axis=1) for o in ot], axis=1)
    stat = shuffled @ pt
    return float((1 + (stat >= real - tol).sum()) / (draws + 1)), f"{draws:,} shuffles inside each session"


def slope_line(pred: np.ndarray, obs: np.ndarray, groups: np.ndarray) -> dict[str, float | int | None]:
    """Least squares of observed on predicted with one intercept per session, and its 80% t interval."""
    pred, obs, groups = np.asarray(pred, float), np.asarray(obs, float), np.asarray(groups)
    ids = list(dict.fromkeys(groups.tolist()))
    pt = np.concatenate([pred[groups == g] - pred[groups == g].mean() for g in ids])
    ot = np.concatenate([obs[groups == g] - obs[groups == g].mean() for g in ids])
    dof = len(pt) - len(ids) - 1
    sxx = float(pt @ pt)
    if dof < 1 or sxx <= 0:
        return {"slope": None, "se": None, "low": None, "high": None, "dof": dof, "resid_sd": None}
    slope = float(pt @ ot) / sxx
    resid = ot - slope * pt
    s = float(np.sqrt(resid @ resid / dof))
    se = s / np.sqrt(sxx)
    half = float(st.t.ppf(T_TAIL, dof)) * se
    return {"slope": slope, "se": float(se), "low": float(slope - half), "high": float(slope + half), "dof": dof,
            "resid_sd": s}


def summarise(pred: np.ndarray, obs: np.ndarray, groups: np.ndarray, low: np.ndarray | None = None,
              high: np.ndarray | None = None, low_balls: np.ndarray | None = None,
              high_balls: np.ndarray | None = None, seed: int = 0, draws: int = PERMUTATIONS,
              pred_deals: np.ndarray | None = None, obs_deals: np.ndarray | None = None,
              fitted: bool = True) -> dict[str, object]:
    """Everything the report says about one model and one outcome across the instructed blocks. fitted=False is
    for RULES, which learns nothing from the session: its predictions do not depend on any block's outcome, so
    shuffling the observed shifts against them is a valid test as it stands."""
    pred, obs = np.asarray(pred, float), np.asarray(obs, float)
    k = len(pred)
    out: dict[str, object] = {"blocks": k, "sessions": len(set(np.asarray(groups).tolist()))}
    if k < 3:
        out.update(available=False, why=f"{k} instructed blocks could be scored, and a slope needs at least 3")
        return out
    line = slope_line(pred, obs, groups)
    if line["slope"] is None:
        out.update(available=False, why="the model predicts the same shift for every block (or there are too few "
                                        "blocks per session), so there is no slope to fit")
        return out
    naive, how = permutation_p(pred, obs, groups, seed, draws)
    if pred_deals is not None and obs_deals is not None and len(pred_deals):
        p = refit_p(pred, obs, np.asarray(groups), pred_deals, obs_deals)
        how = f"{len(pred_deals):,} re-deals of the observed shifts, the whole procedure refitted on each"
    elif fitted:
        p, how = naive, how + ", predictions held fixed (NOT refitted: rejects too often when blocks are noisy)"
    else:
        p, how = naive, how + " (the predictions are not fitted to this session, so they stay fixed)"
    agree = int((np.sign(pred) == np.sign(obs)).sum())
    out.update(available=True, **line, p_above_zero=p, p_method=how, p_naive=naive, sign_agree=agree,
               sign_p=float(st.binom.sf(agree - 1, k, 0.5)),
               slope_through_origin=float(pred @ obs / (pred @ pred)) if float(pred @ pred) > 0 else None)
    if low is not None and high is not None:
        out["covered"] = int(((obs >= low) & (obs <= high)).sum())
    if low_balls is not None and high_balls is not None:
        out["covered_with_ball_noise"] = int(((obs >= low_balls) & (obs <= high_balls)).sum())
    out["verdict"] = verdict(out)
    return out


def verdict(s: dict[str, object]) -> str:
    """The pre-registered reading of a calibration slope."""
    if not s.get("available"):
        return "no verdict"
    if s["high"] < NOT_SUPPORTED_BELOW:
        return (f"not supported: the slope's whole 80% interval is below {NOT_SUPPORTED_BELOW:g}, so a deliberate "
                "change delivered less than half of what was predicted")
    if s["p_above_zero"] < ALPHA:
        where = ("its 80% interval includes 1" if s["low"] <= 1.0 <= s["high"] else
                 "its 80% interval is wholly below 1: the predicted changes are too big" if s["high"] < 1.0 else
                 "its 80% interval is wholly above 1: the predicted changes are too small")
        return f"supported in direction: the slope is above 0 (permutation p below {ALPHA:g}); {where}"
    return (f"undecided: the slope is not shown to be above 0 (permutation p {s['p_above_zero']:.3g}) and its 80% "
            f"interval is not wholly below {NOT_SUPPORTED_BELOW:g}")


def require_blocks(hits: Hits) -> None:
    if not hits.instructed_blocks():
        raise CausalError(f"session {hits.session} has no instructed block: every block is normal, so no "
                          "instruction can be compared with the model")


__all__ = ["ALPHA", "EXACT_UP_TO", "ModelShifts", "NOT_SUPPORTED_BELOW", "PERMUTATIONS", "correlation", "model_shifts",
           "grid_edge", "permutation_p", "refit_p", "require_blocks", "slope_line", "summarise", "verdict"]
