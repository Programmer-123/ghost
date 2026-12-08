"""Block means, shifts from normal, drift, and the two slopes: pure functions on arrays. Owner: aryan.

Notation: hit i sits in block b. m_b is a block's mean, n_b its hit count, t_b when it was played.

Shift from normal.  baseline_b = a + c * t_b, the straight line through the normal blocks' means (with two
    normal blocks: the line joining them). shift_b = m_b - baseline_b. Every shift is one fixed weighted sum of
    block means (shift_contrasts), so its hit-noise error is known exactly.
Two readings of the gap between the normal blocks, because two blocks cannot tell them apart:
    A "drift"        the gap is a straight-line drift. Intervals resample hits inside each block (the block
                     bootstrap of a block's mean shift) and so carry hit noise and the drift's own uncertainty.
    B "block noise"  the gap is block-to-block noise with no drift. With two normal blocks the exact 80%
                     interval is (m_b - mean of normals) +- t(0.90, 1 df) * sqrt(3/4) * |gap|: about 2.7 gaps.
                     With one degree of freedom its width is itself random: when the two normal blocks happen to
                     agree it comes out narrower than hit noise alone. It is right on average over sessions
                     (validate C5 and C8b check that), not in every session.
Within slope.   y on all features with each block's mean removed from every column (block fixed effects).
Between slope.  For feature j: block means of (y minus the other features' within contributions) on block means
                of x_j, weighted by hits. Its error comes from the scatter of the block means themselves
                (blocks - 2 degrees of freedom), so block noise is inside its interval.
Noise fix.      Known measurement noise sd_j on feature j flattens the within slope. The corrected slope solves
                (S - (n - blocks) * diag(sd^2)) b = s, where S and s are the within sums of products.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as st

from causal.core import HIGH_PCT, INTERVAL, LOW_PCT, CausalError

T_TAIL = 0.5 + INTERVAL / 2.0  # 0.90: the upper quantile of a two-sided 80% interval


def block_means(V: np.ndarray, block: np.ndarray, n_blocks: int) -> tuple[np.ndarray, np.ndarray]:
    """(means (blocks, columns), counts (blocks,)). An empty block's mean is NaN."""
    V = np.asarray(V, float).reshape(len(block), -1)
    counts = np.bincount(block, minlength=n_blocks).astype(float)
    sums = np.zeros((n_blocks, V.shape[1]))
    np.add.at(sums, block, V)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sums / counts[:, None], counts


def block_vars(V: np.ndarray, block: np.ndarray, n_blocks: int) -> np.ndarray:
    """Each block's own variance of each column (n - 1 in the divisor); NaN with fewer than two hits."""
    V = np.asarray(V, float).reshape(len(block), -1)
    means, counts = block_means(V, block, n_blocks)
    ss = np.zeros_like(means)
    np.add.at(ss, block, (V - means[block]) ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts[:, None] > 1, ss / (counts[:, None] - 1.0), np.nan)


def within_sd(V: np.ndarray, block: np.ndarray, n_blocks: int) -> np.ndarray:
    """The spread of one hit about its own block's mean, pooled over blocks, per column."""
    V = np.asarray(V, float).reshape(len(block), -1)
    means, counts = block_means(V, block, n_blocks)
    dof = len(block) - int((counts > 0).sum())
    if dof <= 0:
        raise CausalError("no block has two hits, so there is no spread inside blocks to measure")
    return np.sqrt(((V - means[block]) ** 2).sum(axis=0) / dof)


def baseline_weights(times: np.ndarray, counts: np.ndarray, normal: list[int], drift: bool = True) -> np.ndarray:
    """W (blocks, blocks): baseline_b = W[b] @ block means. With drift, the hit-weighted straight line through
    the normal blocks' means against time, read at each block's time; without (or with one normal block, or
    normal blocks all at one time) the hit-weighted mean of the normal blocks."""
    times, counts = np.asarray(times, float), np.asarray(counts, float)
    normal = [k for k in normal if counts[k] > 0]
    if not normal:
        raise CausalError("the session has no normal block with usable hits, so there is nothing to measure an "
                          "instruction against: name the uninstructed blocks normal, normal-2 (or give --plan)")
    B = len(times)
    W = np.zeros((B, B))
    w = counts[normal]
    t = times[normal]
    if not drift or len(normal) < 2 or np.ptp(t) <= 0:
        W[:, normal] = w / w.sum()
        return W
    A = np.column_stack([np.ones(len(normal)), t])
    G = np.linalg.solve(A.T @ (A * w[:, None]), (A * w[:, None]).T)  # (2, normals): line coefficients from means
    W[:, normal] = np.column_stack([np.ones(B), times]) @ G
    return W


def shift_contrasts(times: np.ndarray, counts: np.ndarray, normal: list[int], drift: bool = True) -> np.ndarray:
    """C (blocks, blocks): shifts = C @ block means, each block's mean minus its normal baseline."""
    return np.eye(len(times)) - baseline_weights(times, counts, normal, drift)


def hit_noise_se(C: np.ndarray, variances: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Standard error (blocks, columns) of C @ means from hit noise alone: sqrt(sum_k C[b,k]^2 var_k / n_k)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        per = np.where(counts[:, None] > 0, variances / counts[:, None], 0.0)
    per = np.where(np.isfinite(per), per, 0.0)
    return np.sqrt((C ** 2) @ per)


def bootstrap_block_means(V: np.ndarray, block: np.ndarray, n_blocks: int, draws: int,
                          rng: np.random.Generator) -> np.ndarray:
    """(draws, blocks, columns): block means with the hits resampled, with replacement, inside each block."""
    V = np.asarray(V, float).reshape(len(block), -1)
    out = np.full((draws, n_blocks, V.shape[1]), np.nan)
    for b in range(n_blocks):
        rows = np.flatnonzero(block == b)
        if len(rows):
            out[:, b] = V[rows][rng.integers(0, len(rows), size=(draws, len(rows)))].mean(axis=1)
    return out


def percentile_interval(draws: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The 80% interval: the 10th and 90th percentile of the draws."""
    return np.percentile(draws, LOW_PCT, axis=axis), np.percentile(draws, HIGH_PCT, axis=axis)


@dataclass(frozen=True)
class Drift:
    """The change across the session read off the normal blocks alone, per column."""

    available: bool
    why: str
    change: np.ndarray  # last normal block's time minus the first's, times the fitted slope (with two: their gap)
    se_hit: np.ndarray  # its standard error from hit noise alone
    z: np.ndarray
    p: np.ndarray  # two-sided, hit noise only: small p means drift OR block noise, never which
    normal_blocks: int


def drift(means: np.ndarray, variances: np.ndarray, counts: np.ndarray, times: np.ndarray,
          normal: list[int]) -> Drift:
    normal = [k for k in normal if counts[k] > 0]
    nv = means.shape[1]
    nan = np.full(nv, np.nan)
    if len(normal) < 2 or np.ptp(np.asarray(times, float)[normal]) <= 0:
        return Drift(False, "drift needs two normal blocks played at different times; this session has "
                     f"{len(normal)}", nan, nan, nan, nan, len(normal))
    W = baseline_weights(times, counts, normal, drift=True)
    first, last = min(normal, key=lambda k: times[k]), max(normal, key=lambda k: times[k])
    a = (W[last] - W[first])[None, :]  # the fitted line's change between the first and last normal block
    change = (a @ means[:, :]).ravel() if not np.isnan(means[normal]).any() else nan
    se = hit_noise_se(a, variances, counts).ravel()
    with np.errstate(invalid="ignore", divide="ignore"):
        z = change / se
    return Drift(True, "", change, se, z, 2.0 * st.norm.sf(np.abs(z)), len(normal))


@dataclass(frozen=True)
class NoiseReading:
    """Reading B: the normal blocks differ by block noise, not drift. Exact under normal block noise."""

    available: bool
    why: str
    dof: int
    shift: np.ndarray  # (blocks, columns)
    se: np.ndarray  # (blocks, columns): block noise and hit noise together, estimated from the normal blocks
    half_width: np.ndarray  # of the 80% interval
    p: np.ndarray  # two-sided p that the shift is zero


def block_noise_reading(means: np.ndarray, counts: np.ndarray, times: np.ndarray, normal: list[int]) -> NoiseReading:
    """With two normal blocks: no drift, variance of a block mean = gap^2 / 2 (1 degree of freedom), shift =
    mean minus the normal blocks' mean, se = sqrt(1.5 * gap^2 / 2). With three or more: a straight-line drift
    is fitted as well and the scatter about it has (normal blocks - 2) degrees of freedom."""
    normal = [k for k in normal if counts[k] > 0]
    B, nv = means.shape
    nan = np.full((B, nv), np.nan)
    N = len(normal)
    if N < 2:
        return NoiseReading(False, f"block noise needs two or more normal blocks; this session has {N}", 0, nan, nan,
                            nan, nan)
    t = np.asarray(times, float)
    if N == 2 or np.ptp(t[normal]) <= 0:
        dof = N - 1
        centre = means[normal].mean(axis=0)
        var = means[normal].var(axis=0, ddof=1)
        shift = means - centre
        se = np.sqrt(var * (1.0 + 1.0 / N))[None, :].repeat(B, axis=0)
    else:
        dof = N - 2
        A = np.column_stack([np.ones(N), t[normal]])
        coef, *_ = np.linalg.lstsq(A, means[normal], rcond=None)
        var = ((means[normal] - A @ coef) ** 2).sum(axis=0) / dof
        Ab = np.column_stack([np.ones(B), t])
        lev = np.einsum("bi,ij,bj->b", Ab, np.linalg.inv(A.T @ A), Ab)
        shift = means - Ab @ coef
        se = np.sqrt(var[None, :] * (1.0 + lev[:, None]))
    with np.errstate(invalid="ignore", divide="ignore"):
        p = 2.0 * st.t.sf(np.abs(shift / se), dof)
    return NoiseReading(True, "", dof, shift, se, st.t.ppf(T_TAIL, dof) * se, p)


# ---- the two slopes ----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Within:
    coef: np.ndarray  # (features,) y on every feature at once, block means removed
    S_b: np.ndarray  # (blocks, features, features) each block's sums of products of the centred features
    s_b: np.ndarray  # (blocks, features) each block's sums of products with the centred outcome
    dof: int
    resid_sd: float


def within_fit(X: np.ndarray, y: np.ndarray, block: np.ndarray, n_blocks: int) -> Within:
    X, y = np.asarray(X, float), np.asarray(y, float)
    mx, counts = block_means(X, block, n_blocks)
    my, _ = block_means(y, block, n_blocks)
    Xc, yc = X - mx[block], y - my[block, 0]
    p = X.shape[1]
    dof = len(y) - int((counts > 0).sum()) - p
    if dof < 5:
        raise CausalError(f"{len(y)} hits in {int((counts > 0).sum())} blocks are too few to fit {p} features inside "
                          "blocks: use more hits or fewer features")
    S_b, s_b = np.zeros((n_blocks, p, p)), np.zeros((n_blocks, p))
    for b in range(n_blocks):
        rows = block == b
        S_b[b], s_b[b] = Xc[rows].T @ Xc[rows], Xc[rows].T @ yc[rows]
    S, s = S_b.sum(axis=0), s_b.sum(axis=0)
    if np.linalg.cond(S) > 1e12:
        raise CausalError("two features move exactly together inside blocks (or one never changes), so their "
                          "slopes cannot be told apart: drop one of them")
    coef = np.linalg.solve(S, s)
    resid = yc - Xc @ coef
    return Within(coef, S_b, s_b, dof, float(np.sqrt((resid ** 2).sum() / dof)))


def within_bootstrap(fit: Within, draws: int, rng: np.random.Generator) -> np.ndarray:
    """(draws, features): the within coefficients with whole blocks resampled, as scripts/physics_check.py does."""
    blocks = np.flatnonzero(np.abs(fit.S_b).sum(axis=(1, 2)) > 0)
    idx = blocks[rng.integers(0, len(blocks), size=(draws, len(blocks)))]
    S, s = fit.S_b[idx].sum(axis=1), fit.s_b[idx].sum(axis=1)
    ridge = 1e-10 * np.trace(fit.S_b.sum(axis=0)) / fit.S_b.shape[1]
    return np.linalg.solve(S + ridge * np.eye(S.shape[1]), s[..., None])[..., 0]


def noise_corrected(fit: Within, n_hits: int, n_blocks_used: int, noise_sd: np.ndarray) -> np.ndarray:
    """The within coefficients with known feature noise taken out (errors-in-variables, method of moments)."""
    S, s = fit.S_b.sum(axis=0), fit.s_b.sum(axis=0)
    fixed = S - (n_hits - n_blocks_used) * np.diag(np.asarray(noise_sd, float) ** 2)
    if np.linalg.eigvalsh(fixed).min() <= 1e-9 * np.trace(S):
        raise CausalError("the stated measurement noise is as large as a feature's whole spread inside blocks, so "
                          "nothing is left to fit a slope to: check the noise sd and its unit")
    return np.linalg.solve(fixed, s)


@dataclass(frozen=True)
class Between:
    slope: float
    se: float  # from the scatter of the block means about the line: block noise is inside it
    dof: int
    low: float
    high: float


def between_fit(xbar: np.ndarray, ybar: np.ndarray, counts: np.ndarray) -> Between:
    """Block means of y against block means of x, weighted by hits, with an intercept."""
    ok = (counts > 0) & np.isfinite(xbar) & np.isfinite(ybar)
    x, y, w = xbar[ok], ybar[ok], counts[ok].astype(float)
    dof = int(ok.sum()) - 2
    if dof < 1:
        raise CausalError("a between-block slope needs at least three blocks with hits")
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    sxx = float((w * (x - xm) ** 2).sum())
    if sxx <= 0:
        raise CausalError("the feature's block means are all the same, so there is no between-block slope")
    slope = float((w * (x - xm) * (y - ym)).sum() / sxx)
    resid = y - ym - slope * (x - xm)
    se = float(np.sqrt((w * resid ** 2).sum() / dof / sxx))
    half = float(st.t.ppf(T_TAIL, dof)) * se
    return Between(slope, se, dof, slope - half, slope + half)


def slope_difference(between: Between, within: float, within_se: float) -> dict[str, float]:
    """Between minus within, with a two-sided t test that they are equal. The between slope's error dominates,
    so the test uses its degrees of freedom (blocks - 2)."""
    diff = between.slope - within
    se = float(np.hypot(between.se, within_se))
    t = diff / se if se > 0 else np.nan
    half = float(st.t.ppf(T_TAIL, between.dof)) * se
    return {"difference": float(diff), "se": se, "low": float(diff - half), "high": float(diff + half),
            "t": float(t), "dof": int(between.dof), "p_equal": float(2.0 * st.t.sf(abs(t), between.dof))}


def variance_share_within(x: np.ndarray, block: np.ndarray, n_blocks: int) -> float:
    """The share of a feature's total variance that lies inside blocks (the rest is between blocks)."""
    means, _ = block_means(x, block, n_blocks)
    total = float(((x - x.mean()) ** 2).sum())
    return float(((x - means[block, 0]) ** 2).sum() / total) if total > 0 else float("nan")


__all__ = ["Between", "Drift", "NoiseReading", "T_TAIL", "Within", "baseline_weights", "between_fit", "block_means",
           "block_noise_reading", "block_vars", "bootstrap_block_means", "drift", "hit_noise_se", "noise_corrected",
           "percentile_interval", "shift_contrasts", "slope_difference", "variance_share_within", "within_bootstrap",
           "within_fit", "within_sd"]
