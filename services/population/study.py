"""The January study's analysis and its GO or NO-GO rule, dated Mon 7 Dec 2026. Owner: aryan.

The question: does knowing other players make a new player cheaper? The number:

    R = (own hits a new player needs before the fix direction is right 7 times in 10, with the population prior)
        / (the same without it)

How R is estimated from P players' sessions (each with blocks named normal, late, early, open and closed),
written down before any second player exists:

1. Leave one player out. Fit the population model (model.fit, no body metrics, each player their own noise)
   on the others, for wall height and wall sideways. That gives the held-out player's prior.
2. For that player, RESHUFFLES times: take two faults (late and open on even shuffles, early and closed on
   odd ones), set aside BASELINE_BALLS random hits of each as the "trial", and put the player's other hits in
   a random order (the pool). Their own range of every feature (10th to 90th percentile) and their usual
   ball (the mean wall point of the pool's normal blocks, used as the target) come from the pool.
3. For each n on GRID that the pool allows, give both arms the pool's first n hits:
   with the prior     the prior updated by those hits (model.posterior)
   without            the repo's Ridge on those hits alone; under MIN_OWN_HITS hits it has no answer
   and let the fix chooser (fixdir) pick a fix for each fault's five baseline hits. Right = the fix names
   the fault. A decline is a miss.
4. Accuracy at each n is the share right over shuffles and faults, averaged over players. Each arm's curve
   is made non-decreasing (isotonic regression) and N is the first n where it reaches 0.7 (straight lines
   between grid points). R = N with the prior / N without. If only the prior's arm gets to 0.7, the other N
   is put at the largest n tried, so R is an upper bound; if only the other arm does, R is a lower bound
   above 1; if neither does, R has no value and the study is inconclusive.
5. The 80% interval: resample the players with replacement BOOTSTRAPS times, redo step 4, take the 10th and
   90th percentile (a resample with no value counts as infinitely bad).

The rule (decide): GO when R is at most 0.5 and the interval's upper end is below 1. NO-GO when R is at
least 0.8. Anything else is inconclusive. Everything here is report only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from coach.hits import OWN_RANGE_PCT
from population import fixdir, model, own

DATE_FIXED = "2026-12-07"  # the date string; git shows the same thresholds in a commit dated 3 Dec 2026
GRID: tuple[int, ...] = (0, 3, 6, 9, 12, 15, 20, 25, 30, 40, 50, 65, 80, 100, 130)
RESHUFFLES = 4
PAIRS: tuple[tuple[str, str], ...] = (("late", "open"), ("early", "closed"))
THRESHOLD = 0.7  # "right 7 times in 10"
GO_AT = 0.5
NO_GO_AT = 0.8
INTERVAL = 0.8
BOOTSTRAPS = 400
FOLD_CHUNK = 30  # fast-EM steps between two looks at a leave-one-player-out fit
FOLD_TOL = 1e-3  # a fold stops when one chunk moves its prior's mean by less than this many prior sds and its sd
FOLD_MAX_STEPS = 3000  # by less than this share; it stops anyway after this many steps (counted as unconverged)
GO, NO_GO, INCONCLUSIVE = "GO", "NO-GO", "INCONCLUSIVE"
DECISIONS: tuple[str, ...] = (GO, NO_GO, INCONCLUSIVE)  # decide_many's codes 0, 1, 2


class StudyError(ValueError):
    """The study's analysis can't run on this input; the message says what to change."""


@dataclass(frozen=True)
class Prior:
    """A new player's prior for the fix outcomes (wall height, wall sideways), in its own standardised units."""

    x_mean: np.ndarray  # (..., F)
    x_sd: np.ndarray
    y_mean: np.ndarray  # (..., 2)
    y_sd: np.ndarray
    m0: np.ndarray  # (..., 2, d)
    S0: np.ndarray  # (..., 2, d, d)
    nu0: np.ndarray  # (..., 2)
    s0_2: np.ndarray  # (..., 2)
    max_decrease: float = 0.0  # the largest drop in the log-likelihood over every fit behind it (U8)
    steps: int = 0  # the most EM steps any fold took
    unconverged: int = 0  # folds stopped by FOLD_MAX_STEPS before meeting FOLD_TOL


PRIOR_ARRAYS = ("x_mean", "x_sd", "y_mean", "y_sd", "m0", "S0", "nu0", "s0_2")  # Prior's per-player fields


@dataclass(frozen=True)
class Sums:
    """Every player's sums for the fix outcomes, in the units of one reference scaler (the whole study's)."""

    x_mean: np.ndarray  # (..., F) the reference scaler
    x_sd: np.ndarray
    y_mean: np.ndarray  # (..., 2)
    y_sd: np.ndarray
    n: np.ndarray  # (..., P)
    A: np.ndarray  # (..., P, d, d) x'x
    b: np.ndarray  # (..., P, 2, d) x'y
    c: np.ndarray  # (..., P, 2) y'y


def sums_of(players: list[tuple[np.ndarray, np.ndarray]]) -> Sums:
    """Sums from each player's (features (n, F), fix outcomes (n, 2)); players may have different n."""
    X, Y = np.concatenate([x for x, _ in players]), np.concatenate([y for _, y in players])
    xm, xs, ym, ys = X.mean(0), X.std(0), Y.mean(0), Y.std(0)
    xs, ys = np.where(xs > 1e-12, xs, 1.0), np.where(ys > 1e-12, ys, 1.0)
    n, A, b, c = [], [], [], []
    for x, y in players:
        D = np.concatenate([np.ones((len(x), 1)), (np.asarray(x, float) - xm) / xs], axis=1)
        t = (np.asarray(y, float) - ym) / ys
        n.append(float(len(x)))
        A.append(D.T @ D)
        b.append(t.T @ D)
        c.append((t ** 2).sum(0))
    return Sums(xm, xs, ym, ys, np.array(n), np.stack(A), np.stack(b), np.stack(c))


def sums_of_stack(X: np.ndarray, Y: np.ndarray) -> Sums:
    """The same for stacks of studies whose players all have n hits: X (..., P, n, F), Y (..., P, n, 2)."""
    xm, xs = X.mean((-3, -2)), X.std((-3, -2))
    ym, ys = Y.mean((-3, -2)), Y.std((-3, -2))
    xs, ys = np.where(xs > 1e-12, xs, 1.0), np.where(ys > 1e-12, ys, 1.0)
    D = np.concatenate([np.ones((*X.shape[:-1], 1)), (X - xm[..., None, None, :]) / xs[..., None, None, :]], axis=-1)
    t = (Y - ym[..., None, None, :]) / ys[..., None, None, :]
    return Sums(xm, xs, ym, ys, np.full(X.shape[:-2], float(X.shape[-2])), np.swapaxes(D, -1, -2) @ D,
                np.einsum("...nd,...no->...od", D, t), (t ** 2).sum(-2))


def _converge(st: model.Stats, tol: float, chunk: int, max_steps: int) -> tuple[np.ndarray, ...]:
    """Fit every fold (leading axes of st) from its own start, chunk steps at a time, until one chunk moves its
    prior by less than tol (mean in prior sds, sd relative). A fold that has stopped is never stepped again, so
    no fold's answer depends on any other fold or study in the stack. Returns (m, S, nu0, s0_2, largest drop,
    most steps, folds stopped by max_steps)."""
    lead, Pm, d = st.n.shape[:-1], st.n.shape[-1], st.A.shape[-1]
    B = int(np.prod(lead))
    n, A, b, c = st.n.reshape(B, Pm), st.A.reshape(B, Pm, d, d), st.b.reshape(B, Pm, d), st.c.reshape(B, Pm)
    m_out, S_out, nu_out, s2_out = np.zeros((B, d)), np.zeros((B, d, d)), np.zeros(B), np.zeros(B)
    active, par, prev, steps, worst, capped = np.arange(B), None, None, 0, 0.0, 0
    while active.size:
        # tol=-inf: exactly `chunk` steps, never an early stop that would depend on the other folds
        f = model.fit(model.Stats(n=n[active], A=A[active], b=b[active], c=c[active]), accelerate=True,
                      tol=-np.inf, max_steps=chunk, init=par)
        steps += chunk
        worst = max(worst, f.max_decrease)
        m, S = model.prior_for(f)
        sd = np.sqrt(np.diagonal(S, axis1=-2, axis2=-1))
        done = np.zeros(active.size, dtype=bool)
        if prev is not None:
            done = (np.max(np.abs(m - prev[0]) / sd, -1) < tol) & (np.max(np.abs(sd / prev[1] - 1.0), -1) < tol)
        if steps >= max_steps:
            capped += int((~done).sum())
            done[:] = True
        idx = active[done]
        m_out[idx], S_out[idx], nu_out[idx], s2_out[idx] = m[done], S[done], f.nu0[done], f.s0_2[done]
        keep = ~done
        active = active[keep]
        par = model.Params(Wf=f.W[keep], tau2=f.tau2[keep], omega2=f.omega2[keep], s2=f.noise2[keep])
        prev = (m[keep], sd[keep])
    return (m_out.reshape(*lead, d), S_out.reshape(*lead, d, d), nu_out.reshape(lead), s2_out.reshape(lead), worst,
            steps, capped)


def fold_priors(sums: Sums, tol: float = FOLD_TOL, chunk: int = FOLD_CHUNK, max_steps: int = FOLD_MAX_STEPS) -> Prior:
    """Step 1 for every player at once: leave each one out, fit the population model on the rest (in units
    standardised over the rest only) and return the held-out player's prior, with leading axes (..., P).

    Each fold starts from its own players' lightly ridged fits (model.fit's own start) and nothing else: no fit
    that saw the held-out player touches their fold. It runs until one chunk of steps moves its prior by less
    than tol (see _converge). Near the boundary (players alike, so some spread is truly zero) EM creeps, so the
    answer can still sit some way from a fit run far longer: validate's S1 rows print that gap."""
    P, d = sums.A.shape[-3], sums.A.shape[-1]
    if P < 3:
        raise StudyError("leaving one player out needs at least three players (two to learn a spread from)")
    keep = np.array([[q for q in range(P) if q != p] for p in range(P)])  # (P folds, P - 1)
    n, A, b, c = sums.n[..., keep], sums.A[..., keep, :, :], sums.b[..., keep, :, :], sums.c[..., keep, :]
    N = n.sum(-1)[..., None]
    A_sum, b_sum, c_sum = A.sum(-3), b.sum(-3), c.sum(-2)
    mu = A_sum[..., 0, 1:] / N  # the rest's mean of every feature, reference units
    sd = np.sqrt(np.maximum(np.diagonal(A_sum, axis1=-2, axis2=-1)[..., 1:] / N - mu ** 2, 1e-24))
    my = b_sum[..., :, 0] / N  # (..., P, 2)
    sy = np.sqrt(np.maximum(c_sum / N - my ** 2, 1e-24))
    T = np.zeros((*mu.shape[:-1], d, d))
    T[..., 0, 0] = 1.0
    T[..., 0, 1:] = -mu / sd
    T[..., np.arange(1, d), np.arange(1, d)] = 1.0 / sd
    Af = np.swapaxes(T, -1, -2)[..., None, :, :] @ A @ T[..., None, :, :]
    m0, S0, nu0, s0_2, worst, steps, capped = [], [], [], [], 0.0, 0, 0
    for o in range(sums.b.shape[-2]):
        mo, so = my[..., o][..., None], sy[..., o][..., None]
        bo = np.einsum("...ji,...pj->...pi", T, b[..., o, :] - mo[..., None] * A[..., :, 0]) / so[..., None]
        co = (c[..., o] - 2.0 * mo * b[..., o, 0] + n * mo ** 2) / so ** 2
        m, S, nu, s2, w, st, cp = _converge(model.Stats(n=n, A=Af, b=bo, c=co), tol, chunk, max_steps)
        m0.append(m)
        S0.append(S)
        nu0.append(nu)
        s0_2.append(s2)
        worst, steps, capped = max(worst, w), max(steps, st), capped + cp
    return Prior(x_mean=sums.x_mean[..., None, :] + sums.x_sd[..., None, :] * mu, x_sd=sums.x_sd[..., None, :] * sd,
                 y_mean=sums.y_mean[..., None, :] + sums.y_sd[..., None, :] * my, y_sd=sums.y_sd[..., None, :] * sy,
                 m0=np.stack(m0, -2), S0=np.stack(S0, -3), nu0=np.stack(nu0, -1), s0_2=np.stack(s0_2, -1),
                 max_decrease=worst, steps=steps, unconverged=capped)


def grid_for(pool_hits: int, grid: tuple[int, ...] = GRID) -> tuple[int, ...]:
    used = tuple(g for g in grid if g <= pool_hits)
    if len(used) < 2:
        raise StudyError(f"a player has only {pool_hits} hits outside the trial hits: too few for a learning curve")
    return used


def _take(a: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Rows idx (..., k) of a (..., n, cols)."""
    return np.take_along_axis(a, idx[..., None], axis=-2)


def accuracy_curves(X: np.ndarray, Y: np.ndarray, block: np.ndarray, codes: dict[str, tuple[int, ...]],
                    prior: Prior, grid: tuple[int, ...], rng: np.random.Generator,
                    reshuffles: int = RESHUFFLES, cands: fixdir.Candidates | None = None,
                    features: tuple[str, ...] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Steps 2 and 3 for a stack of players with the same number of hits, by the stand-in chooser.

    X (..., n, F) features, Y (..., n, 2) wall height and wall sideways (m), block (..., n) or (n,) a whole
    number per hit; codes maps "normal", "late", "early", "open", "closed" to the block numbers of that kind.
    Returns the share right at every grid point, (..., G), with the prior and without."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    lead, n = X.shape[:-2], X.shape[-2]
    if cands is None:
        from model.data import FEATURES
        cands = fixdir.candidates(tuple(features) if features is not None else FEATURES)
    block = np.broadcast_to(np.asarray(block), (*lead, n))
    kind = {k: np.isin(block, list(v)) for k, v in codes.items()}
    for pair in PAIRS:
        for c in pair:
            if c not in kind or np.any(kind[c].sum(-1) < fixdir.BASELINE_BALLS):
                raise StudyError(f"every player needs at least {fixdir.BASELINE_BALLS} hits in a block named {c}")
    if "normal" not in kind or np.any(kind["normal"].sum(-1) < 1):
        raise StudyError("every player needs hits in a block named normal (their usual ball is the target)")
    pool_n = n - 2 * fixdir.BASELINE_BALLS
    grid = tuple(g for g in grid if g <= pool_n)
    acc = np.zeros((2, *lead, len(grid)))
    for s in range(reshuffles):
        pair = PAIRS[s % len(PAIRS)]
        perm = np.argsort(rng.random((*lead, n)), axis=-1)
        base, base_idx = np.zeros((*lead, n), dtype=bool), []
        for c in pair:
            is_c = np.take_along_axis(kind[c], perm, axis=-1)
            mine = is_c & (np.cumsum(is_c, axis=-1) <= fixdir.BASELINE_BALLS)
            base |= mine
            first = np.argsort(~mine, axis=-1, kind="stable")[..., :fixdir.BASELINE_BALLS]
            base_idx.append(np.take_along_axis(perm, first, axis=-1))
        pool_idx = np.take_along_axis(perm, np.argsort(base, axis=-1, kind="stable")[..., :pool_n], axis=-1)
        Xp, Yp = _take(X, pool_idx), _take(Y, pool_idx)
        own_lo, own_hi = np.percentile(Xp, OWN_RANGE_PCT, axis=-2)
        usual = np.take_along_axis(kind["normal"], pool_idx, axis=-1)
        if np.any(usual.sum(-1) < 1):
            raise StudyError("a player's pool has no normal hit left; give every player more normal hits")
        target = (Yp * usual[..., None]).sum(-2) / usual.sum(-1)[..., None]
        bX = np.stack([_take(X, i) for i in base_idx], axis=-3)  # (..., 2 faults, hits, F)
        miss = np.stack([_take(Y, i) for i in base_idx], axis=-3) - target[..., None, None, :]
        prep = fixdir.prepare(cands, bX, miss, own_lo[..., None, :], own_hi[..., None, :])
        right = np.stack([cands.right(c) for c in pair])  # (2 faults, C)
        D = np.concatenate([np.ones((*lead, pool_n, 1)), (Xp - prior.x_mean[..., None, :]) / prior.x_sd[..., None, :]],
                           axis=-1)
        Ys = (Yp - prior.y_mean[..., None, :]) / prior.y_sd[..., None, :]
        for g, k in enumerate(grid):
            Dk, Yk = D[..., :k, :], Ys[..., :k, :]
            A = (np.swapaxes(Dk, -1, -2) @ Dk)[..., None, :, :]
            b = np.einsum("...nd,...no->...od", Dk, Yk)
            m, V, _, _ = model.posterior(prior.m0, prior.S0, A, b, (Yk ** 2).sum(-2), float(k), prior.nu0, prior.s0_2)
            slope = prior.y_sd[..., None] * m[..., 1:] / prior.x_sd[..., None, :]
            var = (prior.y_sd[..., None] ** 2 * np.diagonal(V, axis1=-2, axis2=-1)[..., 1:]
                   / prior.x_sd[..., None, :] ** 2)
            arms = [(slope, var)]
            if k >= own.MIN_OWN_HITS:
                f = own.ridge(Xp[..., :k, :], Yp[..., :k, :])
                arms.append((f.slope, f.slope_var))
            for a, (sl, vr) in enumerate(arms):
                pick, _ = fixdir.choose(prep, sl[..., None, :, :], vr[..., None, :, :])  # (..., 2 faults)
                ok = np.take_along_axis(np.broadcast_to(right, (*lead, *right.shape)), np.maximum(pick, 0)[..., None],
                                        axis=-1)[..., 0] & (pick >= 0)
                acc[a, ..., g] += ok.mean(-1)
    acc /= reshuffles
    return acc[0], acc[1]


def isotonic(y: np.ndarray) -> np.ndarray:
    """The closest non-decreasing curve to y (..., G) in squared error: max over starts of min over ends of
    the mean of the stretch between them."""
    y = np.asarray(y, float)
    G = y.shape[-1]
    c = np.concatenate([np.zeros((*y.shape[:-1], 1)), np.cumsum(y, axis=-1)], axis=-1)
    j, k = np.arange(G)[:, None], np.arange(G)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        means = (c[..., None, 1:] - c[..., :-1, None]) / (k - j + 1)
    means = np.where(k >= j, means, np.inf)
    ends = np.minimum.accumulate(means[..., ::-1], axis=-1)[..., ::-1]  # [j, i]: min over ends k >= i
    return np.where(j <= k, ends, -np.inf).max(axis=-2)


def first_reach(curve: np.ndarray, grid: tuple[int, ...], level: float = THRESHOLD) -> np.ndarray:
    """The first n at which a non-decreasing curve (..., G) reaches level, straight lines between grid points;
    inf when it never does."""
    curve, x = np.asarray(curve, float), np.asarray(grid, float)
    hit = curve >= level
    g = hit.argmax(axis=-1)
    g0 = np.maximum(g - 1, 0)
    y1 = np.take_along_axis(curve, g[..., None], axis=-1)[..., 0]
    y0 = np.take_along_axis(curve, g0[..., None], axis=-1)[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(y1 > y0, (level - y0) / (y1 - y0), 1.0)
    n = np.where(g == 0, x[0], x[g0] + frac * (x[g] - x[g0]))
    return np.where(hit.any(axis=-1), n, np.inf)


def ratio(n_with: np.ndarray, n_without: np.ndarray, n_max: float) -> np.ndarray:
    """R from the two N (step 4): nan when neither arm reaches the level."""
    n_with, n_without = np.asarray(n_with, float), np.asarray(n_without, float)
    fw, fo = np.isfinite(n_with), np.isfinite(n_without)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(fw & fo, n_with / np.where(fo & (n_without > 0), n_without, 1.0), np.nan)
        r = np.where(fw & ~fo, n_with / n_max, r)
        r = np.where(~fw & fo, n_max / np.where(fo & (n_without > 0), n_without, 1.0), r)
    return r


def decide(r: float, hi: float) -> str:
    """The rule, fixed on DATE_FIXED. r: the estimate of R (nan = no value); hi: the 80% interval's upper end."""
    if not np.isfinite(r):
        return INCONCLUSIVE
    if r <= GO_AT and hi < 1.0:
        return GO
    if r >= NO_GO_AT:
        return NO_GO
    return INCONCLUSIVE


def decide_many(r: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """decide() for arrays: 0 = GO, 1 = NO-GO, 2 = inconclusive."""
    r, hi = np.asarray(r, float), np.asarray(hi, float)
    with np.errstate(invalid="ignore"):
        go = np.isfinite(r) & (r <= GO_AT) & (hi < 1.0)
        no = np.isfinite(r) & (r >= NO_GO_AT) & ~go
    return np.where(go, 0, np.where(no, 1, 2))


@dataclass
class Estimate:
    """Steps 4 and 5 for one study (or a stack of studies: every field then has leading axes)."""

    r: np.ndarray  # the estimate of R (nan = no value)
    lo: np.ndarray  # 80% interval
    hi: np.ndarray
    n_with: np.ndarray  # own hits needed with the prior (inf = never reached)
    n_without: np.ndarray
    curve_with: np.ndarray  # (..., G) share right against own hits, players averaged
    curve_without: np.ndarray
    grid: tuple[int, ...]
    players: int
    decision: np.ndarray = field(default_factory=lambda: np.array(2))  # 0 GO, 1 NO-GO, 2 inconclusive


def estimate(acc_with: np.ndarray, acc_without: np.ndarray, grid: tuple[int, ...], rng: np.random.Generator,
             bootstraps: int = BOOTSTRAPS) -> Estimate:
    """Steps 4 and 5 from every player's accuracy at every grid point: acc_* (..., P, G)."""
    aw, ao = np.asarray(acc_with, float), np.asarray(acc_without, float)
    P, n_max = aw.shape[-2], float(grid[-1])
    if P < 2:
        raise StudyError("R needs at least two players (one to hold out, one to learn from)")

    def one(w: np.ndarray, o: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nw, no = first_reach(isotonic(w), grid), first_reach(isotonic(o), grid)
        return ratio(nw, no, n_max), nw, no

    cw, co = aw.mean(-2), ao.mean(-2)
    r, nw, no = one(cw, co)
    idx = rng.integers(0, P, size=(bootstraps, P))
    rb, _, _ = one(np.moveaxis(aw[..., idx, :].mean(-2), -2, 0), np.moveaxis(ao[..., idx, :].mean(-2), -2, 0))
    rb = np.where(np.isnan(rb), np.inf, rb)  # a resample with no value counts as infinitely bad
    lo, hi = np.percentile(rb, [50.0 * (1 - INTERVAL), 100.0 - 50.0 * (1 - INTERVAL)], axis=0, method="lower")
    return Estimate(r=r, lo=lo, hi=hi, n_with=nw, n_without=no, curve_with=cw, curve_without=co, grid=tuple(grid),
                    players=P, decision=decide_many(r, hi))


def words(decision: Any) -> str:
    return DECISIONS[int(decision)]


def rule_text() -> str:
    """The rule in one line, as printed by power and validate."""
    return (f"dated {DATE_FIXED}: GO if R <= {GO_AT} and the {INTERVAL:.0%} interval's upper end < 1; "
            f"NO-GO if R >= {NO_GO_AT}; otherwise inconclusive")


__all__ = ["BOOTSTRAPS", "DATE_FIXED", "DECISIONS", "Estimate", "GO", "GO_AT", "GRID", "INCONCLUSIVE", "INTERVAL",
           "NO_GO", "NO_GO_AT", "PAIRS", "PRIOR_ARRAYS", "Prior", "RESHUFFLES", "StudyError", "Sums", "THRESHOLD",
           "accuracy_curves", "decide", "decide_many", "estimate", "first_reach", "fold_priors", "grid_for",
           "isotonic", "ratio", "rule_text", "sums_of", "sums_of_stack", "words"]
