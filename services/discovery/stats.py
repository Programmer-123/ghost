"""The gate's arithmetic: the partial statistic, the within-block shuffle p value, LORD++ and Holm. Owner: aryan.

Pure functions on arrays. Nothing here reads a file or knows what an instrument is.

The statistic. r is the outcome's out-of-fold residual from the repo's ridge model on the nine features, one
block held out at a time. Inside every block r and the instrument z lose their block mean, and both lose what
the nine block-centred features explain. T is the correlation of what is left:

    w = P (r - block means)          P removes the block-centred features
    T = w . z~ / (|w| |P z~|)        z~ = z - block means

The p value. z is shuffled inside each block, never across blocks, so a number that only says which block a
hit came from has nothing left to shuffle. The blocks are split into two halves (even and odd, by order of
play). Each half gets `shuffles` random within-block shuffles plus the order as recorded. Every pairing of a
shuffle of one half with a shuffle of the other is one cell, (shuffles + 1) squared cells in all, and

    p = (cells whose statistic is at least the recorded one) / (number of cells).

This is exact whenever the instrument's values are exchangeable inside each block given the features and the
outcome: rows and columns of the table are then exchangeable, so the recorded cell is equally likely to hold
any rank. It costs two small matrix products, which is what lets LORD++ ask for levels near 1e-4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.special import ndtri, zeta

from discovery.errors import DiscoveryError
from model.learners import Ridge

MIN_TRAIN_ROWS = 5      # as model.evaluate.lobo
TINY = 1e-12


@dataclass(frozen=True)
class Half:
    """The rows of one half of the blocks, sorted by block, with what the shuffle needs of them."""
    rows: np.ndarray    # row numbers, blocks contiguous
    rank: np.ndarray    # the block's rank among this half's blocks, as float: added to the random keys
    w: np.ndarray       # w[rows]
    q: np.ndarray       # q[rows]


@dataclass(frozen=True)
class Design:
    """Everything about one day and one outcome that does not depend on the instrument."""
    w: np.ndarray       # (n,) the residual, block-centred, with the nuisance columns projected out
    q: np.ndarray       # (n, k) orthonormal basis of the block-centred nuisance columns
    block: np.ndarray   # (n,) block number 0..n_blocks-1, in order of play
    n_blocks: int
    w_norm: float
    halves: tuple[Half, Half]


@dataclass(frozen=True)
class Shuffle:
    """One shuffle test: the recorded statistic, its p value and how many cells the p value rests on."""
    statistic: float
    p: float
    cells: int


def block_numbers(blocks: Sequence) -> tuple[np.ndarray, list[str]]:
    """Blocks as numbers 0.. in the order they were played, and their names."""
    names = list(dict.fromkeys(str(b) for b in blocks))
    lookup = {name: i for i, name in enumerate(names)}
    return np.array([lookup[str(b)] for b in blocks], dtype=int), names


def centre_within(v: np.ndarray, block: np.ndarray, n_blocks: int) -> np.ndarray:
    """v with each block's own mean taken off (works on a vector or on the columns of a matrix)."""
    v = np.asarray(v, float)
    counts = np.bincount(block, minlength=n_blocks).astype(float)
    counts[counts == 0] = 1.0
    if v.ndim == 1:
        return v - (np.bincount(block, weights=v, minlength=n_blocks) / counts)[block]
    means = np.stack([np.bincount(block, weights=v[:, j], minlength=n_blocks) for j in range(v.shape[1])], axis=1)
    return v - (means / counts[:, None])[block]


def out_of_fold_residual(X: np.ndarray, Y: np.ndarray, block: np.ndarray) -> np.ndarray:
    """Outcome minus the ridge model's prediction, each block predicted by a model that never saw it.

    The same folds as model.evaluate.lobo and the same learner as model.learners.Ridge (a test checks that
    this equals model.evaluate.held_out_predictions on a made-up session).
    """
    X = np.asarray(X, float)
    Y2 = np.asarray(Y, float).reshape(len(X), -1)
    out = np.full(Y2.shape, np.nan)
    learner = Ridge()
    for b in range(int(block.max()) + 1 if len(block) else 0):
        test = np.flatnonzero(block == b)
        train = np.flatnonzero(block != b)
        if not len(test):
            continue
        if len(train) < MIN_TRAIN_ROWS:
            raise DiscoveryError(f"block {b} leaves only {len(train)} hits to learn from: the gate needs at least "
                                 "two blocks with enough clean hits")
        out[test] = Y2[test] - learner.predict_batch(X[train], Y2[train], X[test])
    return out.reshape(np.shape(Y))


def make_design(X: np.ndarray, residual: np.ndarray, block: np.ndarray, trend: bool = False) -> Design:
    """The fixed part of the test for one day and one outcome.

    trend=True also removes a straight-line drift in hit order inside each block (the drift check). The
    shuffle stays exact for any statistic, so this changes what the test is robust to, not its level.
    """
    X = np.asarray(X, float)
    block = np.asarray(block, int)
    n_blocks = int(block.max()) + 1
    nuisance = centre_within(X, block, n_blocks)
    if trend:
        cols = np.zeros((len(X), n_blocks))
        for b in range(n_blocks):
            rows = np.flatnonzero(block == b)
            cols[rows, b] = np.arange(len(rows)) - (len(rows) - 1) / 2.0
        nuisance = np.hstack([nuisance, cols])
    u, s, _ = np.linalg.svd(nuisance, full_matrices=False)
    q = u[:, s > 1e-10 * max(float(s[0]) if len(s) else 0.0, TINY)]
    rc = centre_within(np.asarray(residual, float), block, n_blocks)
    w = rc - q @ (q.T @ rc)
    halves = []
    for parity in (0, 1):
        rows = np.flatnonzero(block % 2 == parity)
        rows = rows[np.argsort(block[rows], kind="stable")]
        rank = (block[rows] // 2).astype(float)
        halves.append(Half(rows=rows, rank=rank, w=w[rows], q=q[rows]))
    return Design(w=w, q=q, block=block, n_blocks=n_blocks, w_norm=float(np.linalg.norm(w)),
                  halves=(halves[0], halves[1]))


def impute_block_median(z: np.ndarray, block: np.ndarray) -> tuple[np.ndarray, int]:
    """Missing values (NaN or infinite) replaced by their block's median. Returns the filled copy and the count.

    The fill moves with its hit under a within-block shuffle, so the shuffle test stays exact.
    """
    z = np.array(z, dtype=float)
    bad = ~np.isfinite(z)
    for b in np.unique(block[bad]):
        rows = block == b
        good = z[rows & ~bad]
        z[rows & bad] = float(np.median(good)) if len(good) else 0.0
    return z, int(bad.sum())


def within_block_parts(design: Design, z: np.ndarray) -> tuple[float, float]:
    """(sum of squares of z inside blocks, the part of it the nuisance columns do NOT explain)."""
    zc = centre_within(z, design.block, design.n_blocks)
    ssw = float(zc @ zc)
    proj = design.q.T @ zc
    return ssw, max(ssw - float(proj @ proj), 0.0)


def statistic(design: Design, z: np.ndarray) -> float:
    """T for the values as recorded (no shuffle). 0 when nothing of z is left to correlate."""
    zc = centre_within(z, design.block, design.n_blocks)
    ssw, left = within_block_parts(design, z)
    if design.w_norm <= TINY or left <= TINY * max(ssw, TINY):
        return 0.0
    return float(design.w @ zc) / (design.w_norm * float(np.sqrt(left)))


def shuffle_p(design: Design, z: np.ndarray, shuffles: int, rng: np.random.Generator, side: int = 0) -> Shuffle:
    """The within-block shuffle p value of T. side 0: two-sided. side +1 or -1: one-sided in that direction."""
    if shuffles < 1:
        raise DiscoveryError("the shuffle test needs at least one shuffle per half")
    zc = centre_within(z, design.block, design.n_blocks)
    ssw = float(zc @ zc)
    dots, projs = [], []
    for half in design.halves:
        zs = zc[half.rows]
        if len(zs):
            order = np.argsort(rng.random((shuffles, len(zs))) + half.rank, axis=1)
            zp = np.vstack([zs[None, :], zs[order]])
        else:
            zp = np.zeros((1, 0))
        dots.append(zp @ half.w)
        projs.append(zp @ half.q)
    num = np.add.outer(dots[0], dots[1])
    left = projs[0] @ projs[1].T                 # what the nuisance columns explain, cell by cell
    left *= -2.0
    left -= (projs[0] ** 2).sum(axis=1)[:, None]
    left -= (projs[1] ** 2).sum(axis=1)[None, :]
    left += ssw                                  # now: the sum of squares of z left in each cell
    floor = TINY * max(ssw, TINY)
    if design.w_norm <= TINY or left[0, 0] <= floor:
        return Shuffle(statistic=0.0, p=1.0, cells=int(num.size))
    recorded = float(num[0, 0]) / (design.w_norm * float(np.sqrt(left[0, 0])))
    if side == 0:    # |T| at least |T recorded|, compared as squares; a cell with nothing left counts against
        bar = (float(num[0, 0]) ** 2 / float(left[0, 0])) * (1.0 - 1e-12)
        np.multiply(num, num, out=num)
        left *= bar
        count = int(np.count_nonzero(num >= left))
    else:
        sign = 1.0 if side > 0 else -1.0
        t = sign * num / (design.w_norm * np.sqrt(np.maximum(left, floor)))
        count = int(np.count_nonzero((t >= sign * recorded - 1e-12 * max(1.0, abs(recorded))) | (left <= floor)))
    return Shuffle(statistic=recorded, p=count / num.size, cells=int(num.size))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Plain correlation, 0 when either side does not vary."""
    a = np.asarray(a, float) - float(np.mean(a))
    b = np.asarray(b, float) - float(np.mean(b))
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / den if den > TINY else 0.0


def _best_match(z: np.ndarray, others: np.ndarray, block: np.ndarray, n_blocks: int) -> np.ndarray:
    """|correlation| of z with each column of others, raw or block-centred, whichever is larger."""
    best = np.zeros(others.shape[1])
    for view in (lambda v: v - v.mean(axis=0), lambda v: centre_within(v, block, n_blocks)):
        a = view(z.reshape(-1, 1))[:, 0]
        o = view(others)
        den = np.linalg.norm(a) * np.linalg.norm(o, axis=0)
        best = np.maximum(best, np.where(den > TINY, np.abs(o.T @ a) / np.where(den > TINY, den, 1.0), 0.0))
    return best


def strongest_match(z: np.ndarray, others: np.ndarray, block: np.ndarray, n_blocks: int) -> tuple[int, float]:
    """(column of `others` most correlated with z, that |correlation|), raw or block-centred, whichever is
    larger, over the hits where both have a value (NaN = no value). (-1, 0.0) when there is nothing to compare."""
    z = np.asarray(z, float)
    others = np.asarray(others, float).reshape(len(z), -1)
    if others.shape[1] == 0:
        return -1, 0.0
    have = np.isfinite(z)
    best = np.zeros(others.shape[1])
    whole = np.isfinite(others[have]).all(axis=0)
    if whole.any() and have.sum() >= 3:
        best[whole] = _best_match(z[have], others[have][:, whole], block[have], n_blocks)
    for k in np.flatnonzero(~whole):
        both = have & np.isfinite(others[:, k])
        if both.sum() >= 3:
            best[k] = _best_match(z[both], others[both][:, [k]], block[both], n_blocks)[0]
    k = int(np.argmax(best))
    return k, float(best[k])


def share_left(z: np.ndarray, X: np.ndarray, block: np.ndarray, n_blocks: int) -> float:
    """The share of z's within-block variation that the columns of X do NOT explain, over the hits where z
    has a value. 1.0 means X says nothing about z, 0.0 means z is a combination of X's columns."""
    have = np.isfinite(z)
    zc = centre_within(np.asarray(z, float)[have], block[have], n_blocks)
    ssw = float(zc @ zc)
    if ssw <= TINY:
        return 0.0
    u, s, _ = np.linalg.svd(centre_within(np.asarray(X, float)[have], block[have], n_blocks), full_matrices=False)
    proj = u[:, s > 1e-10 * max(float(s[0]) if len(s) else 0.0, TINY)].T @ zc
    return max(ssw - float(proj @ proj), 0.0) / ssw


@dataclass(frozen=True)
class OnlineRule:
    """LORD++ (Ramdas, Yang, Wainwright, Jordan 2017): the level each test in a stream may use.

        level_t = g(t) W0 + (q - W0) g(t - t1) [t1 < t] + q * sum over later rejections j >= 2 of g(t - tj)

    t1, t2, ... are the tests rejected so far. g is positive, never rises and sums to 1:

        g(t) = c                              for t <= horizon      (every planned proposal is treated alike)
        g(t) = c * (t - horizon + 1) ** -e    after it              (a thin tail for proposals beyond the plan)

    with c = 1 / (horizon - 1 + zeta(e)). horizon = 1 is the usual power law. The false discovery rate stays
    at most q when the null p values are independent of each other and of the rest.
    """
    q: float = 0.10
    w0: float = 0.05
    horizon: int = 20
    exponent: float = 1.6

    def gamma(self, t: int) -> float:
        if t < 1:
            return 0.0
        c = 1.0 / (self.horizon - 1 + float(zeta(self.exponent, 1)))
        return c if t <= self.horizon else c * float(t - self.horizon + 1) ** -self.exponent

    def level(self, t: int, rejected_at: Sequence[int]) -> float:
        """The level of test number t (from 1), given the numbers of the tests rejected before it."""
        earlier = sorted(int(j) for j in rejected_at if int(j) < t)
        a = self.gamma(t) * self.w0
        for k, tj in enumerate(earlier):
            a += (self.q - self.w0 if k == 0 else self.q) * self.gamma(t - tj)
        return a


def normal_two_sided_z(p: float) -> float:
    """The z a two-sided normal test needs to reach p value p (used by a scripted adversary, never by the gate)."""
    return float(-ndtri(min(max(p, 1e-300), 1.0) / 2.0))


def holm(pvalues: Sequence[float], alpha: float = 0.05) -> tuple[list[bool], list[float]]:
    """Holm's step-down rule. Returns (rejected?, the bar each p value had to clear) in the input's order.

    The smallest p must be at most alpha / m, the next alpha / (m - 1), and so on. The first failure stops it:
    every larger p value is then kept, whatever its own bar says.
    """
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: (float(pvalues[i]), i))
    rejected, bars = [False] * m, [0.0] * m
    alive = True
    for step, i in enumerate(order):
        bars[i] = alpha / (m - step)
        alive = alive and float(pvalues[i]) <= bars[i]
        rejected[i] = alive
    return rejected, bars


def held_out_rmse(X: np.ndarray, y: np.ndarray, block: np.ndarray, extra: np.ndarray | None = None) -> float:
    """The ridge model's held-out error (root mean square, blocks held out), with `extra` as a tenth column
    when given. Descriptive only: the gate decides on the shuffle test, never on this number."""
    X = np.asarray(X, float)
    if extra is not None:
        X = np.column_stack([X, np.asarray(extra, float)])
    r = out_of_fold_residual(X, np.asarray(y, float), block)
    return float(np.sqrt(np.mean(r ** 2)))
