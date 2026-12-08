"""Offline scoring of a new policy from logged cue rows, and the court test of whether wording matters.
Owner: aryan.

A logged row t has the cue a_t the chooser picked, the chooser's LOGGED chance mu_t of that pick and the response
r_t. A new stationary policy pi (a chance for each cue) is scored per player p, over that player's T rows:

    IPS   phi_p = (1/T) sum_t  pi(a_t) / mu_t * r_t
    DR    phi_p = (1/T) sum_t [ sum_j pi(j) q_p(j) + pi(a_t) / mu_t * (r_t - q_p(a_t)) ]

q_p is the reward model: the mean response of each cue over the rows of the OTHER players only (players are dealt
into FOLDS folds by their place in the list, and q for a player's fold is fitted on the other folds), so a player's
own rows can never move its own q. The estimate is the mean of phi_p over players and its 90% interval is
mean +- t(0.95, players - 1) * sd(phi_p) / sqrt(players): players are the independent units.

The court test asks whether this player's responses differ by wording. Its statistic is the one-way F of the
responses on the cue labels; its p value deals the labels out again inside each block (so a block's shift moves
with its own rows) and counts how often the dealt F is at least the observed one: p = (1 + count) / (1 + deals).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as st

from cues.core import CuesError

FOLDS = 5
LEVEL = 0.90


def cross_fit_q(picks: np.ndarray, responses: np.ndarray, cues: int, folds: int = FOLDS) -> np.ndarray:
    """(players, cues): each player's reward model, fitted only on the other folds' players. A cue with no rows
    in the other folds gets those folds' mean response."""
    players = picks.shape[0]
    if players < folds or folds < 2:
        raise CuesError(f"cross-fitting needs at least {folds} players and two folds")
    fold = np.arange(players) % folds
    q = np.zeros((players, cues))
    for f in range(folds):
        train = fold != f
        a, r = picks[train].ravel(), responses[train].ravel()
        overall = float(r.mean())
        means = np.array([r[a == j].mean() if (a == j).any() else overall for j in range(cues)])
        q[fold == f] = means
    return q


def ips_values(picks: np.ndarray, props: np.ndarray, responses: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """phi_p for inverse propensity scoring, one per player."""
    _check(picks, props, responses, pi)
    return (pi[picks] / props * responses).mean(axis=1)


def dr_values(picks: np.ndarray, props: np.ndarray, responses: np.ndarray, pi: np.ndarray,
              q: np.ndarray) -> np.ndarray:
    """phi_p for the doubly robust estimate, one per player, with the reward model q (players, cues)."""
    _check(picks, props, responses, pi)
    rows = np.arange(picks.shape[0])[:, None]
    direct = (q * pi[None, :]).sum(axis=1)
    return direct + (pi[picks] / props * (responses - q[rows, picks])).mean(axis=1)


def _check(picks: np.ndarray, props: np.ndarray, responses: np.ndarray, pi: np.ndarray) -> None:
    if picks.shape != props.shape or picks.shape != responses.shape:
        raise CuesError("picks, logged chances and responses need the same shape (players, rows)")
    if not (np.isfinite(props).all() and (props > 0).all() and (props <= 1).all()):
        raise CuesError("every logged chance must be in (0, 1]: a row without one can't be scored offline")
    if abs(float(pi.sum()) - 1.0) > 1e-9 or (pi < 0).any():
        raise CuesError("a policy gives each cue a chance, and the chances add up to 1")


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float
    players: int


def estimate(phi: np.ndarray, level: float = LEVEL) -> Estimate:
    """The mean of per-player values with its t interval (players are the independent units)."""
    phi = np.asarray(phi, float)
    n = len(phi)
    if n < 2:
        raise CuesError("an interval needs at least two players")
    m = float(phi.mean())
    half = float(st.t.ppf(0.5 + level / 2.0, n - 1) * phi.std(ddof=1) / np.sqrt(n))
    return Estimate(value=m, low=m - half, high=m + half, players=n)


def f_statistic(z: np.ndarray, cue: np.ndarray) -> float:
    """One-way F of responses on cue labels (cues with rows only)."""
    labels = np.unique(cue)
    n, g = len(z), len(labels)
    if g < 2 or n <= g:
        raise CuesError("the F test needs at least two cues and more rows than cues")
    grand = z.mean()
    between = sum(len(z[cue == c]) * (z[cue == c].mean() - grand) ** 2 for c in labels)
    within = sum(((z[cue == c] - z[cue == c].mean()) ** 2).sum() for c in labels)
    if within <= 0:
        return float("inf")
    return float((between / (g - 1)) / (within / (n - g)))


def deal_within_blocks(cue: np.ndarray, block: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The cue labels dealt out again inside each block."""
    out = cue.copy()
    for b in np.unique(block):
        idx = np.flatnonzero(block == b)
        out[idx] = cue[rng.permutation(idx)]
    return out


def wording_test(z: np.ndarray, cue: np.ndarray, block: np.ndarray, deals: int,
                 rng: np.random.Generator) -> tuple[float, float]:
    """(F, p): does the response differ by wording? p from `deals` deals of the labels within blocks."""
    z, cue, block = np.asarray(z, float), np.asarray(cue), np.asarray(block)
    f0 = f_statistic(z, cue)
    count = sum(f_statistic(z, deal_within_blocks(cue, block, rng)) >= f0 - 1e-12 for _ in range(deals))
    return f0, (1.0 + count) / (1.0 + deals)


def entering_rows(cue: np.ndarray, min_rows: int) -> np.ndarray:
    """bool per row: rows of cues with at least `min_rows` usable rows (the rows a verdict uses)."""
    cue = np.asarray(cue)
    labels, counts = np.unique(cue, return_counts=True)
    keep = set(labels[counts >= min_rows].tolist())
    return np.array([c in keep for c in cue.tolist()], bool)


__all__ = ["Estimate", "FOLDS", "LEVEL", "cross_fit_q", "deal_within_blocks", "dr_values", "entering_rows",
           "estimate", "f_statistic", "ips_values", "wording_test"]
