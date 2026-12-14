"""Which wording to say next: Thompson sampling, with an epsilon-greedy and a fixed-order baseline. Owner: aryan.

Thompson sampling picks each cue with the posterior probability that it is the player's best (model.py). Two
rules sit on top, both ASSUMED settings fixed before any result was seen:

    floor     every allowed cue keeps at least FLOOR chance, so a cue that looked bad early can still come back
    max run   no cue is said more than MAX_RUN times in a row; on the next pick that cue has no chance

    p_j = FLOOR + (1 - FLOOR * |allowed|) * q_j      q = Thompson's chances over the allowed cues, renormalised

The pick is drawn from p, and p of the picked cue is returned so the log can store it (offline.py needs it).
Epsilon-greedy picks the highest posterior mean with chance 1 - EPSILON and an allowed cue at random otherwise.
Fixed order says the cues in library order, round and round, whatever happens (each pick has probability 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cues.core import CuesError
from cues.model import Posterior, best_probability

POLICIES = ("thompson", "epsilon", "fixed")


@dataclass(frozen=True)
class ChooserSettings:
    floor: float = 0.025  # least chance of every allowed cue (10% exploration over four cues)
    max_run: int = 5  # never the same cue more than 5 times in a row
    epsilon: float = 0.10  # the epsilon-greedy baseline's chance of a random allowed cue
    draws: int = 1000  # Monte Carlo draws behind Thompson's chances

    def __post_init__(self) -> None:
        if not 0.0 <= self.floor < 0.25 or self.max_run < 1 or not 0.0 <= self.epsilon <= 1.0 or self.draws < 1:
            raise CuesError("chooser settings: floor in [0, 0.25), max_run at least 1, epsilon in [0, 1], draws >= 1")


CHOOSER = ChooserSettings()


def allowed(last: np.ndarray, run: np.ndarray, cues: int, max_run: int) -> np.ndarray:
    """(players, cues) bool: every cue except one just said max_run times in a row."""
    ok = np.ones((len(last), cues), bool)
    capped = (last >= 0) & (run >= max_run)
    ok[np.flatnonzero(capped), last[capped]] = False
    return ok


def thompson_chances(p_best: np.ndarray, ok: np.ndarray, floor: float) -> np.ndarray:
    """The chooser's chances: Thompson's over the allowed cues, renormalised, with every allowed cue at FLOOR or
    more. A player whose posterior puts all its weight on a capped cue gets the allowed cues evenly."""
    q = np.where(ok, p_best, 0.0)
    tot = q.sum(axis=1, keepdims=True)
    even = ok / ok.sum(axis=1, keepdims=True)
    q = np.where(tot > 0, q / np.where(tot > 0, tot, 1.0), even)
    n_ok = ok.sum(axis=1, keepdims=True)
    return np.where(ok, floor + (1.0 - floor * n_ok) * q, 0.0)


def epsilon_chances(mean: np.ndarray, ok: np.ndarray, epsilon: float) -> np.ndarray:
    """Epsilon-greedy's chances: the allowed cue with the highest posterior mean, else an allowed one at random."""
    masked = np.where(ok, mean, -np.inf)
    best = np.argmax(masked, axis=1)
    p = epsilon * ok / ok.sum(axis=1, keepdims=True)
    p[np.arange(len(best)), best] += 1.0 - epsilon
    return p


def draw(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One pick per player from each row of chances."""
    c = np.cumsum(p, axis=1)
    u = rng.random(len(p))[:, None] * c[:, -1:]
    return np.minimum((u >= c).sum(axis=1), p.shape[1] - 1)


def choose(policy: str, post: Posterior, step: int, last: np.ndarray, run: np.ndarray, rng: np.random.Generator,
           settings: ChooserSettings = CHOOSER) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(pick, its probability, Thompson's chances before the floor and the cap) for every player at one step."""
    players, cues = post.mean.shape
    p_best = best_probability(post, rng, settings.draws)
    if policy == "fixed":
        pick = np.full(players, step % cues)
        return pick, np.ones(players), p_best
    ok = allowed(last, run, cues, settings.max_run)
    if policy == "thompson":
        p = thompson_chances(p_best, ok, settings.floor)
    elif policy == "epsilon":
        p = epsilon_chances(post.mean, ok, settings.epsilon)
    else:
        raise CuesError(f"policy is one of {', '.join(POLICIES)}, not {policy!r}")
    pick = draw(p, rng)
    return pick, p[np.arange(players), pick], p_best


def update_run(last: np.ndarray, run: np.ndarray, pick: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The last cue said and how many times in a row, after this pick."""
    same = pick == last
    return pick.copy(), np.where(same, run + 1, 1)


__all__ = ["CHOOSER", "ChooserSettings", "POLICIES", "allowed", "choose", "draw", "epsilon_chances",
           "thompson_chances", "update_run"]
