"""The response model: per player and cue, the change in the targeted metric, with a prior shared by the cues of
one fix (empirical Bayes, numpy only). Owner: aryan.

Responses are put in the player's own swing sds first (z = response / the metric's hit-to-hit sd, log.swing_scale).
For one player and one fix with cues j = 1..J:

    z ~ Normal(theta_j, sigma^2)                one row: the change after one delivery of cue j
    theta_j ~ Normal(mu, tau^2)                 the cues of one fix share a prior
    mu ~ Normal(0, MU_SD^2)                     ASSUMED: before any data a cue is expected to do nothing

sigma^2 is the pooled within-cue variance, steadied by NOISE_DOF pseudo-rows at 2 / k (the variance of a difference
of two k-hit means of unit-sd hits, ASSUMED). tau is the empirical Bayes step: the value on a fixed grid that
maximises the marginal likelihood of the cue means with mu integrated out,

    ybar_j ~ Normal(0, D + MU_SD^2 11'),   D = diag(tau^2 + sigma^2 / n_j)   (cues with n_j > 0 only)

and each cue's posterior, given tau and the posterior mean of mu, is the usual normal-normal one:

    precision_j = 1 / tau^2 + n_j / sigma^2,   mean_j = (mu / tau^2 + n_j ybar_j / sigma^2) / precision_j

Every array has one row per player, so many players are updated at once. Only a player's own rows enter that
player's posterior: nothing is pooled across players here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cues.core import K_HITS, CuesError


@dataclass(frozen=True)
class Settings:
    """The response model's settings, all ASSUMED and fixed before any simulated result was seen."""

    noise_dof: float = 4.0  # pseudo-rows behind the prior noise variance 2 / k
    mu_sd: float = 1.0  # prior sd of a fix's mean cue effect, in swing sds
    tau_min: float = 0.05  # the grid searched for tau, in swing sds
    tau_max: float = 2.0
    tau_steps: int = 40
    k: int = K_HITS

    def grid(self) -> np.ndarray:
        return np.geomspace(self.tau_min, self.tau_max, self.tau_steps)


SETTINGS = Settings()


@dataclass(frozen=True)
class Posterior:
    """Every player's cue posteriors at one moment."""

    mean: np.ndarray  # (players, cues) in swing sds
    sd: np.ndarray  # (players, cues)
    mu: np.ndarray  # (players,) posterior mean of the fix's mean cue effect
    tau: np.ndarray  # (players,) the empirical Bayes spread across cues
    sigma: np.ndarray  # (players,) one row's noise sd
    tau_at_floor: np.ndarray  # (players,) bool: tau is the grid's smallest value
    tau_at_ceiling: np.ndarray  # (players,) bool: tau is the grid's largest value


def empty_stats(players: int, cues: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(n, sum, sum of squares) per player and cue, all zero."""
    if players < 1 or cues < 2:
        raise CuesError("the model needs at least one player and two cues")
    z = np.zeros((players, cues))
    return z.copy(), z.copy(), z.copy()


def add(stats: tuple[np.ndarray, np.ndarray, np.ndarray], cue: np.ndarray, z: np.ndarray,
        mask: np.ndarray | None = None) -> None:
    """Add one row per player (cue index, response in swing sds) to the running sums, in place."""
    n, s, ss = stats
    rows = np.arange(n.shape[0])
    m = np.ones(n.shape[0], bool) if mask is None else np.asarray(mask, bool)
    cue = np.asarray(cue, int)
    z = np.asarray(z, float)
    if not np.isfinite(z[m]).all():
        raise CuesError("a response is not a number: the row can't enter the model")
    np.add.at(n, (rows[m], cue[m]), 1.0)
    np.add.at(s, (rows[m], cue[m]), z[m])
    np.add.at(ss, (rows[m], cue[m]), z[m] ** 2)


def stats_from_rows(cue: np.ndarray, z: np.ndarray, cues: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The running sums of one player's rows (cue indices and responses in swing sds)."""
    stats = empty_stats(1, cues)
    for c, v in zip(np.asarray(cue, int), np.asarray(z, float)):
        add(stats, np.array([c]), np.array([v]))
    return stats


def posterior(stats: tuple[np.ndarray, np.ndarray, np.ndarray], settings: Settings = SETTINGS) -> Posterior:
    """Every player's posterior from that player's own rows (see the module docstring)."""
    n, s, ss = stats
    has = n > 0
    nn = np.where(has, n, 1.0)
    ybar = np.where(has, s / nn, 0.0)
    ssw = np.clip(np.where(has, ss - s ** 2 / nn, 0.0), 0.0, None).sum(axis=1)
    dof = np.clip(n.sum(axis=1) - has.sum(axis=1), 0.0, None)
    s0sq = 2.0 / settings.k
    sig2 = (ssw + settings.noise_dof * s0sq) / (dof + settings.noise_dof)
    g = settings.grid()
    big = g[None, :, None] ** 2 + sig2[:, None, None] / nn[:, None, :]  # (players, grid, cues)
    w = np.where(has[:, None, :], 1.0 / big, 0.0)
    sw = w.sum(axis=2)
    swy = (w * ybar[:, None, :]).sum(axis=2)
    swyy = (w * ybar[:, None, :] ** 2).sum(axis=2)
    m2 = settings.mu_sd ** 2
    logdet = np.where(has[:, None, :], np.log(big), 0.0).sum(axis=2) + np.log1p(m2 * sw)
    quad = swyy - m2 * swy ** 2 / (1.0 + m2 * sw)
    gi = np.argmax(-0.5 * (logdet + quad), axis=1)  # a tie (no data) takes the smallest tau
    rows = np.arange(n.shape[0])
    tau = g[gi]
    mu = swy[rows, gi] / (1.0 / m2 + sw[rows, gi])
    prec = 1.0 / tau[:, None] ** 2 + n / sig2[:, None]
    mean = (mu[:, None] / tau[:, None] ** 2 + s / sig2[:, None]) / prec
    return Posterior(mean=mean, sd=np.sqrt(1.0 / prec), mu=mu, tau=tau, sigma=np.sqrt(sig2),
                     tau_at_floor=gi == 0, tau_at_ceiling=gi == len(g) - 1)


def best_probability(post: Posterior, rng: np.random.Generator, draws: int) -> np.ndarray:
    """(players, cues): the posterior probability that each cue is the player's best, from `draws` joint draws.
    This is also Thompson sampling's chance of picking each cue."""
    if draws < 1:
        raise CuesError("best_probability needs at least one draw")
    players, cues = post.mean.shape
    theta = post.mean[:, None, :] + post.sd[:, None, :] * rng.standard_normal((players, draws, cues))
    top = np.argmax(theta, axis=2)
    return np.stack([(top == j).mean(axis=1) for j in range(cues)], axis=1)


__all__ = ["Posterior", "SETTINGS", "Settings", "add", "best_probability", "empty_stats", "posterior",
           "stats_from_rows"]
