"""The MOCK simulator: players whose response to each wording is drawn from planted distributions. Owner: aryan.

Every number here is MOCK, and every planted size is ASSUMED (World). A simulated player has one fix, from the
library in rotation, and its metric's mean and hit-to-hit sd come from model/synthetic.py BASE (the repo's own
MOCK scale). The player first hits a warm-up block, whose pooled sd is the player's measured swing scale
(log.swing_scale, the same formula as on court). Then each cue is one episode of 2k hits inside a block:

    k reset hits ("your usual swing")  ->  the cue  ->  k hits with the cue in mind

and every hit is

    metric = mean + block level + drift * hit number + [during the k cued hits] direction * (theta + block response)
             * swing sd + [during the reset, CARRYOVER of the last cue's effect] + Normal(0, swing sd)

theta (in swing sds) is drawn per player and cue: Normal(cue mean, PLAYER_SD), so a wording that helps one player
can backfire for another. The null world gives all of a player's cues one theta. Blocks hold five episodes, so a
block's level cancels in a row's response; its response shift does not. The log row's before and after means and
its response use log.response, as real rows do.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from model.synthetic import BASE

from cues import chooser as ch
from cues import model as md
from cues.core import K_HITS, MOCK, CuesError
from cues.library import LIBRARY, cues_for, target
from cues.log import CueRow, response, swing_scale


@dataclass(frozen=True)
class World:
    """What the simulator plants. Every field is ASSUMED; sizes are in the metric's hit-to-hit sds."""

    cue_means: tuple[float, ...] = (0.5, 0.3, 0.2, 0.0)  # each wording's mean effect across players
    player_sd: float = 0.5  # player-to-player sd of each wording's effect
    equal: bool = False  # the null world: every cue of a player works the same
    k: int = K_HITS
    warmup: int = 12  # warm-up hits, one block: the player's swing scale
    episodes_per_block: int = 5  # a block is five cues, 30 hits
    block_level_sd: float = 0.5  # block-to-block jump of the metric itself (cancels inside a block)
    block_response_sd: float = 0.15  # block-to-block shift of every cue's effect
    drift_total: float = -1.0  # fatigue: the metric falls this far over drift_hits hits
    drift_hits: int = 360
    carryover: float = 0.0  # share of the last cue's effect still there during the next reset hits

    @property
    def cues(self) -> int:
        return len(self.cue_means)

    def drift_per_hit(self) -> float:
        return self.drift_total / self.drift_hits


WORLD = World()


def fixes_for(players: int, fixed: str | None = None) -> list[str]:
    """Each simulated player's fix: the library's fixes in rotation, or one fix for everybody."""
    names = list(LIBRARY)
    return [fixed] * players if fixed else [names[i % len(names)] for i in range(players)]


def draw_thetas(world: World, players: int, rng: np.random.Generator) -> np.ndarray:
    """(players, cues): each player's true effect of each wording, in swing sds (MOCK)."""
    means = np.asarray(world.cue_means, float)
    if world.equal:
        return np.full((players, world.cues), means.mean()) + world.player_sd * rng.standard_normal((players, 1))
    return means[None, :] + world.player_sd * rng.standard_normal((players, world.cues))


def gap(thetas: np.ndarray) -> np.ndarray:
    """Best minus second best, per player, in swing sds."""
    s = np.sort(thetas, axis=1)
    return s[:, -1] - s[:, -2]


def thetas_where(world: World, players: int, rng: np.random.Generator, keep: str, size: float,
                 max_tries: int = 1000) -> tuple[np.ndarray, int]:
    """(players' thetas, players drawn): draws from the world, keeping only players where `keep` holds:
    'gap' (best beats second by at least `size`) or 'backfire' (some cue below -size). Rejection sampling."""
    kept: list[np.ndarray] = []
    drawn = 0
    for _ in range(max_tries):
        t = draw_thetas(world, max(players, 200), rng)
        drawn += len(t)
        ok = gap(t) >= size if keep == "gap" else t.min(axis=1) <= -size
        kept.append(t[ok])
        if sum(len(x) for x in kept) >= players:
            return np.concatenate(kept)[:players], drawn
    raise CuesError(f"the world rarely has players with {keep} {size}: too few kept")


@dataclass
class Run:
    """One simulated run of a policy over many players (every number MOCK)."""

    policy: str
    thetas: np.ndarray  # (players, cues), true, swing sds
    fixes: list[str]
    scale: np.ndarray  # (players,) true hit-to-hit sd, metric units
    scale_hat: np.ndarray  # (players,) measured from the warm-up block
    picks: np.ndarray  # (players, cues said)
    props: np.ndarray  # (players, cues said) LOGGED chance of each pick
    responses: np.ndarray  # (players, cues said) metric units
    blocks: np.ndarray  # (cues said,) each episode's block
    p_best: np.ndarray  # (players, cues said + 1, cues): after 0, 1, ... rows
    regret: np.ndarray  # (players, cues said) cumulative, swing sds, from the true thetas
    tau_floor: np.ndarray  # (players,) tau at the grid floor after the last row
    tau_ceiling: np.ndarray
    capped: np.ndarray  # (players, cues said) bool: some cue had no chance at that pick (the run cap)
    expected: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (players, cues) E[response] / scale
    before: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (players, cues said) mean of the k reset hits
    after: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (players, cues said) mean of the k cued hits

    @property
    def z(self) -> np.ndarray:
        return self.responses / self.scale_hat[:, None]


def run(world: World, policy: str, thetas: np.ndarray, rng: np.random.Generator, n_cues: int = 60,
        fixes: list[str] | None = None, settings: md.Settings = md.SETTINGS,
        chooser: ch.ChooserSettings = ch.CHOOSER) -> Run:
    """Simulate `n_cues` cues for every player under one policy."""
    players, cues = thetas.shape
    if cues != world.cues:
        raise CuesError("thetas need one column per wording in the world")
    fixes = fixes or fixes_for(players)
    cols = [target(f) for f in fixes]
    direction = np.array([d for _, d in cols], float)
    mean0 = np.array([BASE[c][0] for c, _ in cols])
    scale = np.array([BASE[c][1] for c, _ in cols])
    k = world.k
    drift = world.drift_per_hit() * scale  # metric units per hit

    warm = mean0[:, None] + world.block_level_sd * scale[:, None] * rng.standard_normal((players, 1)) \
        + drift[:, None] * np.arange(world.warmup)[None, :] + scale[:, None] * rng.standard_normal(
            (players, world.warmup))
    scale_hat = np.array([swing_scale(w, np.zeros(world.warmup)) for w in warm])

    n_blocks = -(-n_cues // world.episodes_per_block)
    level = world.block_level_sd * scale[:, None] * rng.standard_normal((players, n_blocks))
    resp_shift = world.block_response_sd * rng.standard_normal((players, n_blocks))
    stats = md.empty_stats(players, cues)
    last = np.full(players, -1)
    run_len = np.zeros(players, int)
    carry = np.zeros(players)
    picks = np.zeros((players, n_cues), int)
    props = np.zeros((players, n_cues))
    resp = np.zeros((players, n_cues))
    b_mean = np.zeros((players, n_cues))
    a_mean = np.zeros((players, n_cues))
    p_best = np.zeros((players, n_cues + 1, cues))
    capped = np.zeros((players, n_cues), bool)
    blocks = np.arange(n_cues) // world.episodes_per_block
    rows = np.arange(players)
    for t in range(n_cues):
        b = blocks[t]
        if t % world.episodes_per_block == 0:
            carry[:] = 0.0  # a new block starts fresh
        post = md.posterior(stats, settings)
        pick, prop, pb = ch.choose(policy, post, t, last, run_len, rng, chooser)
        p_best[:, t] = pb
        capped[:, t] = (last >= 0) & (run_len >= chooser.max_run) & (policy != "fixed")
        h0 = world.warmup + 2 * k * t
        hits_b = h0 + np.arange(k)
        hits_a = h0 + k + np.arange(k)
        base_b = mean0[:, None] + level[:, b:b + 1] + drift[:, None] * hits_b[None, :] + carry[:, None]
        before = base_b + scale[:, None] * rng.standard_normal((players, k))
        effect = direction * (thetas[rows, pick] + resp_shift[:, b]) * scale
        base_a = mean0[:, None] + level[:, b:b + 1] + drift[:, None] * hits_a[None, :] + effect[:, None]
        after = base_a + scale[:, None] * rng.standard_normal((players, k))
        r = np.asarray(response(before.mean(axis=1), after.mean(axis=1), direction))
        carry = world.carryover * effect
        md.add(stats, pick, r / scale_hat)
        picks[:, t], props[:, t], resp[:, t] = pick, prop, r
        b_mean[:, t], a_mean[:, t] = before.mean(axis=1), after.mean(axis=1)
        last, run_len = ch.update_run(last, run_len, pick)
    post = md.posterior(stats, settings)
    p_best[:, n_cues] = md.best_probability(post, rng, chooser.draws)
    best = thetas.max(axis=1)
    regret = np.cumsum(best[:, None] - thetas[rows[:, None], picks], axis=1)
    expected = thetas + (direction * world.drift_per_hit() * k)[:, None]
    return Run(policy=policy, thetas=thetas, fixes=fixes, scale=scale, scale_hat=scale_hat, picks=picks, props=props,
               responses=resp, blocks=blocks, p_best=p_best, regret=regret, tau_floor=post.tau_at_floor,
               tau_ceiling=post.tau_at_ceiling, capped=capped, expected=expected, before=b_mean, after=a_mean)


def to_rows(r: Run, player: int, policy_name: str | None = None) -> list[CueRow]:
    """One simulated player's cues as cue-log rows (log.CueRow, labelled MOCK), the schema court rows use."""
    fix = r.fixes[player]
    column, direction = target(fix)
    lib = cues_for(fix)
    k = WORLD.k
    return [CueRow(player=f"mock-player-{player}", session="mock-simulation", block=f"B{int(r.blocks[t]) + 1:02d}",
                   fix=fix, cue_id=lib[int(r.picks[player, t])].id, cue_hash=lib[int(r.picks[player, t])].hash,
                   delivery="voice", metric=column, direction=direction, k=k, before=float(r.before[player, t]),
                   after=float(r.after[player, t]), label=MOCK, hit_no=t + 1, propensity=float(r.props[player, t]),
                   policy=policy_name or r.policy) for t in range(r.picks.shape[1])]


__all__ = ["Run", "WORLD", "World", "draw_thetas", "fixes_for", "gap", "run", "thetas_where", "to_rows"]
