"""The four ways to choose the next block: fixed, random, D-optimal and decision-focused. Owner: aryan.

Every policy obeys what a real session imposes: the warm-up (the first block played) comes first, every other
block is a card played once and whole, and a policy sees only the hits of the blocks already played plus the
plan's intent for the rest, never an unplayed block's hits.

    fixed             the order as played (on the data day, the plan's order)
    random            one seeded shuffle of the cards after the warm-up
    d-optimal         the card with the largest expected gain in log det of the posterior precision
    decision-focused  the card with the largest expected information (bits) about the decision: which fix is
                      best for each of the trial's four faults (late, early, open, closed)

D-optimal and decision-focused fit onboarding/bayes.py's regression to the hits played so far (all nine
features; wall height and wall sideways) and look one card ahead. Candidate cards are scored on the same random
draws, so their scores differ only because the cards differ. Ties go to the card played first. When all 4,096
draws of the regression already agree on every fault's best fix, no card can tell more: decision-focused scores
every card 0 bits and so keeps the order as played.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from model.data import FEATURES, Dataset
from onboarding.bayes import (
    MC, block_model, block_rows, d_optimal_gain, decision_entropy, decision_information, decision_model, fit,
    warmup_scale,
)
from onboarding.plan import FAULTS, PlanError, blocks_in_order, fix_options

POLICIES: tuple[str, ...] = ("fixed", "random", "d-optimal", "decision-focused")
ADAPTIVE = ("d-optimal", "decision-focused")
UNITS = {"d-optimal": "nats of log det", "decision-focused": "bits"}
OWN_PCT = (10.0, 90.0)  # the player's own range, as coach/hits.py OWN_RANGE_PCT


@dataclass
class Card:
    """One block of the training day as a policy may see it once it is played."""

    name: str
    X: np.ndarray  # (hits, features) in the features' own units
    Y: np.ndarray  # (hits, 2): wall height, wall sideways (m)


@dataclass
class Choice:
    """One look-ahead: every candidate's score, the card chosen and the runner-up."""

    step: int  # 2 for the card after the warm-up
    chosen: str
    runner_up: str | None
    scores: dict[str, float]
    unit: str
    detail: dict[str, object] = field(default_factory=dict)


@dataclass
class Deal:
    policy: str
    order: list[str]
    choices: list[Choice]


def cards_from(ds: Dataset) -> dict[str, Card]:
    """The training day's blocks as cards, in the order they were played. ds has all nine features and the wall
    outcomes (wall height first)."""
    if tuple(ds.features) != tuple(FEATURES):
        raise PlanError("the policies plan with all nine features; pass the dataset before choosing a sensor set")
    return {b: Card(b, ds.X[ds.groups == b], ds.Y[ds.groups == b]) for b in blocks_in_order(ds.groups)}


@dataclass
class Planner:
    """Scores the cards not yet played, from the cards played so far."""

    target: tuple[float, float]  # (wall sideways from the forehand wall, wall height), m
    mc: MC = MC()
    d_draws: int = 16
    features: tuple[str, ...] = FEATURES

    def state(self, played: list[str], cards: dict[str, Card]) -> dict[str, object]:
        """The regression on the cards played so far, each unplayed block's model and the decision."""
        warm = played[0]
        scale = warmup_scale(cards[warm].X, self.features)
        X = np.vstack([cards[b].X for b in played])
        Y = np.vstack([cards[b].Y for b in played])
        rows = scale.rows(X)
        posts = [fit(rows, Y[:, j]) for j in range(Y.shape[1])]
        seen = {b: cards[b].X for b in played}
        hits = int(np.median([len(cards[b].X) for b in played]))
        faults = np.array([block_model(f, seen, scale, warm).mean for f in FAULTS])
        low, high = np.percentile(X, OWN_PCT[0], axis=0), np.percentile(X, OWN_PCT[1], axis=0)
        dm = decision_model(FAULTS, faults, fix_options(self.features), scale, low, high, self.target)
        return {"warm": warm, "scale": scale, "posts": posts, "seen": seen, "hits": hits, "decision": dm}

    def scores(self, kind: str, played: list[str], cards: dict[str, Card], candidates: list[str],
               seed: int) -> tuple[dict[str, float], dict[str, object]]:
        """Each candidate's score (D-optimal: nats of log det; decision-focused: bits), and what it was based on."""
        st = self.state(played, cards)
        scale, posts, dm = st["scale"], st["posts"], st["decision"]
        p = len(self.features)
        n_designs = self.d_draws if kind == "d-optimal" else self.mc.designs
        noise = np.random.default_rng([int(seed), 11])
        shift_noise = noise.standard_normal((n_designs, 1, p))
        swing_noise = noise.standard_normal((n_designs, st["hits"], p))
        out: dict[str, float] = {}
        detail: dict[str, object] = {}
        if kind == "d-optimal":
            for c in candidates:
                designs = block_rows(block_model(c, st["seen"], scale, st["warm"]), scale, shift_noise, swing_noise)
                out[c] = d_optimal_gain(posts[0].V, designs)
            return out, detail
        if kind != "decision-focused":
            raise PlanError(f"{kind} does not score cards; the scoring policies are {', '.join(ADAPTIVE)}")
        n_labels = len(dm.options)
        h_now = decision_entropy(posts, dm.decide, n_labels, np.random.default_rng([int(seed), 12]), self.mc.now)
        detail["entropy_now_bits"] = {f: float(h) for f, h in zip(FAULTS, h_now)}
        if float(h_now.sum()) <= 0.0:  # every draw already agrees on every fault's best fix: no card can tell more
            detail["certain"] = True
            return {c: 0.0 for c in candidates}, detail
        for c in candidates:
            designs = block_rows(block_model(c, st["seen"], scale, st["warm"]), scale, shift_noise, swing_noise)
            out[c] = decision_information(posts, designs, dm.decide, n_labels, np.random.default_rng([int(seed), 13]),
                                          self.mc.outer, self.mc.inner, h_now=float(h_now.sum()))
        return out, detail


def deal(policy: str, cards: dict[str, Card], planner: Planner, seed: int = 0) -> Deal:
    """The order this policy plays the cards in: the warm-up first, then every other card once."""
    names = list(cards)
    if not names:
        raise PlanError("there are no blocks to deal")
    if policy == "fixed":
        return Deal(policy, names, [])
    if policy == "random":
        rest = names[1:]
        perm = np.random.default_rng([int(seed), 1]).permutation(len(rest))
        return Deal(policy, [names[0]] + [rest[i] for i in perm], [])
    if policy not in ADAPTIVE:
        raise PlanError(f"unknown policy {policy!r}; the policies are {', '.join(POLICIES)}")
    order, choices = [names[0]], []
    remaining = names[1:]
    while remaining:
        if len(remaining) == 1:
            order.append(remaining.pop())
            break
        scores, detail = planner.scores(policy, order, cards, remaining, seed=int(seed) * 100 + len(order))
        ranked = sorted(remaining, key=lambda c: (-scores[c], remaining.index(c)))
        choices.append(Choice(step=len(order) + 1, chosen=ranked[0], runner_up=ranked[1], scores=scores,
                              unit=UNITS[policy], detail=detail))
        order.append(ranked[0])
        remaining.remove(ranked[0])
    return Deal(policy, order, choices)


def deal_all(cards: dict[str, Card], planner: Planner, seed: int = 0,
             policies: tuple[str, ...] = POLICIES) -> dict[str, Deal]:
    return {p: deal(p, cards, planner, seed) for p in policies}


__all__ = ["ADAPTIVE", "Card", "Choice", "Deal", "POLICIES", "Planner", "UNITS", "cards_from", "deal", "deal_all"]
