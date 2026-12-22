"""The decision rule: hard limits first, then the TRY and FULL bars on a forecast, then utility. Owner: aryan.

Plain code, constants ASSUMED (params.py, section 6 of the spec). Hard limits, before any forecast is looked at:
(1) the pack's forbidden (slot, sign) is never a candidate; (2) dose <= the level's budget in own-SD, shared or
style; (3) dose x observed SD <= 0.9 R_obs on that side; (4) on a shared slot, with m = observed mean - (W z)_j:
if |m| > band the cue must point towards the band, else the predicted new mean m + sign x dose x SD stays inside.
TRY: P(G > 0) >= 0.55, P(G < -0.10) <= 2 x cap, E[G] >= G_MIN / 2. FULL: P(G > 0) >= P_ADVISE, P(G < -0.10) <= cap,
E[G] >= G_MIN. Utility = E[G] - LAMBDA x dose.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from coachmodel import params as P
from coachmodel.features import CAND_DOSE, CAND_SIGN, CAND_SLOT
from coachmodel.metrics import p_better, p_worse


def _per_level(d: dict) -> np.ndarray:
    return np.array([d[lv] for lv in P.LEVELS], float)


@dataclass(frozen=True)
class Rules:
    budget_shared: np.ndarray = field(default_factory=lambda: _per_level(
        {k: v["shared"] for k, v in P.BUDGET_OWN_SD.items()}))
    budget_style: np.ndarray = field(default_factory=lambda: _per_level(
        {k: v["style"] for k, v in P.BUDGET_OWN_SD.items()}))
    p_advise: np.ndarray = field(default_factory=lambda: _per_level(P.P_ADVISE))
    harm_cap: np.ndarray = field(default_factory=lambda: _per_level(P.P_HARM_CAP))
    g_min: np.ndarray = field(default_factory=lambda: _per_level(P.G_MIN))
    lam: np.ndarray = field(default_factory=lambda: _per_level(P.LAMBDA_CHANGE))
    max_tests: np.ndarray = field(default_factory=lambda: _per_level(P.MAX_TESTS).astype(int))
    harm_delta: float = P.HARM_DELTA
    p_try: float = P.P_TRY
    own_z_keep: float = P.OWN_Z_KEEP
    max_blocks: int = P.MAX_BLOCKS_PER_CANDIDATE
    max_distinct: int = P.MAX_DISTINCT_TESTED


DEFAULT = Rules()


@dataclass(frozen=True)
class GuardInputs:
    """Everything the hard limits read: observed or public, per player (N rows)."""
    level: np.ndarray  # (N,) 0 rec, 1 club, 2 elite
    shared: np.ndarray  # (N, 8) bool, the pack's
    forbidden: np.ndarray  # (N, 2) slot, sign
    band: np.ndarray  # (N,)
    mean: np.ndarray  # (N, 8) observed
    opt: np.ndarray  # (N, 8) the pack's expected optimum W z
    sd: np.ndarray  # (N, 8) observed
    R_obs: np.ndarray  # (N, 8, 2)


def guards(g: GuardInputs, rules: Rules = DEFAULT) -> dict[str, np.ndarray]:
    """Each hard limit as an (N, 64) bool array (True = passes), plus "all"."""
    j, s, d = CAND_SLOT, CAND_SIGN, CAND_DOSE
    n = len(g.level)
    shared_c = g.shared[:, j]
    not_forbidden = ~((g.forbidden[:, 0:1] == j[None]) & (g.forbidden[:, 1:2] == s[None]))
    budget = np.where(shared_c, rules.budget_shared[g.level][:, None], rules.budget_style[g.level][:, None])
    in_budget = d[None] <= budget + 1e-12
    side = (s > 0).astype(int)
    feasible = d[None] * g.sd[:, j] <= P.FEASIBLE_SHARE * g.R_obs[:, j, side] + 1e-12
    m = (g.mean - g.opt)[:, j]
    band = g.band[:, None]
    towards = -np.sign(m) == s[None]
    new_m = m + s[None] * d[None] * g.sd[:, j]
    direction = np.where(np.abs(m) > band, towards, np.abs(new_m) <= band)
    direction = np.where(shared_c, direction, True)
    out = {"not_forbidden": not_forbidden, "budget": np.broadcast_to(in_budget, (n, len(j))),
           "feasible": feasible, "shared_direction": direction}
    out["all"] = not_forbidden & in_budget & feasible & direction
    return out


def try_bar(mu: np.ndarray, sd: np.ndarray, level: np.ndarray, rules: Rules = DEFAULT) -> np.ndarray:
    lv = level[:, None]
    return (p_better(mu, sd) >= rules.p_try) & (p_worse(mu, sd, rules.harm_delta) <= 2.0 * rules.harm_cap[lv]) \
        & (mu >= rules.g_min[lv] / 2.0)


def full_bar(mu: np.ndarray, sd: np.ndarray, level: np.ndarray, rules: Rules = DEFAULT) -> np.ndarray:
    lv = level[:, None]
    return (p_better(mu, sd) >= rules.p_advise[lv]) & (p_worse(mu, sd, rules.harm_delta) <= rules.harm_cap[lv]) \
        & (mu >= rules.g_min[lv])


def utility(mu: np.ndarray, level: np.ndarray, rules: Rules = DEFAULT) -> np.ndarray:
    return mu - rules.lam[level][:, None] * CAND_DOSE[None]


def grade(full: bool, shared: bool, level: int) -> str:
    """A first-time pick is "confident" only if it passes FULL, is on a shared slot and the level is rec or club."""
    return "confident" if full and shared and P.LEVELS[level] in ("rec", "club") else "trial"
