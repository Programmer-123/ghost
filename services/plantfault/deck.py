"""The planted-fault deck: seeded trials, the coach-facing sheet with no truth in it, and the sealed key. Owner: aryan.

A deck of n trials (params.DECK_SIZE = 200 by default) has three kinds, in shuffled order:

    single    one planted fault (the six faults in turn, so each is planted equally often)
    double    two faults at once (a distractor): the right answer is the one whose fix gains most
    control   no fault: the right answer is "none" and "no_change"

with params.CONTROL_SHARE and params.DOUBLE_SHARE of the trials controls and doubles. Each trial is a new simulated
player (their own usual swing, arm.draw_players), so a feature means something only against the normal ranges,
which the deck gives from params.REFERENCE_SWINGS fault-free swings of other players. A coach sees each trial's
measured features (with params.FEATURE_NOISE); the key holds the faults, severities, the right answer and the true
gain of every fix. The coach-facing sheet records the key's sha256, so the key cannot be changed after the deck is
handed out. The sheet never holds the seed: anyone with the seed could rebuild the key. Every number is MOCK.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from plantfault import arm, faults
from plantfault import params as P
from plantfault.io import sha256

DECIMALS = {"m": 3, "deg": 1, "ms": 1, "cm": 1, "mps": 2}
KINDS = ("single", "double", "control")


def _round(name: str, value: float) -> float:
    return round(float(value), DECIMALS[name.rsplit("_", 1)[-1]])


@dataclass(frozen=True)
class Deck:
    """A built deck: the coach-facing sheet and the sealed key, plus the key's arrays for fast scoring."""

    coach: dict[str, Any]
    key: dict[str, Any]

    @property
    def trial_ids(self) -> list[str]:
        return [t["trial_id"] for t in self.coach["trials"]]

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """(primary: index into faults.NAMES, gains: (n, len(FIXES)) pts), in the sheet's trial order."""
        return key_arrays(self.key, self.trial_ids)


def key_arrays(key: dict[str, Any], trial_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    by_id = {t["trial_id"]: t for t in key["trials"]}
    primary = np.array([faults.NAMES.index(by_id[i]["primary"]) for i in trial_ids])
    gains = np.array([[by_id[i]["gains"][f] for f in P.FIXES] for i in trial_ids], dtype=float)
    return primary, gains


def _kinds(n: int, rng: np.random.Generator) -> list[str]:
    n_ctrl, n_dbl = int(round(n * P.CONTROL_SHARE)), int(round(n * P.DOUBLE_SHARE))
    kinds = ["control"] * n_ctrl + ["double"] * n_dbl + ["single"] * (n - n_ctrl - n_dbl)
    return [kinds[i] for i in rng.permutation(n)]


def _severities(kinds: list[str], rng: np.random.Generator) -> np.ndarray:
    n_f = len(P.FAULTS)
    sev = np.zeros((len(kinds), n_f))
    singles = [i for i, k in enumerate(kinds) if k == "single"]
    order = np.concatenate([rng.permutation(n_f) for _ in range(len(singles) // n_f + 1)])[:len(singles)]
    for i, f in zip(singles, order):
        sev[i, f] = rng.uniform(*P.SEVERITY)
    for i, k in enumerate(kinds):
        if k == "double":
            for f in rng.choice(n_f, 2, replace=False):
                sev[i, f] = rng.uniform(*P.SEVERITY)
    return sev


def measured(out: dict[str, np.ndarray], target: dict[str, np.ndarray], rng: np.random.Generator
             ) -> dict[str, np.ndarray]:
    """What a coach sees: the swing's features with measuring noise, the wall point relative to the usual target."""
    clean = {k: v for k, v in out.items() if k in arm.FEATURES}
    clean["wall_height_m"] = out["wall_y_m"] - target["wall_y_m"]
    clean["wall_side_m"] = out["wall_x_m"] - target["wall_x_m"]
    n = len(out["ball_speed_mps"])
    return {k: clean[k] + P.FEATURE_NOISE[k] * rng.standard_normal(n) for k in arm.FEATURES}


def normal_ranges(seed: int) -> dict[str, dict[str, float]]:
    """Mean, sd, 5th and 95th percentile of each feature over REFERENCE_SWINGS fault-free swings (MOCK)."""
    rng = np.random.default_rng([seed, 99])
    players = arm.draw_players(rng, P.REFERENCE_SWINGS)
    heading, target = arm.usual(players)
    m = measured(arm.simulate(players, heading), target, rng)
    return {k: {"mean": _round(k, np.mean(v)), "sd": _round(k, np.std(v, ddof=1)),
                "p5": _round(k, np.percentile(v, 5)), "p95": _round(k, np.percentile(v, 95))} for k, v in m.items()}


def build(n: int = P.DECK_SIZE, seed: int = P.DECK_SEED) -> Deck:
    """The deck of n trials for this seed. The same n and seed always give the same deck and key."""
    if not 6 <= n <= 5000:
        raise P.PlantError(f"a deck needs 6 to 5000 trials, got {n}")
    rng = np.random.default_rng([seed, 0])
    kinds = _kinds(n, rng)
    sev = _severities(kinds, rng)
    players = arm.draw_players(rng, n)
    heading, target = arm.usual(players)
    out = arm.simulate(arm.plant(players, faults.as_dict(sev)), heading)
    feats = measured(out, target, rng)
    g = faults.gains(players, sev)
    order = rng.permutation(n)
    coach_trials, key_trials = [], []
    for pos, i in enumerate(order):
        tid = f"T{pos + 1:03d}"
        present = [f for j, f in enumerate(P.FAULTS) if sev[i, j] != 0.0]
        if kinds[i] == "control":
            primary = P.NO_FAULT
        elif kinds[i] == "single":
            primary = present[0]
        else:
            primary = max(present, key=lambda f: g[i, P.FIXES.index(P.FIX_FOR[f])])
        gains = {fix: round(float(g[i, k]), 4) for k, fix in enumerate(P.FIXES)}
        coach_trials.append({"trial_id": tid, "features": {k: _round(k, feats[k][i]) for k in arm.FEATURES}})
        key_trials.append({"trial_id": tid, "kind": kinds[i], "faults": {f: round(float(sev[i, P.FAULTS.index(f)]), 4)
                                                                         for f in present},
                           "primary": primary, "best_fix": max(gains, key=gains.get), "gains": gains})
    sheet_body = {"trials": coach_trials, "normal_ranges": normal_ranges(seed)}
    deck_id = sha256(sheet_body)[:12]
    key = {"deck_id": deck_id, "seed": int(seed), "n_trials": n, "label": P.MOCK, "report_only": True,
           "unit": P.SCORE_UNIT, "trials": key_trials}
    coach = {
        "deck_id": deck_id, "label": P.MOCK, "report_only": True, "n_trials": n,
        "what": "planted-fault test: simulated swings (MOCK). Name the one fault that matters, choose one fix, "
                "predict its gain in pts, and say how sure you are that the fault is right (0 to 1).",
        "faults": {f.name: f.text for f in faults.LIBRARY.values()} | {P.NO_FAULT: "no fault: the swing is fine"},
        "fixes": {f.fix: f.cue for f in faults.LIBRARY.values()} | {P.NO_CHANGE: "change nothing"},
        "score_rule": f"shot score (pts) = ball speed (m/s) - {P.MISS_PTS_PER_M:g} x distance on the front wall "
                      "from the player's usual target (m); a fix's gain is the score after it minus before it",
        "score_unit": P.SCORE_UNIT,
        "features": dict(arm.FEATURE_TEXT),
        "key_sha256": sha256(key),
        **sheet_body,
    }
    return Deck(coach=coach, key=key)


def check_key(coach: dict[str, Any], key: dict[str, Any]) -> None:
    """Refuse a key that is not the one this deck was sealed with."""
    if sha256(key) != coach.get("key_sha256"):
        raise P.PlantError("the answer key's sha256 does not match the one sealed in the deck: the key was changed "
                           "or belongs to another deck; use the key written with this deck")
    if key.get("deck_id") != coach.get("deck_id"):
        raise P.PlantError(f"the key is for deck {key.get('deck_id')}, but the deck is {coach.get('deck_id')}")


def coach_csv_rows(coach: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    header = ["trial_id", *arm.FEATURES]
    return header, [{"trial_id": t["trial_id"], **t["features"]} for t in coach["trials"]]


__all__ = ["DECIMALS", "Deck", "KINDS", "build", "check_key", "coach_csv_rows", "key_arrays", "measured",
           "normal_ranges"]
