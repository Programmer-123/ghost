"""Scripted coaches: reference lines for the scorer, from no skill to perfect. Owner: aryan.

    random         names a fault (or none) at random, picks its fix, guesses a gain in RANDOM_GAIN_PTS
    base_rate      always names the deck's most common primary fault and predicts its fix's mean gain; it reads the
                   key's base rates, so it is a reference line, not a coach
    rules          reads the features only: each fault's signature in sd from the normal ranges, the largest wins,
                   "none" below RULES_Z; it predicts RULES_PTS_PER_Z pts per sd
    oracle         reads the key: the primary fault, the best fix and its exact gain (the upper bound)
    noisy_oracle   skill k from 0 to 1: with chance k it gives the oracle's fault and fix, otherwise a random fault
                   and that fault's fix; its gain is the true gain of its fix plus N(0, (1 - k) NOISY_PRED_SD_PTS);
                   its confidence is k

Each coach is a pure function of the deck arrays and a seed, returning (named, fix, predicted, confidence) arrays,
so the power study can run thousands of coaches at once. Every number a scripted coach gives is MOCK.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from plantfault import faults
from plantfault import params as P
from plantfault.answers import Answer, Sheet

Arrays = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
FIX_OF_NAME = np.array([P.FIXES.index(P.FIX_FOR[f]) for f in faults.NAMES])
# fault -> (feature, sign): a positive signature means the feature moved the way the fault moves it
SIGNATURE: dict[str, tuple[tuple[str, float], ...]] = {
    "late_hip": (("pelvis_peak_ms", 1.0), ("hip_shoulder_gap_ms", -1.0)),
    "short_backswing": (("backswing_deg", -1.0),),
    "collapsed_elbow": (("elbow_at_contact_deg", -1.0),),
    "early_wrist": (("wrist_peak_ms", -1.0), ("wrist_lag_deg", -1.0)),
    "low_contact": (("contact_height_m", -1.0), ("wall_height_m", -1.0)),
    "off_balance": (("sway_cm", 1.0),),
}


def random_coach(primary: np.ndarray, gains: np.ndarray, seed: int, shape: tuple[int, ...] = ()) -> Arrays:
    rng = np.random.default_rng([seed, 1])
    size = shape + primary.shape
    named = rng.integers(0, len(faults.NAMES), size)
    return named, FIX_OF_NAME[named], rng.uniform(*P.RANDOM_GAIN_PTS, size), np.full(size, 1 / len(faults.NAMES))


def base_rate_coach(primary: np.ndarray, gains: np.ndarray) -> Arrays:
    common = int(np.bincount(primary, minlength=len(faults.NAMES)).argmax())
    fix = FIX_OF_NAME[common]
    n = len(primary)
    rate = float(np.mean(primary == common))
    return np.full(n, common), np.full(n, fix), np.full(n, float(gains[:, fix].mean())), np.full(n, rate)


def signatures(coach_deck: dict[str, Any]) -> np.ndarray:
    """(n, 6) each fault's signature in sd from the deck's normal ranges, from the coach-facing features only."""
    nr = coach_deck["normal_ranges"]
    out = np.zeros((len(coach_deck["trials"]), len(P.FAULTS)))
    for i, t in enumerate(coach_deck["trials"]):
        for j, f in enumerate(P.FAULTS):
            z = [sign * (t["features"][k] - nr[k]["mean"]) / nr[k]["sd"] for k, sign in SIGNATURE[f]]
            out[i, j] = float(np.mean(z))
    return out


def rules_coach(coach_deck: dict[str, Any]) -> Arrays:
    z = signatures(coach_deck)
    top = z.argmax(axis=1)
    zmax = z.max(axis=1)
    named = np.where(zmax >= P.RULES_Z, top, faults.NAMES.index(P.NO_FAULT))
    pred = np.where(zmax >= P.RULES_Z, P.RULES_PTS_PER_Z * zmax, 0.0)
    conf = 1.0 / (1.0 + np.exp(-(zmax - P.RULES_Z)))
    return named, FIX_OF_NAME[named], pred, np.where(zmax >= P.RULES_Z, conf, 1.0 - conf)


def oracle_coach(primary: np.ndarray, gains: np.ndarray) -> Arrays:
    fix = gains.argmax(axis=1)
    return primary.copy(), fix, gains.max(axis=1), np.ones(len(primary))


def noisy_oracle(primary: np.ndarray, gains: np.ndarray, skill: float, seed: int,
                 shape: tuple[int, ...] = ()) -> Arrays:
    """Skill k: the oracle with chance k, a random fault (and its fix) otherwise. shape adds leading batch axes."""
    if not 0.0 <= skill <= 1.0:
        raise P.PlantError(f"skill must be from 0 to 1, got {skill}")
    rng = np.random.default_rng([seed, 2])
    size = shape + primary.shape
    knows = rng.random(size) < skill
    guess = rng.integers(0, len(faults.NAMES), size)
    named = np.where(knows, primary, guess)
    fix = np.where(knows, gains.argmax(axis=-1), FIX_OF_NAME[guess])
    chosen = np.take_along_axis(np.broadcast_to(gains, size + gains.shape[-1:]), fix[..., None], -1)[..., 0]
    pred = chosen + (1.0 - skill) * P.NOISY_PRED_SD_PTS * rng.standard_normal(size)
    return named, fix, pred, np.full(size, skill)


def to_sheet(coach: str, run: str, deck_id: str, trial_ids: list[str], arrays: Arrays) -> Sheet:
    named, fix, pred, conf = arrays
    return Sheet(coach=coach, run=run, deck_id=deck_id,
                 answers=tuple(Answer(t, faults.NAMES[int(a)], P.FIXES[int(b)], round(float(c), 3), P.SCORE_UNIT,
                                      round(float(d), 3)) for t, a, b, c, d in zip(trial_ids, named, fix, pred, conf)))


def coaches(coach_deck: dict[str, Any], primary: np.ndarray, gains: np.ndarray
            ) -> dict[str, Callable[[int], Arrays]]:
    """name -> (seed -> answers) for every scripted coach on one deck."""
    out: dict[str, Callable[[int], Arrays]] = {
        "random": lambda s: random_coach(primary, gains, s),
        "base_rate": lambda s: base_rate_coach(primary, gains),
        "rules": lambda s: rules_coach(coach_deck),
        "oracle": lambda s: oracle_coach(primary, gains),
    }
    for k in (0.2, 0.4, 0.6, 0.8):
        out[f"noisy_{k:.1f}"] = lambda s, k=k: noisy_oracle(primary, gains, k, s)
    return out


__all__ = ["Arrays", "FIX_OF_NAME", "SIGNATURE", "base_rate_coach", "coaches", "noisy_oracle", "oracle_coach",
           "random_coach", "rules_coach", "signatures", "to_sheet"]
