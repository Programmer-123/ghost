"""The fault library on the simulated arm: six faults, a fix for each, and the true gain of every fix. Owner: aryan.

A fault has a severity (ASSUMED range params.SEVERITY). Planting it changes the swing (arm.plant) and so, through the
arm's kinematics and the ball's flight, the ball's speed and where it hits the front wall. A fix moves its fault's
severity back by params.FIX_STEP; on a swing without that fault it overshoots (see params.py). The true gain of a
fix is the noiseless shot score after it minus before it (pts, MOCK). Every effect size is ASSUMED.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from plantfault import arm
from plantfault import params as P


@dataclass(frozen=True)
class Fault:
    """One fault a coach may name: what it is, what it changes in the arm, and the cue that fixes it."""

    name: str
    text: str
    arm_change: str
    fix: str
    cue: str


LIBRARY: dict[str, Fault] = {f.name: f for f in (
    Fault("late_hip", "late hip rotation: the hips start turning too late", "pelvis motion starts later",
          "fix_late_hip", "start the hip turn earlier, as the racket drops"),
    Fault("short_backswing", "short backswing: too little shoulder coil", "shoulder coil and arm swing shrink",
          "fix_short_backswing", "turn the shoulders further back"),
    Fault("collapsed_elbow", "collapsed elbow: the arm stays bent through contact",
          "elbow stops short of straight; contact drops", "fix_collapsed_elbow", "extend the elbow into the ball"),
    Fault("early_wrist", "early wrist release: the racket head is thrown early", "wrist release starts early",
          "fix_early_wrist", "hold the wrist cocked until just before contact"),
    Fault("low_contact", "poor contact height: the ball is let drop too low", "contact point lower",
          "fix_low_contact", "take the ball higher, nearer knee to hip height"),
    Fault("off_balance", "off balance: the body drifts sideways through the swing",
          "sideways sway leaks hip and shoulder turn and pulls the ball off line", "fix_off_balance",
          "keep the head still and the weight over the front foot"),
)}
NAMES = P.FAULTS + (P.NO_FAULT,)  # what a coach may name, in this order everywhere


def fixed(severity: np.ndarray, fix: str) -> np.ndarray:
    """Severities (n, 6) after a fix: its fault's severity moves back by FIX_STEP (so 0 overshoots to -FIX_STEP)."""
    if fix not in P.FIXES:
        raise P.PlantError(f"unknown fix {fix!r}; the fixes are {', '.join(P.FIXES)}")
    out = np.array(severity, dtype=float, copy=True)
    if fix != P.NO_CHANGE:
        out[:, P.FAULTS.index(fix.removeprefix("fix_"))] -= P.FIX_STEP
    return out


def as_dict(severity: np.ndarray) -> dict[str, np.ndarray]:
    return {f: severity[:, i] for i, f in enumerate(P.FAULTS)}


def outcomes(player: dict[str, np.ndarray], severity: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """(noiseless swing and ball, shot score pts) of each player's swing with these severities (n, 6)."""
    heading, target = arm.usual(player)
    out = arm.simulate(arm.plant(player, as_dict(severity)), heading)
    return out, arm.shot_score(out, target)


def gains(player: dict[str, np.ndarray], severity: np.ndarray) -> np.ndarray:
    """(n, len(FIXES)) true gain of each fix, pts: noiseless score after the fix minus before (MOCK)."""
    heading, target = arm.usual(player)
    before = arm.shot_score(arm.simulate(arm.plant(player, as_dict(severity)), heading), target)
    cols = []
    for fix in P.FIXES:
        after = arm.shot_score(arm.simulate(arm.plant(player, as_dict(fixed(severity, fix))), heading), target)
        cols.append(after - before)
    return np.stack(cols, axis=1)


__all__ = ["Fault", "LIBRARY", "NAMES", "as_dict", "fixed", "gains", "outcomes"]
