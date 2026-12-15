"""The three coaches. They see only measured features of a person's demos, never the hidden habits. Owner: aryan.

    practice   (a) no cue at all: the person just carries on
    kcl        (b) the fixed hand-written list (one line per habit in the library) read to everyone, as in the
               King's College London study; five cues at once each land at list_dilution of one cue's effect
    ghost      (c) Ghost's loop: measure the demos, turn each feature into a severity (0..1) against an expert's
               reference, rank habits by predicted robot-success gain = sensitivity * severity * cue_belief, give
               ONE cue, seal a forecast of the next block's robot gain, re-measure after probe_demos and switch
               to the next-ranked cue if the targeted feature hardly moved; afterwards the forecast is scored

measure() is the only thing a coach looks at. Its features, in plain words:
    off_centre    how crooked the box ends, on average, with sign (a push to one side turns it): |mean heading| (rad)
    stops_short   how far short of the goal line the box ends, on average (m, negative means past it)
    too_fast      the box's top speed in the last 8 cm before the goal, averaged over demos (m/s)
    inconsistent  the spread, across demos, of the box's final heading (rad)
    jerky         the share of pushing steps (more than 3 cm before where that demo ended) with the pusher still
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from teachloop.demonstrators import CUE_TEXT, Demos
from teachloop.params import CoachParams, Params
from teachloop.task import success, to_local, wrap

COACHES = ("practice", "kcl", "ghost")
Z90 = 1.645


def measure(demos: Demos, params: Params) -> dict[str, float]:
    """The measured features (see the module doc) and the demos' own success rate, from trajectories alone."""
    task = params.task
    h, rp = task.half_size, task.pusher_radius
    gx = task.goal[0]
    s = demos.states
    n, T, _ = s.shape
    flat = s.reshape(-1, 5)
    q = to_local(flat[:, :2] - flat[:, 2:4], flat[:, 4]).reshape(n, T, 2)
    contact = (np.abs(q[..., 0] - (-h - rp)) < 0.006) & (np.abs(q[..., 1]) < h)
    along = gx - s[..., 2]
    speed = np.linalg.norm(demos.actions, axis=2)
    heading = wrap(demos.final_box[:, 2] - task.goal[2])
    final_along = gx - demos.final_box[:, 0]
    box_speed = np.zeros((n, T))
    box_speed[:, :-1] = np.linalg.norm(np.diff(s[..., 2:4], axis=1), axis=2) / task.dt
    started = np.cumsum(contact, axis=1) > 0
    active = started & (along > final_along[:, None] + 0.03)
    return {
        "off_centre": float(abs(heading.mean())),
        "stops_short": float(final_along.mean()),
        "too_fast": float(np.where(along < 0.08, box_speed, 0.0).max(axis=1).mean()),
        "inconsistent": float(heading.std()),
        "jerky": float((speed[active] < 0.005).mean()) if active.any() else 0.0,
        "demo_success": float(success(demos.final_box, task).mean()),
    }


def severities(features: dict[str, float], cp: CoachParams) -> dict[str, float]:
    """Each habit's measured severity, 0 (expert-like) to 1 (excess_at_one above the expert reference).
    A fast push also scatters the final headings, so the inconsistency that too_fast's severity explains is not
    counted twice: inconsistent = max(0, its own severity - too_fast's)."""
    sev = {k: float(np.clip((features[k] - ref) / excess, 0.0, 1.0)) for k, (ref, excess) in cp.scales.items()}
    if "inconsistent" in sev and "too_fast" in sev:
        sev["inconsistent"] = max(0.0, sev["inconsistent"] - sev["too_fast"])
    return sev


@dataclass(frozen=True)
class Plan:
    """What a coach says before a block: the cue (None for practice), its text, and coach (c)'s sealed forecast."""

    coach: str
    cue: str | None
    text: str | None
    ranking: tuple[tuple[str, float], ...] = ()
    forecast: float | None = None  # predicted robot success gain over the block, points
    interval: tuple[float, float] | None = None


def rank(features: dict[str, float], params: Params) -> list[tuple[str, float]]:
    """Habits by predicted robot-success gain (points) from one cue, best first; ties keep the library order."""
    cp, pop = params.coach, params.population
    sev = severities(features, cp)
    gains = [(k, cp.sensitivity * sev[k] * cp.cue_belief) for k in pop.faults]
    return sorted(gains, key=lambda kv: -kv[1])


def plan(coach: str, features: dict[str, float], params: Params) -> Plan:
    if coach == "practice":
        return Plan(coach=coach, cue=None, text=None)
    if coach == "kcl":
        return Plan(coach=coach, cue="all", text=" ".join(CUE_TEXT[k] for k in params.population.faults))
    if coach != "ghost":
        raise ValueError(f"unknown coach {coach!r}: use one of {', '.join(COACHES)}")
    ranking = rank(features, params)
    best, gain = ranking[0]
    cp = params.coach
    forecast = cp.practice_prior + gain
    return Plan(coach=coach, cue=best, text=CUE_TEXT[best], ranking=tuple(ranking), forecast=forecast,
                interval=(forecast - Z90 * cp.forecast_sd, forecast + Z90 * cp.forecast_sd))


def should_switch(cue: str, before: dict[str, float], after: dict[str, float], params: Params) -> bool:
    """Coach (c)'s per-person update: True when the cued habit's severity fell by less than switch_ratio of what
    one cue was predicted to remove."""
    cp = params.coach
    s0, s1 = severities(before, cp)[cue], severities(after, cp)[cue]
    predicted_drop = s0 * cp.cue_belief
    return predicted_drop > 0 and (s0 - s1) < cp.switch_ratio * predicted_drop


def score_forecast(forecast: float, interval: tuple[float, float], measured: float) -> dict[str, float | bool]:
    return {"error": float(measured - forecast), "abs_error": float(abs(measured - forecast)),
            "inside_interval": bool(interval[0] <= measured <= interval[1])}
