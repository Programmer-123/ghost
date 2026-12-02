"""Scoring the blind trials for claim C1, by rules written before any trial (audit C2, H8). Owner: aryan.

The inputs:
- The secret order: which trial (T01 to T20) had which condition, made before the trials and never read
  by the agent. scripts/blind_trial.py (Prompt 12) writes it to data/processed/trials/order.json as a
  JSON object such as {"T01": "late", "T02": "normal", ...}, four of each condition.
- The trial log (coach/trial_log.py): a "prediction" line when the agent names a fix, a "decline" line
  when it searched and named none, and a "retest" line for the 5 balls after a prediction.
- The trials played: the trial blocks with balls in the trial session's hit table. A trial that was
  played but has no line in the log counts as unanswered. No trial is ever dropped.

The rules, the same as docs/showcase/CLAIMS.md (C1):
1. Main result: named the injected fault. A fault trial (late, early, open, closed) is right when its
   decision is a prediction whose fix is one of that condition's fixes in trial_design.FAULT_FIXES. A
   decline or no answer is a miss. Chance is 1 in 4, and the bar is the fewest right answers that
   chance reaches less than 5% of the time: 8 of 16, or bar(n) for however many fault trials were played.
2. A trial gets one decision: its first prediction or decline in the log. Later lines are ignored.
3. The cue's effect. The player keeps the fault on the retest and changes only what the cue says, so a
   cue that does nothing shrinks the miss half the time. "Miss shrank" counts fault trials whose 5 retest
   balls missed by less on average than the 5 before. A decline, no answer or no retest is a miss.
   Chance is 1 in 2: 12 of 16, 10 of 12.
4. Error: the mean absolute error of the predicted change in miss (cm), next to the naive guess "the miss
   returns to the usual swing's average". Both are in the prediction line, written before the retest.
   The error is claimed only when it beats the naive guess's, on the same trials.
5. Play-normally trials: a decline is right and a fix is a false alarm. Reported, not part of rule 1.
6. All trials first. Compliant trials (the retest swing moved toward the ghost in the cue's column) are
   reported second, because they are picked after the result is known.
7. Predictions made by RULES, because no learned model beat predict-the-average by Sun 6 Dec 21:30
   (audit H8), label C1 "RULES baseline". RULES predicts no change in speed, so speed is not scored.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from coach.rules_fix import RULES_BASIS
from coach.trial_design import (
    CHANCE_NAMED, CONDITIONS, FAULT_CONDITIONS, NAIVE_GUESS, TRIALS, TRIALS_PER_CONDITION, named_fault,
)
from coach.trial_log import DECISIONS

ALPHA = 0.05  # a count beats chance when chance reaches it less than 5% of the time
CHANCE_SHRANK = 0.5  # with the fault kept, a cue that does nothing shrinks the miss half the time
FAULT_TRIALS = TRIALS_PER_CONDITION * len(FAULT_CONDITIONS)  # 16
TRIAL_ID = re.compile(r"^T\d{2}$")
RULES_LABEL = "RULES baseline"


class TrialScoreError(ValueError):
    """The order or the log can't be scored."""


# ---- counting against chance ------------------------------------------------------------------------

def binomial_tail(k: int, n: int, p: float) -> float:
    """The chance of k or more successes in n tries that each succeed with chance p."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return min(1.0, sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def bar(n: int, chance: float, alpha: float = ALPHA) -> int | None:
    """The fewest successes out of n that chance reaches less than alpha of the time. None when even n
    out of n isn't enough."""
    return next((k for k in range(1, n + 1) if binomial_tail(k, n, chance) < alpha), None)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float] | None:
    """The 95% Wilson interval for k successes out of n, or None when n is 0."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def targets() -> dict[str, Any]:
    """C1's targets and the bar for any number of trials, fixed before the trials."""
    def one(chance: float, n: int) -> dict[str, Any]:
        b = bar(n, chance)
        return {"bar": b, "of": n, "chance": chance,
                "p_value_at_bar": None if b is None else round(binomial_tail(b, n, chance), 4)}

    return {
        "named_fault": one(CHANCE_NAMED, FAULT_TRIALS),
        "miss_shrank": one(CHANCE_SHRANK, FAULT_TRIALS),
        "bars_by_fault_trials_played": {
            "named_fault": {str(n): bar(n, CHANCE_NAMED) for n in range(1, FAULT_TRIALS + 1)},
            "miss_shrank": {str(n): bar(n, CHANCE_SHRANK) for n in range(1, FAULT_TRIALS + 1)},
        },
        "rule": "the bar is the fewest right answers that chance reaches less than 5% of the time",
    }


# ---- the secret order -------------------------------------------------------------------------------

def check_order(order: Any) -> dict[str, str]:
    """The order as {trial: condition}, checked against the design: ids T01 to T99, and each condition
    TRIALS_PER_CONDITION times."""
    if not isinstance(order, dict) or not order:
        raise TrialScoreError('the order must be a JSON object such as {"T01": "late", "T02": "normal"}')
    out: dict[str, str] = {}
    for trial, condition in order.items():
        t = str(trial).strip().upper()
        if not TRIAL_ID.match(t):
            raise TrialScoreError(f"{trial!r} is not a trial id like T01")
        c = str(condition).strip().lower()
        if c not in CONDITIONS:
            raise TrialScoreError(f"trial {t}: {condition!r} is not one of {', '.join(CONDITIONS)}")
        if t in out:
            raise TrialScoreError(f"trial {t} is in the order twice")
        out[t] = c
    counts = {c: sum(v == c for v in out.values()) for c in CONDITIONS}
    if len(out) != TRIALS or any(n != TRIALS_PER_CONDITION for n in counts.values()):
        raise TrialScoreError(f"the order must hold {TRIALS} trials, {TRIALS_PER_CONDITION} of each condition; "
                              f"it has {', '.join(f'{n} {c}' for c, n in counts.items())}")
    return dict(sorted(out.items()))


def read_order(path: Path) -> dict[str, str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrialScoreError(f"can't read the order {path.name}: {exc}") from None
    return check_order(data)


# ---- one record per trial ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Trial:
    trial: str
    condition: str
    answer: str  # "fix", "decline", "no answer" (played, nothing logged) or "not played"
    fix: str | None = None
    named_fault: bool | None = None  # fault trials that were played
    decision_id: str | None = None
    basis: str | None = None
    predicted_gain_cm: float | None = None
    naive_gain_cm: float | None = None
    measured_gain_cm: float | None = None
    miss_shrank: bool | None = None  # None: no retest
    change_made_share: float | None = None
    speed_predicted: bool = False

    @property
    def played(self) -> bool:
        return self.answer != "not played"

    @property
    def fault(self) -> bool:
        return self.condition in FAULT_CONDITIONS

    @property
    def compliant(self) -> bool:
        """The retest swing moved toward the ghost: the cue's column changed the way the cue asked."""
        return self.change_made_share is not None and self.change_made_share > 0


def trial_session(order: dict[str, str], entries: Iterable[dict[str, Any]], *, allow_mock: bool = False) -> str | None:
    """The one session whose lines answer the order's trials, or None when there are none yet."""
    sessions = sorted({str(e.get("session")) for e in entries
                       if e.get("kind") in DECISIONS and e.get("trial") in order and (allow_mock or not e.get("mock"))})
    if len(sessions) > 1:
        raise TrialScoreError(f"the trial log answers these trials in more than one session ({', '.join(sessions)}): "
                              "name the trial session")
    return sessions[0] if sessions else None


def trial_records(order: dict[str, str], entries: list[dict[str, Any]], *, session: str | None = None,
                  played: set[str] | None = None, allow_mock: bool = False) -> list[Trial]:
    """One record per trial in the order. played: the trials with balls in the hit table, or None to
    know only what the log shows. MOCK lines are skipped unless allow_mock."""
    order = check_order(order)
    if session is None:
        session = trial_session(order, entries, allow_mock=allow_mock)
    decisions: dict[str, dict[str, Any]] = {}
    retests: dict[str, dict[str, Any]] = {}
    for e in entries:
        if (e.get("kind") in DECISIONS and e.get("trial") in order and e.get("session") == session
                and (allow_mock or not e.get("mock"))):
            decisions.setdefault(str(e["trial"]), e)  # the first decision is the one scored
        elif e.get("kind") == "retest" and e.get("prediction_id"):
            retests.setdefault(str(e["prediction_id"]), e)
    played = {p.upper() for p in played} if played is not None else set()
    out = []
    for trial, condition in order.items():
        d = decisions.get(trial)
        fault = condition in FAULT_CONDITIONS
        if d is None:
            answer = "no answer" if trial in played else "not played"
            out.append(Trial(trial, condition, answer,
                             named_fault=False if (fault and answer == "no answer") else None))
            continue
        if d["kind"] == "decline":
            out.append(Trial(trial, condition, "decline", named_fault=False if fault else None,
                             decision_id=d.get("id"), basis=d.get("basis")))
            continue
        r = retests.get(str(d.get("id")))
        measured = None if r is None else r.get("measured_gain_cm")
        out.append(Trial(
            trial, condition, "fix", fix=d.get("fix"),
            named_fault=named_fault(condition, d.get("fix")) if fault else None,
            decision_id=d.get("id"), basis=d.get("basis"), predicted_gain_cm=(d.get("gain_cm") or {}).get("middle"),
            naive_gain_cm=(d.get("naive") or {}).get("gain_cm"), measured_gain_cm=measured,
            miss_shrank=None if measured is None else measured > 0,
            change_made_share=None if r is None else r.get("change_made_share"),
            speed_predicted=d.get("speed_change_mps") is not None,
        ))
    return out


# ---- the summary C1 reports -------------------------------------------------------------------------

def _count(right: int, n: int, chance: float) -> dict[str, Any]:
    b = bar(n, chance)
    w = wilson(right, n)
    return {"right": right, "of": n, "chance": chance,
            "p_value": None if n == 0 else round(binomial_tail(right, n, chance), 4),
            "bar": b, "met": None if (n == 0 or b is None) else right >= b,
            "wilson_95": None if w is None else [round(w[0], 3), round(w[1], 3)]}


def _error(trials: list[Trial]) -> dict[str, Any]:
    scored = [t for t in trials if t.predicted_gain_cm is not None and t.measured_gain_cm is not None]
    paired = [t for t in scored if t.naive_gain_cm is not None]

    def mae(values: list[float]) -> float | None:
        return statistics.mean(values) if values else None

    def err(t: Trial, guess: float | None) -> float:
        assert guess is not None and t.measured_gain_cm is not None
        return abs(guess - t.measured_gain_cm)

    agent_all = mae([err(t, t.predicted_gain_cm) for t in scored])
    agent = mae([err(t, t.predicted_gain_cm) for t in paired])
    naive = mae([err(t, t.naive_gain_cm) for t in paired])
    beats = None if agent is None or naive is None else agent < naive
    return {
        "unit": "cm", "what": "mean absolute error of the predicted change in miss distance",
        "trials": len(scored), "agent_mae": None if agent_all is None else round(agent_all, 1),
        "naive": NAIVE_GUESS, "paired_trials": len(paired),
        "agent_mae_paired": None if agent is None else round(agent, 1),
        "naive_mae_paired": None if naive is None else round(naive, 1),
        "agent_closer_in": sum(err(t, t.predicted_gain_cm) < err(t, t.naive_gain_cm) for t in paired),
        "beats_naive": beats, "claimed": bool(beats),
    }


def _label(trials: list[Trial]) -> str | None:
    bases = {t.basis for t in trials if t.answer in ("fix", "decline")}
    if not bases:
        return None
    if bases == {RULES_BASIS}:
        return RULES_LABEL
    return "learned" if RULES_BASIS not in bases else "mixed: RULES and learned"


def _result(named: dict[str, Any], played: int, label: str | None) -> str:
    if played == 0:
        return "not measured yet"
    n, k, b = named["of"], named["right"], named["bar"]
    tail = f"; {played} of {TRIALS} trials played" if played < TRIALS else ""
    if n == 0 or b is None:
        trials = "fault trial" if n == 1 else "fault trials"
        return f"not measured yet: {n} {trials} played, too few for any count to beat chance{tail}"
    tag = f" ({label})" if label == RULES_LABEL else ""
    words = f"named the injected fault in {k} of {n} fault trials (chance 1 in 4, p = {named['p_value']:.3f})"
    if k >= b:
        return f"met{tag}: {words}{tail}"
    return f"missed{tag}: {words}; the bar for {n} is {b}{tail}"


def summarise(trials: list[Trial], *, played_from: str = "log") -> dict[str, Any]:
    """C1's entry for results.json from the trial records (rules in the module docstring)."""
    played = [t for t in trials if t.played]
    faults = [t for t in played if t.fault]
    normals = [t for t in played if not t.fault]
    named = _count(sum(bool(t.named_fault) for t in faults), len(faults), CHANCE_NAMED)
    named["by_condition"] = {c: {"right": sum(bool(t.named_fault) for t in faults if t.condition == c),
                                 "of": sum(t.condition == c for t in faults)} for c in FAULT_CONDITIONS}
    named["declines"] = sum(t.answer == "decline" for t in faults)
    named["no_answer"] = sum(t.answer == "no answer" for t in faults)
    named["note"] = "a decline or no answer on a fault trial counts as a miss"
    shrank = _count(sum(bool(t.miss_shrank) for t in faults), len(faults), CHANCE_SHRANK)
    shrank["no_retest"] = sum(t.answer == "fix" and t.miss_shrank is None for t in faults)
    shrank["note"] = ("the fault is kept on the retest, so a cue that does nothing shrinks the miss half the time; "
                      "a decline, no answer or no retest counts as a miss")
    compliant = [t for t in faults if t.compliant]
    label = _label(played)
    speed_why = ("the retest does not measure the change in speed yet" if any(t.speed_predicted for t in played)
                 else "RULES predicts no change in speed (audit H8)" if label == RULES_LABEL
                 else "no prediction gave a change in speed")
    return {
        "claim": "C1",
        "result": _result(named, len(played), label),
        "label": label,
        "rules": "docs/showcase/CLAIMS.md (C1) and services/coach/trial_score.py, written before any trial",
        "target": targets(),
        "trials_planned": TRIALS,
        "trials_played": len(played),
        "played_from": played_from,
        "named_fault": named,
        "miss_shrank": shrank,
        "error": _error(played),
        "play_normally": {
            "of": len(normals), "declined": sum(t.answer == "decline" for t in normals),
            "false_alarms": [t.fix for t in normals if t.answer == "fix"],
            "no_answer": sum(t.answer == "no answer" for t in normals),
            "note": "declining is the right answer when the player plays normally",
        },
        "speed": {"scored": False, "why": speed_why},
        "compliant_only": {
            "trials": len(compliant),
            "miss_shrank": _count(sum(bool(t.miss_shrank) for t in compliant), len(compliant), CHANCE_SHRANK),
            "error": _error(compliant),
            "note": "secondary: compliant trials are picked after the result is known",
        },
        # trials not played yet are left out, so the order of the rest stays secret
        "trials": [{**asdict(t), "compliant": t.compliant} for t in played],
    }


def not_measured(why: str) -> dict[str, Any]:
    """C1's entry before there is anything to score."""
    return {"claim": "C1", "result": "not measured yet", "why": why, "label": None,
            "rules": "docs/showcase/CLAIMS.md (C1) and services/coach/trial_score.py, written before any trial",
            "target": targets(), "trials_planned": TRIALS, "trials_played": 0}


__all__ = [
    "ALPHA", "CHANCE_SHRANK", "FAULT_TRIALS", "RULES_LABEL", "TRIAL_ID", "Trial", "TrialScoreError", "bar",
    "binomial_tail", "check_order", "not_measured", "read_order", "summarise", "targets", "trial_records",
    "trial_session", "wilson",
]
