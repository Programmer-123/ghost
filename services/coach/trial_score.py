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
8. Offline trials (scripts/blind_trial.py --offline): the code's top fix is the trial's answer, logged on
   court before the retest, and the entry says how many answers the code gave. Claude's turn on the same
   baseline balls, run later with the retest balls hidden, is a "replay" line labelled REPLAYED. It is
   counted beside C1 (replayed), never in it, because it was written after the result was known.
9. Also reported beside, never instead: the predicted direction (right when the retest moved the miss the
   way the prediction said; every logged prediction says it shrinks, so this is the old target the 2 Dec
   change replaced), with a Wilson interval; the error's 95% bootstrap interval; and the scatter of
   predicted against measured change for every retested prediction.
"""

from __future__ import annotations

import json
import math
import random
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
from coach.trial_log import DECISIONS, REPLAY, STEP

ALPHA = 0.05  # a count beats chance when chance reaches it less than 5% of the time
CHANCE_SHRANK = 0.5  # with the fault kept, a cue that does nothing shrinks the miss half the time
FAULT_TRIALS = TRIALS_PER_CONDITION * len(FAULT_CONDITIONS)  # 16
TRIAL_ID = re.compile(r"^T\d{2}$")
RULES_LABEL = "RULES baseline"
CODE_OFFLINE = "code (offline)"  # coach/trial_run.py's name for an answer the code logged with no internet
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261209  # fixed, so the same log always gives the same interval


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
    decided_by: str | None = None  # "claude", "code (offline)", or None when the log has no step lines
    predicted_gain_low_cm: float | None = None
    predicted_gain_high_cm: float | None = None
    retest_gain_low_cm: float | None = None  # the 80% range the retest was to be scored against
    retest_gain_high_cm: float | None = None
    measured_gain_se_cm: float | None = None
    decision_hash: str | None = None  # the trial log's hash of the decision line, and of the retest line
    retest_hash: str | None = None
    decision_time: str | None = None
    replayed_answer: str | None = None  # REPLAYED: Claude's later turn on an offline trial ("fix", "decline", ...)
    replayed_fix: str | None = None
    replayed_named_fault: bool | None = None

    @property
    def direction_correct(self) -> bool | None:
        """The retest moved the miss the way the prediction said (None without both)."""
        if self.predicted_gain_cm is None or self.measured_gain_cm is None:
            return None
        return (self.measured_gain_cm > 0) == (self.predicted_gain_cm > 0)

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
    coached: dict[str, dict[str, Any]] = {}  # blind_trial.py's "coach" step: who answered
    replays: dict[str, dict[str, Any]] = {}
    for e in entries:
        mine = e.get("trial") in order and e.get("session") == session and (allow_mock or not e.get("mock"))
        if e.get("kind") in DECISIONS and mine:
            decisions.setdefault(str(e["trial"]), e)  # the first decision is the one scored
        elif e.get("kind") == "retest" and e.get("prediction_id"):
            retests.setdefault(str(e["prediction_id"]), e)
        elif e.get("kind") == STEP and e.get("step") == "coach" and mine:
            coached.setdefault(str(e["trial"]), e)
        elif e.get("kind") == REPLAY and mine:
            replays.setdefault(str(e["trial"]), e)
    played = {p.upper() for p in played} if played is not None else set()
    out = []
    for trial, condition in order.items():
        d = decisions.get(trial)
        fault = condition in FAULT_CONDITIONS
        c, rp = coached.get(trial) or {}, replays.get(trial)
        extra: dict[str, Any] = {"decided_by": c.get("decided_by")}
        if rp is not None:
            rp_fix = rp.get("fix") if rp.get("answer") == "prediction" else None
            extra.update(replayed_answer="fix" if rp_fix else str(rp.get("answer")), replayed_fix=rp_fix,
                         replayed_named_fault=named_fault(condition, rp_fix) if fault else None)
        if d is None:
            answer = "no answer" if (trial in played or c) else "not played"
            out.append(Trial(trial, condition, answer,
                             named_fault=False if (fault and answer == "no answer") else None, **extra))
            continue
        if d["kind"] == "decline":
            out.append(Trial(trial, condition, "decline", named_fault=False if fault else None,
                             decision_id=d.get("id"), basis=d.get("basis"), decision_hash=d.get("hash"),
                             decision_time=d.get("time"), **extra))
            continue
        r = retests.get(str(d.get("id")))
        measured = None if r is None else r.get("measured_gain_cm")
        g, rg = d.get("gain_cm") or {}, d.get("retest_gain_cm") or {}
        out.append(Trial(
            trial, condition, "fix", fix=d.get("fix"),
            named_fault=named_fault(condition, d.get("fix")) if fault else None,
            decision_id=d.get("id"), basis=d.get("basis"), predicted_gain_cm=g.get("middle"),
            naive_gain_cm=(d.get("naive") or {}).get("gain_cm"), measured_gain_cm=measured,
            miss_shrank=None if measured is None else measured > 0,
            change_made_share=None if r is None else r.get("change_made_share"),
            speed_predicted=d.get("speed_change_mps") is not None,
            predicted_gain_low_cm=g.get("low"), predicted_gain_high_cm=g.get("high"),
            retest_gain_low_cm=rg.get("low"), retest_gain_high_cm=rg.get("high"),
            measured_gain_se_cm=None if r is None else r.get("measured_gain_se_cm"),
            decision_hash=d.get("hash"), retest_hash=None if r is None else r.get("hash"),
            decision_time=d.get("time"), **extra,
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
    boot = bootstrap_mae([err(t, t.predicted_gain_cm) for t in paired], [err(t, t.naive_gain_cm) for t in paired])
    return {
        "agent_mae_bootstrap_95": None if boot is None else boot["agent_mae"],
        "bootstrap": boot,
        "unit": "cm", "what": "mean absolute error of the predicted change in miss distance",
        "trials": len(scored), "agent_mae": None if agent_all is None else round(agent_all, 1),
        "naive": NAIVE_GUESS, "paired_trials": len(paired),
        "agent_mae_paired": None if agent is None else round(agent, 1),
        "naive_mae_paired": None if naive is None else round(naive, 1),
        "agent_closer_in": sum(err(t, t.predicted_gain_cm) < err(t, t.naive_gain_cm) for t in paired),
        "beats_naive": beats, "claimed": bool(beats),
    }


def _pct(sorted_vals: list[float], q: float) -> float:
    i = q * (len(sorted_vals) - 1)
    lo, hi = math.floor(i), math.ceil(i)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (i - lo)


def bootstrap_mae(agent_errors: list[float], naive_errors: list[float] | None = None,
                  resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> dict[str, Any] | None:
    """95% percentile bootstrap intervals (trials resampled with replacement, a fixed seed) for the agent's
    mean absolute error, the naive guess's on the same trials, and agent minus naive. None under 2 trials."""
    n = len(agent_errors)
    if n < 2 or (naive_errors is not None and len(naive_errors) != n):
        return None
    rng = random.Random(seed)
    agent_m, naive_m, diff_m = [], [], []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        a = sum(agent_errors[i] for i in idx) / n
        agent_m.append(a)
        if naive_errors is not None:
            b = sum(naive_errors[i] for i in idx) / n
            naive_m.append(b)
            diff_m.append(a - b)

    def ci(vals: list[float]) -> list[float] | None:
        if not vals:
            return None
        v = sorted(vals)
        return [round(_pct(v, 0.025), 1), round(_pct(v, 0.975), 1)]

    return {"agent_mae": ci(agent_m), "naive_mae": ci(naive_m), "agent_minus_naive": ci(diff_m),
            "resamples": resamples, "seed": seed, "trials": n,
            "note": "95% percentile bootstrap over trials; agent minus naive below 0 means the agent was closer"}


def _direction(trials: list[Trial]) -> dict[str, Any]:
    scored = [t for t in trials if t.direction_correct is not None]
    right = sum(bool(t.direction_correct) for t in scored)
    return {**_count(right, len(scored), CHANCE_SHRANK), "bar": None, "met": None,
            "note": "every retested prediction: right when the miss moved the way the prediction said. Every logged "
                    "prediction says the miss shrinks, so this was C1's old target (replaced on 2 Dec 2026). It has "
                    "no bar now; reported beside the main result, never instead of it"}


def _scatter(trials: list[Trial]) -> dict[str, Any]:
    points = [{"trial": t.trial, "condition": t.condition, "fix": t.fix, "predicted_cm": t.predicted_gain_cm,
               "predicted_gain_low_cm": t.predicted_gain_low_cm, "predicted_gain_high_cm": t.predicted_gain_high_cm,
               "retest_gain_low_cm": t.retest_gain_low_cm, "retest_gain_high_cm": t.retest_gain_high_cm,
               "measured_cm": t.measured_gain_cm, "naive_cm": t.naive_gain_cm, "compliant": t.compliant}
              for t in trials if t.predicted_gain_cm is not None and t.measured_gain_cm is not None]
    return {"x": "PREDICTED change in miss (cm closer)", "y": "MEASURED change in miss (cm closer)",
            "points": points, "note": "one point per retested prediction; on the line y = x the prediction was exact"}


def _replayed(trials: list[Trial]) -> dict[str, Any]:
    rp = [t for t in trials if t.replayed_answer is not None]
    faults = [t for t in rp if t.fault]
    return {"label": "REPLAYED", "trials": len(rp),
            "named_fault": {"right": sum(bool(t.replayed_named_fault) for t in faults), "of": len(faults)},
            "declines_on_play_normally": sum(t.replayed_answer == "decline" for t in rp if not t.fault),
            "note": "Claude's turn on an offline trial's baseline balls, run after the trial with the retest balls "
                    "hidden. Written after the result was known, so it is never part of C1's count"}


def _label(trials: list[Trial]) -> str | None:
    bases = {t.basis for t in trials if t.answer in ("fix", "decline")}
    if not bases:
        return None
    if bases == {RULES_BASIS}:
        return RULES_LABEL
    return "learned" if RULES_BASIS not in bases else "mixed: RULES and learned"


def _result(named: dict[str, Any], played: int, label: str | None, by_code: int = 0) -> str:
    if played == 0:
        return "not measured yet"
    n, k, b = named["of"], named["right"], named["bar"]
    tail = f"; {played} of {TRIALS} trials played" if played < TRIALS else ""
    if by_code:
        tail += f"; {by_code} of the answers were the code's top fix, logged offline"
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
    by_code = sum(t.decided_by == CODE_OFFLINE for t in played)
    speed_why = ("the retest does not measure the change in speed yet" if any(t.speed_predicted for t in played)
                 else "RULES predicts no change in speed (audit H8)" if label == RULES_LABEL
                 else "no prediction gave a change in speed")
    return {
        "claim": "C1",
        "result": _result(named, len(played), label, by_code),
        "label": label,
        "rules": "docs/showcase/CLAIMS.md (C1) and services/coach/trial_score.py, written before any trial",
        "target": targets(),
        "trials_planned": TRIALS,
        "trials_played": len(played),
        "played_from": played_from,
        "named_fault": named,
        "miss_shrank": shrank,
        "error": _error(played),
        "predicted_direction": _direction(played),
        "scatter": _scatter(played),
        "decided_by": {"claude": sum(t.decided_by == "claude" for t in played), "code (offline)": by_code,
                       "not recorded": sum(t.decided_by is None and t.answer in ("fix", "decline") for t in played)},
        "replayed": _replayed(played),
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
            "predicted_direction": _direction(compliant),
            "note": "secondary: compliant trials are picked after the result is known",
        },
        # trials not played yet are left out, so the order of the rest stays secret
        "trials": [{**asdict(t), "compliant": t.compliant, "direction_correct": t.direction_correct} for t in played],
    }


def not_measured(why: str) -> dict[str, Any]:
    """C1's entry before there is anything to score."""
    return {"claim": "C1", "result": "not measured yet", "why": why, "label": None,
            "rules": "docs/showcase/CLAIMS.md (C1) and services/coach/trial_score.py, written before any trial",
            "target": targets(), "trials_planned": TRIALS, "trials_played": 0}


__all__ = [
    "ALPHA", "BOOTSTRAP_RESAMPLES", "BOOTSTRAP_SEED", "CHANCE_SHRANK", "CODE_OFFLINE", "FAULT_TRIALS", "RULES_LABEL",
    "TRIAL_ID", "Trial", "TrialScoreError", "bar", "binomial_tail", "bootstrap_mae", "check_order", "not_measured",
    "read_order", "summarise", "targets", "trial_records", "trial_session", "wilson",
]
