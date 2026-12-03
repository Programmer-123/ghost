"""Eyes against instruments: C1's fault trials scored twice, by rules written before any trial. Owner: aryan.

A control for "code measures, Claude decides", reported beside claim C1 and never instead of it
(docs/showcase/CLAIMS.md, C1; docs/showcase/TRIAL_RULES.md, "Beside the main result").

- The instruments: the coach in the blind trials, which works from numbers the code measured. C1 scores it on
  "named the injected fault" (coach/trial_score.py).
- The eyes: Claude in scripts/vision_eval.py, shown only the contact sheets of each trial's baseline hits: no
  numbers, no hit table, nothing the coach said. It names the instruction the trial gave.

The rules, fixed on 3 Dec 2026:
1. The trials are C1's own: the fault trials played (late, early, open, closed), from the trial records
   trial_score.trial_records makes. Nothing here decides which trials count or whether the coach was right:
   trial_score.summarise gives the coach's count, and each record's named_fault its right or wrong.
2. The eyes are right on a fault trial when the answer vision_eval logged for it is that trial's own condition.
   "Play normally", a refusal, a cut-off or unreadable reply and a trial with no contact sheet are each a miss,
   the way a decline is a miss for the coach.
3. The bar is C1's own, trial_score.bar(n) at chance 1 in 4: 8 of 16. The eyes pick from five answers, so a
   guess spread evenly over the five is right 1 time in 5 on a fault trial, and a guess that never says "play
   normally" is right 1 time in 4. No blind guess does better, so 1 in 4 is the harder bar for the eyes, and
   it is the one used: the eyes get the same bar as the coach, never an easier one. The chance of guessing at
   least as well is reported at both.
4. The 95% Wilson interval is trial_score.wilson, the one C1 uses.
5. The paired comparison counts the same trials four ways: both right, only the instruments right, only the
   eyes right, both wrong. Its p is the exact two-sided McNemar test: a binomial test at 1 in 2 on the trials
   only one of them got right, and 1 when there are none. Below 0.05 the two differ by more than chance on these
   trials. Otherwise these trials can't tell them apart, which doesn't show they are equal.
6. The honest reading: if the eyes reach the bar too, Ghost says the eyes alone named the fault.

scripts/vision_eval.py is the one script that writes this, as `eyes_vs_instruments` in results.json: only when
every trial is finished and every vision answer was logged before the secret order was read, only after the
order was checked against its commitment, and never from MOCK or a dry run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from coach.trial_design import CHANCE_NAMED, CONDITIONS, FAULT_CONDITIONS
from coach.trial_score import ALPHA, Trial, bar, binomial_tail, summarise, wilson

KEY = "eyes_vs_instruments"  # its key in docs/showcase/results.json
CHANCE_EVEN_GUESS = 1 / len(CONDITIONS)  # a guess spread evenly over the five answers: 1 in 5
CHANCE_DISCORDANT = 0.5  # McNemar: when the two are equally good, a trial only one got right is either's, 1 in 2
PLAY_NORMALLY = "normal"

RULE = (
    "The trials are C1's own: the fault trials played (late, early, open, closed), as coach/trial_score.py counts "
    "them. The instruments are the coach, which works from numbers the code measured: right on a fault trial when "
    "C1 scores it as naming the injected fault, so a decline or no answer is a miss. The eyes are Claude in "
    "scripts/vision_eval.py, shown the trial's contact sheets and no numbers: right when the answer logged for that "
    'trial is the trial\'s own condition, so "play normally", a refusal and no answer are each a miss. Both are '
    "held to C1's bar, the fewest right answers that chance at 1 in 4 reaches less than 5% of the time. The eyes "
    "pick from five answers: a guess spread evenly over the five is right 1 time in 5 on a fault trial, and a guess "
    'that never says "play normally" 1 time in 4, which no blind guess beats. The bar uses 1 in 4, the harder of '
    "the two for the eyes, and the chance of guessing at least as well is given at both. The paired table counts "
    "the same trials four ways, and its p is the exact two-sided McNemar test: a binomial test at 1 in 2 on the "
    "trials only one of them got right. Below 0.05 the two differ by more than chance on these trials; otherwise "
    "these trials can't tell them apart, which doesn't show they are equal. Reported beside C1, never instead of "
    "it. If the eyes reach the bar too, Ghost says the eyes alone named the fault."
)
RULES = ("docs/showcase/CLAIMS.md (C1, \"Beside C1: eyes against instruments\"), docs/showcase/TRIAL_RULES.md and "
         "services/coach/eyes_score.py, written before any trial")


class EyesScoreError(ValueError):
    """The two can't be compared: the vision answers and the trial records don't cover the same trials."""


@dataclass(frozen=True)
class Pair:
    """One fault trial, scored twice."""
    trial: str
    condition: str
    instruments_answer: str  # the coach's: "fix", "decline" or "no answer" (trial_score.Trial.answer)
    instruments_fix: str | None
    instruments_right: bool  # C1's named_fault for this trial
    eyes_said: str | None  # the instruction vision_eval logged, or None for no answer
    eyes_status: str | None  # vision_eval's status: "answered", "refused", "cut off", "unreadable", "no sheets"
    eyes_right: bool


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """The exact two-sided McNemar p for paired right-or-wrong answers: the chance that a split at least this
    uneven comes from two equally good answerers, a binomial test at 1 in 2 on the pairs only one got right."""
    if only_first < 0 or only_second < 0:
        raise ValueError("a count can't be negative")
    n = only_first + only_second
    if n == 0:
        return 1.0  # they never disagreed, so nothing separates them
    return min(1.0, 2 * binomial_tail(max(only_first, only_second), n, CHANCE_DISCORDANT))


def count(right: int, n: int, chance: float) -> dict[str, Any]:
    """Right out of n against chance, in the shape of trial_score's own count (a test checks they agree)."""
    b = bar(n, chance)
    w = wilson(right, n)
    return {"right": right, "of": n, "chance": chance,
            "p_value": None if n == 0 else round(binomial_tail(right, n, chance), 4),
            "bar": b, "met": None if (n == 0 or b is None) else right >= b,
            "wilson_95": None if w is None else [round(w[0], 3), round(w[1], 3)]}


def pairs(records: list[Trial], vision_trials: list[dict[str, Any]]) -> list[Pair]:
    """Each fault trial played, with the coach's answer as C1 scores it and the eyes' answer as vision_eval scored
    it. vision_trials: the `trials` rows of the vision_eval entry. Raises EyesScoreError when a fault trial has no
    vision row, or the two were scored against different orders."""
    rows: dict[str, dict[str, Any]] = {}
    for row in vision_trials:
        rows.setdefault(str(row.get("trial")), row)
    out = []
    for t in records:
        if not (t.played and t.fault):  # C1's main result counts the fault trials played, and so does this
            continue
        row = rows.get(t.trial)
        if row is None:
            raise EyesScoreError(f"trial {t.trial} has no vision answer line, so nothing is compared")
        if row.get("given") != t.condition:
            raise EyesScoreError(f"trial {t.trial} was scored against two different orders: the trial records say "
                                 f"{t.condition} and the vision eval says {row.get('given')}")
        said = row.get("said") if row.get("said") in CONDITIONS else None
        if bool(row.get("right")) != (said == t.condition):
            raise EyesScoreError(f"trial {t.trial}: the vision eval's own row says right is {row.get('right')!r} "
                                 f"for the answer {said!r} on a {t.condition} trial")
        out.append(Pair(t.trial, t.condition, t.answer, t.fix, bool(t.named_fault), said,
                        None if row.get("status") is None else str(row.get("status")), said == t.condition))
    return out


def _share(p: float) -> str:
    return "less than 0.1%" if p < 0.001 else f"{p:.1%}"


def _reading(instruments: dict[str, Any], eyes: dict[str, Any], paired: dict[str, Any]) -> str:
    """The honest reading, worded from the counts alone by the rule fixed before the trials."""
    n, b = eyes["of"], eyes["bar"]
    if n == 0 or b is None:
        return (f"{n} fault trial{'' if n == 1 else 's'} played: too few for any count to beat chance, so neither "
                "is held to a bar.")
    i_met, e_met = bool(instruments["met"]), bool(eyes["met"])
    if e_met and i_met:
        first = (f"Both reached the bar of {b}. The eyes alone named the fault: on these trials the contact sheets "
                 "were enough to name it, without the measured numbers.")
    elif e_met:
        first = (f"The eyes alone named the fault: they reached the bar of {b} from the contact sheets, and the "
                 "instruments did not.")
    elif i_met:
        first = (f"The instruments reached the bar of {b} and the eyes alone did not: the contact sheets were not "
                 "enough to name the fault.")
    else:
        first = f"Neither reached the bar of {b}."
    p, only_i, only_e = paired["mcnemar_p"], paired["only_instruments_right"], paired["only_eyes_right"]
    if paired["discordant"] == 0:
        second = "They were right and wrong on the same trials, so nothing separates them."
    elif paired["differ"]:
        better = "instruments" if only_i > only_e else "eyes"
        second = (f"On the same trials the {better} named more faults, by more than chance would explain (exact "
                  f"McNemar p = {p:.3f}).")
    else:
        second = (f"The paired test can't tell them apart on {n} trials (exact McNemar p = {p:.3f}), which doesn't "
                  "show they are equal.")
    return f"{first} {second}"


def compare(records: list[Trial], vision_trials: list[dict[str, Any]], *, mock: bool = False) -> dict[str, Any]:
    """The eyes_vs_instruments entry from C1's trial records and the vision eval's scored trials (the rules are in
    the module docstring). mock: the trial log or the vision answers are MOCK, so the entry says so."""
    c1 = summarise(records)  # C1's own summary of these records: its count is the instruments' count
    both = pairs(records, vision_trials)
    n = len(both)
    named = c1["named_fault"]
    if (named["of"], named["right"]) != (n, sum(p.instruments_right for p in both)):  # pragma: no cover - a guard
        raise EyesScoreError("the trials compared are not the ones C1 counts")
    instruments = {
        "what": "the coach, from measured numbers: C1's named the injected fault",
        **{k: named[k] for k in ("right", "of", "chance", "p_value", "bar", "met", "wilson_95", "declines",
                                 "no_answer")},
        "same_as": "c1.named_fault", "label": c1["label"], "decided_by": c1["decided_by"],
    }
    right = sum(p.eyes_right for p in both)
    even = count(right, n, CHANCE_EVEN_GUESS)
    eyes = {
        "what": "Claude, from contact sheets only: the vision eval's answer is the trial's own condition",
        **count(right, n, CHANCE_NAMED),
        "said_play_normally": sum(p.eyes_said == PLAY_NORMALLY for p in both),
        "no_answer": sum(p.eyes_said is None for p in both),
        "even_guess": {"chance": even["chance"], "p_value": even["p_value"], "bar": even["bar"],
                       "note": "a guess spread evenly over the five answers; not the bar the eyes are held to"},
        "note": 'the bar and p_value are at 1 in 4, the best a blind guess can do: never saying "play normally"',
    }
    only_i = sum(p.instruments_right and not p.eyes_right for p in both)
    only_e = sum(p.eyes_right and not p.instruments_right for p in both)
    p_value = mcnemar_exact(only_i, only_e)
    paired = {
        "of": n,
        "both_right": sum(p.instruments_right and p.eyes_right for p in both),
        "only_instruments_right": only_i,
        "only_eyes_right": only_e,
        "both_wrong": sum(not p.instruments_right and not p.eyes_right for p in both),
        "discordant": only_i + only_e,
        "mcnemar_p": round(p_value, 4), "alpha": ALPHA, "differ": p_value < ALPHA,
        "test": "exact two-sided McNemar: a binomial test at 1 in 2 on the trials only one of them got right",
    }
    b = eyes["bar"]
    bar_words = "no count is rare enough to be a bar" if b is None else f"the bar for both is {b}"
    guess = ("" if n == 0 else
             f" Guessing does at least as well as the eyes {_share(eyes['p_value'])} of the time at 1 in 4, and "
             f"{_share(even['p_value'])} at 1 in 5.")
    result = (("MOCK: " if mock else "")
              + f"On the same {n} fault trial{'' if n == 1 else 's'}, the instruments (the coach, from measured "
              f"numbers) named the fault in {instruments['right']} and the eyes (Claude, from contact sheets only) "
              f"in {right}; {bar_words}.{guess} Both right {paired['both_right']}, only the instruments {only_i}, "
              f"only the eyes {only_e}, both wrong {paired['both_wrong']} (exact McNemar p = {p_value:.3f}).")
    return {
        "claim": "Beside C1: eyes against instruments. The same fault trials scored twice: the coach from measured "
                 "numbers, and Claude from contact sheets alone",
        "label": "MOCK" if mock else "MEASURED",
        "result": result,
        "reading": _reading(instruments, eyes, paired),
        "rule": RULE, "rules": RULES,
        "trials_played": c1["trials_played"], "fault_trials": n,
        "instruments": instruments, "eyes": eyes, "paired": paired,
        "by_condition": {c: {"of": sum(p.condition == c for p in both),
                             "instruments_right": sum(p.instruments_right for p in both if p.condition == c),
                             "eyes_right": sum(p.eyes_right for p in both if p.condition == c)}
                         for c in FAULT_CONDITIONS},
        "trials": [asdict(p) for p in both],
    }


def c1_mismatch(c1: Any, entry: dict[str, Any]) -> str | None:
    """Why results.json's `c1` is not the count this entry stands beside, or None when it is: the same session,
    every trial played, the same named-the-fault count and the same right or wrong on every fault trial. The
    comparison is written only then, so the page never shows two different counts for the coach."""
    named = c1.get("named_fault") if isinstance(c1, dict) else None
    if not isinstance(named, dict):
        return "results.json has no scored c1 yet"
    if c1.get("dry_run"):
        return "c1 in results.json is a dry run"
    if c1.get("session") != entry.get("session"):
        return f"c1 in results.json is session {c1.get('session')}, not {entry.get('session')}"
    got = (c1.get("trials_played"), named.get("right"), named.get("of"))
    want = (entry["trials_played"], entry["instruments"]["right"], entry["instruments"]["of"])
    if got != want:
        return (f"c1 in results.json has {got[1]} of {got[2]} fault trials named with {got[0]} trials played, and "
                f"the trial log now gives {want[1]} of {want[2]} with {want[0]}")
    theirs = {str(t.get("trial")): t.get("named_fault") for t in c1.get("trials") or []
              if isinstance(t, dict) and t.get("condition") in FAULT_CONDITIONS}
    mine = {t["trial"]: t["instruments_right"] for t in entry["trials"]}
    if theirs != mine:
        return "c1 in results.json scores a fault trial differently from the trial log now"
    return None


__all__ = ["CHANCE_EVEN_GUESS", "EyesScoreError", "KEY", "Pair", "RULE", "RULES", "c1_mismatch", "compare", "count",
           "mcnemar_exact", "pairs"]
