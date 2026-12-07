"""What each sensor buys: scoring the sensor replay of the blind trials, by rules written before any trial.
Owner: aryan.

Reported beside claim C1, never instead of it (docs/showcase/CLAIMS.md, C1; docs/showcase/TRIAL_RULES.md, "Beside
the main result"). sensors/replay.py decides each trial again in four worlds (the ball only; the ball and the
skeleton; the ball and the watch; all three). This module counts how often each world named the injected fault.

The rules, fixed on 3 Dec 2026:
1. The trials are C1's own: the fault trials played (late, early, open, closed), from the trial records
   trial_score.trial_records makes. Nothing here decides which trials count.
2. A world is right on a fault trial when the fix its replay logged is one of that fault's fixes in the map
   written before the trials (trial_design.named_fault, the test C1 uses). A decline, no answer, and a trial the
   replay couldn't decide (no baseline step in the trial log) are each a miss, the way C1 counts them.
3. Each world is held to C1's own bar, trial_score.bar(n) at chance 1 in 4: 8 of 16. The 95% Wilson interval is
   trial_score.wilson.
4. The main comparison, fixed before the trials: all three against the ball and the skeleton, which is what the
   watch adds to one phone. Three more are reported with it: what the skeleton adds to the ball and the watch,
   and what the skeleton and the watch each add to the ball alone.
5. Each comparison counts the same trials four ways (both right, only the richer world, only the poorer world,
   both wrong) and its p is the exact two-sided McNemar test (eyes_score.mcnemar_exact). Below 0.05 the sensor
   changed how many faults were named by more than chance on these trials. Otherwise these trials can't tell the
   two worlds apart, which doesn't show the sensor adds nothing. Four tests are reported and none is corrected
   for the others: only the main one was named in advance.
6. The honest readings, worded before the trials: if the ball alone reaches the bar, Ghost says the ball's flight
   alone named the fault. If the two worlds of the main comparison are right and wrong on the same trials, Ghost
   says the watch changed nothing in naming the fault on these trials. If neither of them named a fault at all,
   Ghost says these trials say nothing about what the watch adds.
7. C1's count, as scored on court, stands beside the four worlds and is never changed by them. The all-three
   world is the control for the other three, not a copy of the trial: how often it gave the court's answer is
   reported.

scripts/sensor_replay.py is the one script that writes this, as `sensor_replay` in results.json: only once the
trials are over, with every answer decided by committed code and saved before the script opened the secret order,
only after the order was checked against its commitment, only when `c1` holds the same count, and never from MOCK
or a dry run.
"""

from __future__ import annotations

from typing import Any

from coach.eyes_score import count, mcnemar_exact
from coach.trial_design import CHANCE_NAMED, FAULT_CONDITIONS, TRIALS, named_fault
from coach.trial_score import ALPHA, Trial, binomial_tail, summarise
from sensors.replay import CONTROL, WORLD_KEYS

KEY = "sensor_replay"  # its key in docs/showcase/results.json
LABEL = "REPLAYED"  # decided after the trials were played, like Claude's REPLAYED turns: beside C1, never in it
PLAIN = {"ball": "the ball alone", "camera": "the ball and the skeleton", "watch": "the ball and the watch",
         "both": "all three"}
assert set(PLAIN) == set(WORLD_KEYS)
# The fault families: where the ball was met, and how the racket face was tilted.
FAMILIES: dict[str, tuple[str, ...]] = {"contact": ("late", "early"), "face": ("open", "closed")}
assert sorted(c for f in FAMILIES.values() for c in f) == sorted(FAULT_CONDITIONS)
# A fix the finder reached from where the ball went, not from a number of the swing itself (coach/rules_fix.py).
FROM_THE_BALL = ("aim rule", "height rule")
# (poorer world, richer world, what the richer one adds, the main comparison)
STEPS: tuple[tuple[str, str, str, bool], ...] = (
    ("camera", "both", "the watch", True),
    ("watch", "both", "the skeleton", False),
    ("ball", "camera", "the skeleton", False),
    ("ball", "watch", "the watch", False),
)
assert sum(primary for *_, primary in STEPS) == 1 and all(a in WORLD_KEYS and b in WORLD_KEYS for a, b, *_ in STEPS)

RULE = (
    "The trials are C1's own: the fault trials played, as coach/trial_score.py counts them. Once the trials are "
    "over, the coach's own code decides each trial again on its baseline balls in four worlds: the ball only, the "
    "ball and the skeleton, the ball and the watch, and all three. In a world the hidden sensor's hit-table "
    "columns are empty in the trial's table, in the frozen baseline (built again from the same training sessions) "
    "and in the training days' tables. The answer is the code's top backed fix, as an offline court logs it, on "
    "the RULES fix finder in every world. It is right when it is one of the fault's fixes in the map written "
    "before the trials; a decline, no answer and a trial with no baseline step are each a miss. Each world is held "
    "to C1's bar, the fewest right answers that chance at 1 in 4 reaches less than 5% of the time. The main "
    "comparison, fixed before the trials, is all three against the ball and the skeleton: what the watch adds to "
    "one phone. Each comparison counts the same trials four ways, and its p is the exact two-sided McNemar test. "
    "Below 0.05 the sensor changed how many faults were named by more than chance on these trials; otherwise "
    "these trials can't tell the two worlds apart, which doesn't show the sensor adds nothing. Every answer is "
    "decided by committed code and saved before the script opens the secret order, and the first answers stand. "
    "They are decided after the trials were played, so they are reported beside C1, never in it. A world is the "
    "deciding code without a sensor's columns, not the session recorded without that sensor. If the ball alone "
    "reaches the bar, Ghost says the ball's flight alone named the fault."
)
RULES = ("docs/showcase/CLAIMS.md (C1, \"Beside C1: what each sensor buys\"), docs/showcase/TRIAL_RULES.md, "
         "services/sensors/replay.py and services/sensors/score.py, written before any trial")


class SensorScoreError(ValueError):
    """The answers and the trial records can't be scored together."""


def smallest_split(alpha: float = ALPHA) -> int:
    """The fewest trials a sensor must change, all the same way, before the exact McNemar test calls it more than
    chance."""
    return next(n for n in range(1, 64) if mcnemar_exact(n, 0) < alpha)


def limits() -> list[str]:
    """What the replay can't show, said with every result."""
    return [
        "A world is the coach's deciding code without a sensor's columns, not the session recorded without that "
        "sensor. Which sounds count as hits, every ball number and each hit's clean mark stay as they were set with "
        "all three running: the clean mark needs the swing's feature numbers, the watch's and the skeleton's "
        "alike, and it picks the drives behind the baseline. A ball number the measurement works out with a "
        "sensor's help keeps that help in every world: the launch angles (measure/launch.py) are solved from the "
        "wall point the video found, from the taped hitting spot.",
        "A hidden sensor takes its safeguards with it. The own-range cap, the near-swings check and the agreement "
        "rule work from numbers of the swing, and each runs only on the numbers a world has left: on the watch's "
        "alone in the ball-and-watch world, and not at all in the ball-only world. A check that can't run holds no "
        "fix back. So a world with fewer sensors is more permissive, and a sensor can come out as naming fewer "
        "faults because it adds a veto.",
        "Without the skeleton's numbers the code can't tell a contact fault from a shoulder fault: the two changes "
        "predict the same ball, and the tie goes to the order the rules list them in, shoulder first. So the "
        "ball-only and the ball-and-watch worlds are expected to name no late or early contact for that reason "
        "alone, which leaves them the face faults: a zero there is the code's rule order, not a finding.",
        "The deciding coach is the code on the RULES fix finder in every world. The coach on court may have been "
        "Claude, may have used a learned model and may have run with the agreement rule off, so the all-three "
        "world is the control for the other three, not a copy of the trial.",
        "It asks what each sensor adds to naming the fault. What each adds to the PREDICTED ball is C3's with-and-"
        "without number.",
        f"One player, one court and one day. A sensor has to turn the answer from wrong to right, or from right to "
        f"wrong, on at least {smallest_split()} trials, all the same way, before these trials can tell it from "
        "chance.",
    ]


def _fix(answer: dict[str, Any] | None) -> str | None:
    """The fix a world's replay logged for a trial, or None for a decline, no answer or no replay."""
    if not isinstance(answer, dict) or answer.get("answer") != "prediction":
        return None
    return None if answer.get("fix") is None else str(answer["fix"])


def _said(answer: dict[str, Any] | None) -> str:
    if _fix(answer) is not None:
        return "fix"
    return "decline" if isinstance(answer, dict) and answer.get("answer") == "decline" else "no answer"


def _families(right: dict[str, bool], faults: list[Trial]) -> dict[str, dict[str, int]]:
    return {name: {"right": sum(right[t.trial] for t in faults if t.condition in conditions),
                   "of": sum(t.condition in conditions for t in faults)}
            for name, conditions in FAMILIES.items()}


def _world(key: str, block: dict[str, Any], faults: list[Trial], normals: list[Trial]) -> dict[str, Any]:
    trials = block.get("trials") or {}
    right = {t.trial: named_fault(t.condition, _fix(trials.get(t.trial))) for t in faults}
    found: dict[str, int] = {}
    for t in faults:
        if right[t.trial]:
            how = str((trials.get(t.trial) or {}).get("found_by") or "not recorded")
            found[how] = found.get(how, 0) + 1
    named = count(sum(right.values()), len(faults), CHANCE_NAMED)
    named["by_condition"] = {c: {"right": sum(right[t.trial] for t in faults if t.condition == c),
                                 "of": sum(t.condition == c for t in faults)} for c in FAULT_CONDITIONS}
    named["by_family"] = _families(right, faults)
    named["declines"] = sum(_said(trials.get(t.trial)) == "decline" for t in faults)
    named["no_answer"] = sum(_said(trials.get(t.trial)) == "no answer" for t in faults)
    return {
        "name": block.get("name"), "what": block.get("what"), "hidden_columns": list(block.get("hidden") or []),
        "named_fault": named,
        "right_found_by": dict(sorted(found.items())),
        "right_from_the_ball": sum(n for how, n in found.items() if how in FROM_THE_BALL),
        "play_normally": {
            "of": len(normals), "declined": sum(_said(trials.get(t.trial)) == "decline" for t in normals),
            "false_alarms": [f for f in (_fix(trials.get(t.trial)) for t in normals) if f is not None],
            "no_answer": sum(_said(trials.get(t.trial)) == "no answer" for t in normals),
        },
        "_right": right,
    }


def _step(poorer: str, richer: str, adds: str, primary: bool, worlds: dict[str, dict[str, Any]],
          faults: list[Trial]) -> dict[str, Any]:
    a, b = worlds[poorer]["_right"], worlds[richer]["_right"]
    gained = sum(b[t.trial] and not a[t.trial] for t in faults)
    lost = sum(a[t.trial] and not b[t.trial] for t in faults)
    p = mcnemar_exact(gained, lost)
    return {
        "from": poorer, "to": richer, "adds": adds, "primary": primary, "of": len(faults),
        "both_right": sum(a[t.trial] and b[t.trial] for t in faults),
        "only_with": gained,  # trials named only once the sensor was added
        "only_without": lost,  # trials named only before it was added
        "both_wrong": sum(not a[t.trial] and not b[t.trial] for t in faults),
        "discordant": gained + lost, "mcnemar_p": round(p, 4), "alpha": ALPHA, "differ": p < ALPHA,
        "test": "exact two-sided McNemar: a binomial test at 1 in 2 on the trials only one of the two worlds got right",
    }


def _step_words(step: dict[str, Any]) -> str:
    adds, base, p = step["adds"], PLAIN[step["from"]], step["mcnemar_p"]
    if step["discordant"] == 0 and step["both_right"] == 0:
        return (f"With and without {adds}, on top of {base}, the code named no fault at all, so these trials say "
                f"nothing about what {adds} adds.")
    if step["discordant"] == 0:
        return (f"With and without {adds}, on top of {base}, the code was right and wrong on the same trials: on "
                f"these trials {adds} changed nothing in naming the fault.")
    if step["differ"]:
        more = "more" if step["only_with"] > step["only_without"] else "fewer"
        return (f"Adding {adds} to {base} named {more} faults, by more than chance would explain (exact McNemar "
                f"p = {p:.3f}).")
    return (f"These trials can't tell {base} from the same with {adds} (exact McNemar p = {p:.3f}), which doesn't "
            f"show {adds} adds nothing.")


def _reading(worlds: dict[str, dict[str, Any]], steps: list[dict[str, Any]], n: int) -> str:
    """The honest reading, worded from the counts alone by the rule fixed before the trials: which worlds reached
    the bar, whether the ball alone did, then the main comparison (the watch) and its mirror (the skeleton)."""
    b = worlds[CONTROL]["named_fault"]["bar"]
    if n == 0 or b is None:
        return (f"{n} fault trial{'' if n == 1 else 's'} played: too few for any count to beat chance, so no world "
                "is held to a bar.")
    met = [PLAIN[k] for k in WORLD_KEYS if worlds[k]["named_fault"]["met"]]
    out = [f"Reached the bar of {b}: {', '.join(met)}." if met else f"No world reached the bar of {b}."]
    if worlds["ball"]["named_fault"]["met"]:
        out.append("The ball's flight alone named the fault: it reached the bar with the skeleton's and the "
                   "watch's columns hidden.")
    main = next(s for s in steps if s["primary"])
    mirror = next(s for s in steps if s["to"] == main["to"] and not s["primary"])
    out += [_step_words(main), _step_words(mirror)]
    return " ".join(out)


def score(records: list[Trial], answers: dict[str, Any]) -> dict[str, Any]:
    """The sensor_replay entry from C1's trial records and the replay's answers (sensors/replay.py replay). The
    rules are in the module docstring."""
    blocks = answers.get("worlds") if isinstance(answers, dict) else None
    if not isinstance(blocks, dict) or set(blocks) != set(WORLD_KEYS):
        raise SensorScoreError(f"the answers must hold exactly the worlds {', '.join(WORLD_KEYS)}")
    c1 = summarise(records)  # C1's own summary of these records: the count on court
    played = [t for t in records if t.played]
    faults = [t for t in played if t.fault]  # C1's main result counts the fault trials played, and so does this
    normals = [t for t in played if not t.fault]
    n = len(faults)
    # An answer for a trial C1 doesn't count as played is never scored: C1's trials are the only ones counted.
    stray = sorted({trial for b in blocks.values() for trial in (b.get("trials") or {})} - {t.trial for t in played})
    worlds = {k: _world(k, blocks[k], faults, normals) for k in WORLD_KEYS}
    steps = [_step(a, b, adds, primary, worlds, faults) for a, b, adds, primary in STEPS]
    main = next(s for s in steps if s["primary"])
    named = c1["named_fault"]
    court_right = {t.trial: bool(t.named_fault) for t in faults}
    if (named["of"], named["right"]) != (n, sum(court_right.values())):  # pragma: no cover - a guard
        raise SensorScoreError("the trials scored are not the ones C1 counts")
    court = {
        "what": "the coach on court: C1's named the injected fault, as scored",
        **{k: named[k] for k in ("right", "of", "chance", "p_value", "bar", "met", "wilson_95", "declines",
                                 "no_answer")},
        "by_family": _families(court_right, faults),
        "same_as": "c1.named_fault", "label": c1["label"], "decided_by": c1["decided_by"],
    }
    control = blocks[CONTROL].get("trials") or {}
    same = sum(_said(control.get(t.trial)) == t.answer
               and _fix(control.get(t.trial)) == (t.fix if t.answer == "fix" else None) for t in played)
    got = {k: worlds[k]["named_fault"]["right"] for k in WORLD_KEYS}
    b = worlds[CONTROL]["named_fault"]["bar"]
    bar_words = "no count is rare enough to be a bar" if b is None else f"the bar for each is {b}"
    tail = f" ({c1['trials_played']} of {TRIALS} trials played)" if c1["trials_played"] < TRIALS else ""
    result = (
        f"On the same {n} fault trial{'' if n == 1 else 's'}{tail}, decided again by the code once the trials "
        f"were over, "
        f"the fault was named in {got['ball']} from the ball alone, {got['camera']} from the ball and the skeleton, "
        f"{got['watch']} from the ball and the watch, and {got['both']} from all three; {bar_words}. On court the "
        f"coach named {named['right']}. Adding the watch to the ball and the skeleton named {main['only_with']} more "
        f"and {main['only_without']} fewer (exact McNemar p = {main['mcnemar_p']:.3f}).")
    rows = []
    for t in played:
        row: dict[str, Any] = {"trial": t.trial, "condition": t.condition,
                               "court": {"answer": t.answer, "fix": t.fix, "named_fault": t.named_fault,
                                         "decided_by": t.decided_by}}
        for k in WORLD_KEYS:
            a = (blocks[k].get("trials") or {}).get(t.trial)
            row[k] = {"answer": _said(a), "fix": _fix(a), "found_by": (a or {}).get("found_by"),
                      "named_fault": worlds[k]["_right"][t.trial] if t.fault else None}
        rows.append(row)
    for w in worlds.values():
        del w["_right"]
    return {
        "claim": "Beside C1: what each sensor buys. The same blind trials decided again by the coach's code with "
                 "the skeleton's numbers, the watch's numbers, or both hidden",
        "label": LABEL,
        "result": result,
        "reading": _reading(worlds, steps, n),
        "rule": RULE, "rules": RULES,
        "fault_trials": n, "bar": b,
        "named_ball_only": got["ball"], "named_ball_and_skeleton": got["camera"],
        "named_ball_and_watch": got["watch"], "named_all_three": got[CONTROL], "named_on_court": named["right"],
        "watch_adds_mcnemar_p": main["mcnemar_p"],
        "trials_played": c1["trials_played"], "chance": CHANCE_NAMED,
        "p_at_bar": None if b is None else round(binomial_tail(b, n, CHANCE_NAMED), 4),
        "replayed": True,  # decided after the trials were played: beside C1, never in it
        "decider": answers.get("decider"),
        "on_court": court,
        "worlds": worlds,
        "comparisons": steps,
        "control_vs_court": {
            "same_answer": same, "of": len(played),
            "note": "trials where the all-three world gave the court's answer: the same fix, or a decline for a "
                    "decline, or nothing for nothing",
        },
        "baseline": answers.get("baseline"),
        "limits": limits(),
        "trials_without_baseline": [t for t in answers.get("trials_without_baseline") or []
                                    if t in {r.trial for r in played}],
        "answers_not_counted": stray,  # the replay answered them, and C1 says they were not played
        "trials": rows,
        "answers_sha256": answers.get("sha256"), "answers_decided_at": answers.get("decided_at"),
    }


def c1_view(entry: dict[str, Any]) -> dict[str, Any]:
    """The entry in the shape coach.eyes_score.c1_mismatch reads, so the same check says whether results.json's
    `c1` is the count this entry stands beside."""
    return {"session": entry.get("session"), "trials_played": entry["trials_played"],
            "instruments": {"right": entry["on_court"]["right"], "of": entry["on_court"]["of"]},
            "trials": [{"trial": r["trial"], "instruments_right": bool(r["court"]["named_fault"])}
                       for r in entry["trials"] if r["condition"] in FAULT_CONDITIONS]}


# ---- the figure -------------------------------------------------------------------------------------

LADDER_ROWS: tuple[tuple[str, str], ...] = (
    ("ball", "Ball only"), ("camera", "Ball + skeleton"), ("watch", "Ball + watch"), ("both", "All three"),
)
INK, QUIET, GRID, GROUND = "#f4f5f7", "#9aa3ad", "#333a42", "#0b0d10"
# One neutral series: orange and cyan are kept for the player and the ghost, and violet for the reference.
MARK = "#d5d9df"
UNIT_PX = 13.0  # one trial, at 16 fault trials; the three panels share it, so contact plus face is as long as all


def ladder_svg(entry: dict[str, Any]) -> str:
    """The four worlds, and the count on court under them, as three panels of bars on one scale: faults named out of
    all the fault trials played (with C1's bar as a dashed line), out of the contact faults, and out of the face
    faults. An SVG with no outside library."""
    n = int(entry.get("fault_trials") or 0)
    bar = entry.get("bar")
    court = entry["on_court"]
    rows = [(label, entry["worlds"][key]["named_fault"], False) for key, label in LADDER_ROWS]
    rows.append(("On court (C1)", {"right": court["right"], "of": court["of"], "by_family": court["by_family"]}, True))
    of = {"all": n, **{f: int(rows[0][1]["by_family"][f]["of"]) for f in FAMILIES}}
    unit = UNIT_PX * 16 / max(n, 16)  # more fault trials than 16 never happen; fewer keep the bars their size
    left, gap, row_h, row_gap, top = 150, 52, 18, 12, 118
    x0: dict[str, float] = {}
    at = float(left)
    for name in ("all", *FAMILIES):
        x0[name] = at
        at += of[name] * unit + gap
    width = max(640, int(at - gap + 44))
    dry = bool(entry.get("dry_run"))
    bottom = top + len(rows) * (row_h + row_gap) + 8  # 8: the space that sets the court's row apart
    height = bottom + 44
    title = "What each sensor buys: faults named in the blind trials"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'font-family="Helvetica, Arial, sans-serif" font-size="12" role="img" '
        f'aria-label="{title}, decided again by the code with the skeleton, the watch or both hidden">',
        f'<rect width="{width}" height="{height}" fill="{GROUND}"/>',
        f'<text x="16" y="26" fill="{INK}" font-size="15">{title}</text>',
        f'<text x="16" y="46" fill="{QUIET}">The same trials decided again by the code, once they were over, with '
        "sensors hidden. Beside C1, never in it.</text>",
    ]
    if dry:
        out.append(f'<text x="16" y="64" fill="{INK}">DRY RUN on made-up hits, not a result.</text>')
    heads = {"all": (f"All fault trials ({of['all']})", ""),
             "contact": (f"Contact faults ({of['contact']})", ", ".join(FAMILIES["contact"])),
             "face": (f"Face faults ({of['face']})", ", ".join(FAMILIES["face"]))}
    # A value sits beside its bar, sometimes on a grid line: an outline in the ground's colour keeps it readable.
    halo = f'stroke="{GROUND}" stroke-width="4" paint-order="stroke"'

    def x(name: str, v: float) -> float:
        return x0[name] + v * unit

    for name in ("all", *FAMILIES):
        m = of[name]
        out.append(f'<text x="{x0[name]:.1f}" y="{top - 30}" fill="{INK}">{heads[name][0]}</text>')
        if heads[name][1]:
            out.append(f'<text x="{x0[name]:.1f}" y="{top - 14}" fill="{QUIET}">{heads[name][1]}</text>')
        for tick in sorted({0, m // 2, m} if m % 2 == 0 else {0, m}):
            out.append(f'<line x1="{x(name, tick):.1f}" y1="{top - 6}" x2="{x(name, tick):.1f}" y2="{bottom}" '
                       f'stroke="{GRID}"/>')
            out.append(f'<text x="{x(name, tick):.1f}" y="{bottom + 16}" fill="{QUIET}" text-anchor="middle">'
                       f"{tick}</text>")
    if bar is not None and n:
        out.append(f'<line x1="{x("all", bar):.1f}" y1="{top - 6}" x2="{x("all", bar):.1f}" y2="{bottom}" '
                   f'stroke="{INK}" stroke-dasharray="4 4"/>')
        out.append(f'<text x="{x("all", bar):.1f}" y="{bottom + 34}" fill="{INK}" text-anchor="middle">'
                   f"C1's bar: {bar}</text>")
    for i, (label, named, hollow) in enumerate(rows):
        y = top + i * (row_h + row_gap) + (8 if hollow else 0)
        mid = y + row_h / 2 + 4
        out.append(f'<text x="{left - 12}" y="{mid:.1f}" fill="{INK}" text-anchor="end">{label}</text>')
        values = {"all": int(named["right"]), **{f: int(named["by_family"][f]["right"]) for f in FAMILIES}}
        for name, value in values.items():
            look = f'fill="none" stroke="{MARK}" stroke-width="1.5"' if hollow else f'fill="{MARK}"'
            if value > 0:
                out.append(f'<rect x="{x(name, 0):.1f}" y="{y}" width="{value * unit:.1f}" height="{row_h}" rx="3" '
                           f"{look}><title>{label}: {value} of {of[name]} named</title></rect>")
            out.append(f'<text x="{x(name, value) + 7:.1f}" y="{mid:.1f}" fill="{INK}" {halo}>{value}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


__all__ = ["FAMILIES", "FROM_THE_BALL", "KEY", "LABEL", "RULE", "RULES", "STEPS", "SensorScoreError", "c1_view",
           "ladder_svg", "limits", "score", "smallest_split"]
