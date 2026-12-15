"""From a session to the report's content: every number into the ledger, every gap with its reason. Owner: aryan.

Nothing here measures or predicts. The numbers come from the hit table (MEASURED, or MOCK for the MOCK table),
from the coach's fix finder (coach.tools.CoachTools.find_smallest_fix: PREDICTED, RULES or learned, as the coach
itself would decide), from shotq's labels when the folder has them, and from the skeleton files. This module
only picks which of those numbers go on the page, takes medians, and writes down what was not measured and why.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import date
from typing import Any

from coach.hit_table import LEFT_OUT
from coach.hits import HitTable
from coach.tools import MAX_HITS_PER_CALL, STRAIGHT_MAX_WALL_X_M, CoachTools, ToolContext
from coach.trial_design import RETEST_BALLS

from report.inputs import Session, coach_turn
from report.ledger import Ledger, finite
from report import check, outcome

SCHEMA = "ghost-report-v1"
BEST_K = 5  # best and worst shots shown
FIX_MIN_HITS = 5  # the fix finder looks at no fewer hits than this
NEXT_BLOCK_DRIVES = 15  # the next session's one block: 5 as usual, then 10 with the cue
NEXT_BEFORE = 5

# (column, what it is in plain words, group, unit shown, factor from the column's unit)
MEASURES: list[tuple[str, str, str, str, float]] = [
    ("speed_launch_mps", "Ball speed off the racket", "ball", "m/s", 1.0),
    ("miss_m", "Distance from your target on the front wall", "ball", "cm", 100.0),
    ("wall_y_m", "Height the ball hit the front wall", "ball", "m", 1.0),
    ("hand_vs_front_foot_m", "Hand in front of your front foot at contact", "body", "cm", 100.0),
    ("shoulder_turn_deg", "Shoulder turn from backswing to contact", "body", "deg", 1.0),
    ("elbow_deg", "Elbow angle at contact (bigger is straighter)", "body", "deg", 1.0),
    ("hand_speed_mps", "Hand speed at contact", "body", "m/s", 1.0),
    ("forearm_roll_deg", "Forearm roll at contact (watch)", "watch", "deg", 1.0),
    ("roll_rate_dps", "Swing speed: the watch's turn rate at contact", "watch", "deg/s", 1.0),
]
# What a missing measure means in plain words, when the hits' flags give no reason.
PLAIN = {
    "speed_launch_mps": "ball speed", "miss_m": "where the ball hit the front wall", "wall_y_m": "front-wall height",
    "hand_vs_front_foot_m": "contact point against your front foot", "shoulder_turn_deg": "shoulder turn",
    "elbow_deg": "elbow angle", "hand_speed_mps": "hand speed", "forearm_roll_deg": "forearm roll (watch)",
    "roll_rate_dps": "swing speed (the watch's turn rate)",
}
# Words in a flag that explain a derived measure: miss distance and the launch need the front-wall point.
DEPENDS_ON = {"miss_m": ("wall",), "speed_launch_mps": ("wall", "launch")}
# Setup advice for the next session, by words in a reason.
ADVICE = [
    (("wall point", "corner", "wall_px"), "Put the phone where all four corners of the front wall are in view."),
    (("watch",), "Wear the watch on your racket wrist and start it before the first drive."),
    (("not seen", "pose", "body", "feet", "foot"), "Stand so your whole body, feet included, is in the frame."),
    (("bounce",), "Keep the floor up to the short line in view, so the bounce can be tracked."),
]
# The one fix in plain words: (title, cue). Rules text, never Claude; no numbers.
FIX_TEXT = {
    "turn_shoulders_more": ("Turn your shoulders further", "Show your back to the front wall before you swing."),
    "turn_shoulders_less": ("Turn your shoulders less", "Stay side-on through the ball; don't spin open."),
    "bend_elbow": ("Keep a little more bend in your elbow", "Soft elbow at contact."),
    "straighten_elbow": ("Reach the ball with a straighter arm", "Let the arm extend through the ball."),
    "close_stance": ("Close your stance", "Step across so your feet point at the side wall."),
    "firm_wrist": ("Keep a firmer wrist", "Hold the racket face steady through the ball."),
    "hold_wrist_cock": ("Hold the wrist cock longer", "Keep the racket head up until late."),
    "contact_forward": ("Meet the ball further in front", "Hit the ball level with your front foot."),
    "contact_back": ("Let the ball come back further", "Wait for the ball; let it come to you."),
    "close_face": ("Close the racket face slightly", "Roll the forearm over a touch at contact."),
    "open_face": ("Open the racket face slightly", "Keep the face open a touch through contact."),
}
# One drill per fix: Ghost's coaching text, written for the report, not measured and not from a model. The coach
# package has cues but no drills, so they live here. {n} is the next session's drives with the cue (next.after).
DRILL_SOURCE = "Ghost's coaching text, not measured"
DRILLS = {
    "turn_shoulders_more": "Drop-feed yourself from the back of the service box and play {n} straight drives, "
                           "turning until your back faces the front wall on every one.",
    "turn_shoulders_less": "Drop-feed yourself from the back of the service box and play {n} straight drives, "
                           "staying side-on until the ball has gone.",
    "bend_elbow": "Feed yourself off the side wall and play {n} straight drives, keeping a soft elbow at contact "
                  "on every one.",
    "straighten_elbow": "Drop-feed a little further from your body and play {n} straight drives, reaching the "
                        "ball with a long arm on every one.",
    "close_stance": "Put a racket on the floor along the side wall, step across towards it and play {n} straight "
                    "drives, feet pointing at the side wall on every one.",
    "firm_wrist": "Drop-feed yourself and play {n} slower straight drives, holding the racket face still through "
                  "the ball on every one.",
    "hold_wrist_cock": "Shadow the swing with the racket head up first, then play {n} straight drives, keeping "
                       "the head up until late on every one.",
    "contact_forward": "Drop the ball level with your front foot and play {n} straight drives, hitting it there "
                       "on every one.",
    "contact_back": "Drop the ball beside your back foot and play {n} straight drives, letting it come to you on "
                    "every one.",
    "close_face": "Drop-feed yourself and play {n} straight drives, rolling the forearm over a touch at contact "
                  "on every one.",
    "open_face": "Drop-feed yourself and play {n} straight drives, keeping the face open a touch through contact "
                 "on every one.",
}
# How each not-measured item reads in page 1's one line.
SHORT = {"Where the ball bounced (length and width)": "where the ball bounced", "Spin": "spin",
         "Shots left out": "drives left out", "Skeleton figure": "the skeleton",
         "Front-wall points as MEASURED": "front-wall points as MEASURED"}
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


class BuildError(ValueError):
    """Nothing to report on (no drives), or a page that fails its own number check."""


def session_date(name: str) -> str | None:
    m = re.match(r"^(?:mock-)?(?:synthetic-)?(\d{4})-(\d{2})-(\d{2})", name)
    if not m:
        return None
    try:
        d = date(int(m[1]), int(m[2]), int(m[3]))
    except ValueError:
        return None
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def drives(table: HitTable) -> list[dict[str, Any]]:
    return [r for r in table.rows if (r.get("event") or "drive") == "drive"]


def _vals(rows: list[dict[str, Any]], col: str) -> list[float]:
    return [v for v in (finite(r.get(col)) for r in rows) if v is not None]


def _flags(row: dict[str, Any]) -> list[str]:
    return [f.strip() for f in str(row.get("flags") or "").split(";") if f.strip() and f.strip() != "MOCK"]


def _reason_for(col: str, rows: list[dict[str, Any]]) -> str:
    """The reason a session left this column out on purpose (coach.hit_table.LEFT_OUT, e.g. hand speed at 60 fps)
    when those hits carry it, else the most common flag on them that names the column; else it says no flag names it."""
    left = LEFT_OUT.get(col)
    if left and any(left in _flags(r) for r in rows):
        return left
    words = col.replace("_mps", "").replace("_deg", "").replace("_m", "").split("_") + list(DEPENDS_ON.get(col, ()))
    flags = Counter(f for r in rows for f in _flags(r))
    named = [(n, f) for f, n in flags.items() if any(w in f for w in words) or "wall" in f and "wall" in col
             or "body" in f and col in ("hand_vs_front_foot_m", "shoulder_turn_deg", "elbow_deg", "hand_speed_mps")
             or "watch" in f and col == "forearm_roll_deg"]
    if named:
        return max(named)[1]
    if flags:  # no flag names this measure: say so rather than give an unrelated flag as the cause
        return f"no reason naming {PLAIN.get(col, col)} was recorded with these hits"
    return "no reason was recorded with these hits"


def _unclean_reasons(sess: Session, unclean: list[dict[str, Any]], top: int = 2) -> list[str]:
    """What actually stops drives being clean: summary.json's not_clean_because (measure.build's clean rule) when
    the folder has it. An older folder falls back to the flags of the unclean drives, leaving out the reasons a
    session left a column out on purpose (coach.hit_table.LEFT_OUT), which never stop a drive being clean."""
    because = (sess.summary or {}).get("not_clean_because") if isinstance(sess.summary, dict) else None
    if isinstance(because, list):
        keys = [str(b[0]) for b in because if isinstance(b, (list, tuple)) and b]
        if keys:
            return keys[:top]
    skip = set(LEFT_OUT.values())
    return [w for w, _ in Counter(f for r in unclean for f in _flags(r) if f not in skip).most_common(top)]


def pick_best_worst(sess: Session, clean: list[dict[str, Any]]) -> dict[str, Any]:
    """Best and worst shots: shotq's good and bad labels when the folder has them, else distance from target."""
    by_id = {str(r["hit_id"]): r for r in clean}
    lab = sess.shotq_labels
    if lab and isinstance(lab.get("shots"), list):
        shots = [s for s in lab["shots"] if str(s.get("hit_id")) in by_id and finite(s.get("score")) is not None]
        good = sorted((s for s in shots if s.get("label") == "good"), key=lambda s: -float(s["score"]))
        bad = sorted((s for s in shots if s.get("label") == "bad"), key=lambda s: float(s["score"]))
        return {"basis": "shotq", "rule": (lab.get("rule") or {}).get("rule_id"),
                "label": lab.get("label"), "counts": lab.get("counts") or {},
                "best": [by_id[str(s["hit_id"])] for s in good[:BEST_K]],
                "worst": [by_id[str(s["hit_id"])] for s in bad[:BEST_K]]}
    withmiss = sorted((r for r in clean if finite(r.get("miss_m")) is not None), key=lambda r: float(r["miss_m"]))
    if len(withmiss) < 2 * BEST_K:
        return {"basis": "none", "best": [], "worst": [],
                "why": "fewer than ten clean shots with a measured front-wall point"}
    return {"basis": "miss", "best": withmiss[:BEST_K], "worst": withmiss[-BEST_K:][::-1]}


def fix_hits(clean: list[dict[str, Any]], fix_on: str) -> tuple[list[dict[str, Any]], str]:
    straight = [r for r in clean if (finite(r.get("wall_x_m")) or 0.0) <= STRAIGHT_MAX_WALL_X_M]
    if fix_on.startswith("block:"):
        b = fix_on.split(":", 1)[1]
        rows = [r for r in straight if str(r.get("block")) == b]
        return rows[-MAX_HITS_PER_CALL:], f"block {b}"
    withmiss = sorted((r for r in straight if finite(r.get("miss_m")) is not None),
                      key=lambda r: -float(r["miss_m"]))
    if fix_on == "worst" and len(withmiss) >= 2 * FIX_MIN_HITS:
        n = min(MAX_HITS_PER_CALL, max(FIX_MIN_HITS, len(withmiss) // 2))
        return withmiss[:n], "worst"
    return straight[-MAX_HITS_PER_CALL:], "all"


def find_fix(table: HitTable, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) < FIX_MIN_HITS:
        return {"ok": False, "why": f"too few clean straight drives for the fix finder (needs {FIX_MIN_HITS})"}
    try:
        res = CoachTools(ToolContext.for_table(table)).find_smallest_fix([str(r["hit_id"]) for r in rows])
    except Exception as exc:  # the finder refuses some tables (a blind trial, cross-court shots): say why
        return {"ok": False, "why": f"the fix finder did not run: {exc}"}
    return {"ok": True, "result": res}


def build(sess: Session, player: str, fix_on: str = "worst", coach_run_path: Any = None,
          video: Any = None, practice_runs: list[Any] | None = None, hand: str | None = None,
          coverage: Any = None) -> dict[str, Any]:
    """The report's content. practice_runs (report/practice.py run_blocks, only when session.yaml has targets:)
    adds Target practice, and then the session-wide zone count and best/worst drives judge each drive against
    its own block's target. With shot types (report/shotpractice.py; coverage: targetmode.coverage's check for
    the session's camera spot) the session's count is over the blocks judged as a whole, length is judged per
    block, the header names the shots and the fix finder looks only at the straight-drive blocks."""
    t = sess.table
    L = Ledger(t.mock)
    dl, pl = L.data_label(), L.pred_label()
    src = "hit table " + (t.source if t.mock else f"of session {t.session}")
    all_drives = drives(t)
    if not all_drives:
        raise BuildError(f"session {t.session}: no drives in the hit table for player {t.player}")
    clean = [r for r in all_drives if r.get("clean")]
    shots = False
    if practice_runs is not None:
        from report import practice

        shots = practice.is_shots(practice_runs)
    unit = "shots" if shots else "drives"  # with shot types the hit table holds drops and boasts too
    L.count("shots_total", len(all_drives), f"{unit} in the hit table for this player", unit=unit)
    L.count("shots_clean", len(clean), "drives with everything the fix finder needs (clean)")
    not_measured: list[dict[str, str]] = []
    tp = None
    if practice_runs is not None:
        tp = practice.add(L, practice_runs, all_drives, t.mock, coverage=coverage,
                          bounces_given=sess.bounces is not None)
        sess.shotq_labels = tp.pop("labels")
        sess.shotq_contrast = None
        tp.pop("judged")

    # ---- what we measured: this session vs the best shots --------------------------------------------------
    bw = pick_best_worst(sess, clean)
    best, worst = bw["best"], bw["worst"]
    if best:
        L.count("best_n", len(best), "best shots " + ("by shotq's label" if bw["basis"] == "shotq"
                                                      else "by distance from target"))
    if worst:
        L.count("worst_n", len(worst), "worst shots " + ("by shotq's label" if bw["basis"] == "shotq"
                                                        else "by distance from target"))
    measured = []
    for col, what, group, unit, factor in MEASURES:
        if col == "roll_rate_dps" and _vals(clean, "hand_speed_mps"):
            continue  # the swing-speed row stands in only when hand speed is not measured (e.g. left out at 60 fps)
        vals = _vals(clean, col)
        missing = [r for r in all_drives if finite(r.get(col)) is None]
        if not vals:
            not_measured.append({"what": what, "why": _reason_for(col, missing), "column": col})
            continue
        row = {"column": col, "what": what, "group": group}
        row["all"] = f"{col}.all"
        L.add(row["all"], statistics.median(vals) * factor, unit, dl, f"median of {col} over the clean drives, {src}",
              n_shots=len(vals))
        L.count(f"{col}.all_n", len(vals), f"clean drives with {col}")
        bv = _vals(best, col)
        if bv:
            row["best"] = f"{col}.best"
            L.add(row["best"], statistics.median(bv) * factor, unit, dl, f"median of {col} over the best shots",
                  n_shots=len(bv))
            L.count(f"{col}.best_n", len(bv), f"best shots with {col}")
        wv = _vals(worst, col)
        if wv and bw["basis"] == "shotq":
            row["worst"] = f"{col}.worst"
            L.add(row["worst"], statistics.median(wv) * factor, unit, dl, f"median of {col} over the worst shots",
                  n_shots=len(wv))
            L.count(f"{col}.worst_n", len(wv), f"worst shots with {col}")
        if missing and len(missing) < len(all_drives):
            row["partial_why"] = _reason_for(col, missing)
            L.count(f"{col}.missing_n", len(missing), f"drives without {col}")
        measured.append(row)

    if tp is not None:
        for row in measured:
            if row["column"] == "miss_m":
                row["what"] = "Distance from session.yaml's one target: (not each block's)"
    # ---- the outcome: how many drives hit the target zone, and where the misses went -----------------------------
    if shots and tp is not None:
        from report import shotpractice

        result = shotpractice.session_outcome(L, tp, t.mock)
    else:
        result = outcome.add_session(L, sess.shotq_labels, sess.bounces, t.mock)

    # ---- the one fix ------------------------------------------------------------------------------------------
    straight = set(tp["straight_blocks"]) if shots and tp is not None else None
    rows, fix_basis = fix_hits(clean if straight is None else [r for r in clean if str(r.get("block")) in straight],
                               fix_on)
    L.count("fix_hits_n", len(rows), "drives the fix finder looked at")
    found = find_fix(t, rows)
    fix: dict[str, Any] = {"on": fix_basis}
    if found["ok"]:
        res = found["result"]
        fix["finder"] = res.get("basis")
        rec = res.get("recommended")
        cand = None if rec is None else res["candidates"][rec["rank"] - 1]
        if cand:
            fid = cand["fix"]
            title, cue = FIX_TEXT.get(fid, (fid.replace("_", " "), ""))
            fix.update(fix=fid, title=title, cue=cue, column=cand["changes"], why=cand["why_suggested"],
                       column_words=PLAIN.get(cand["changes"], cand["changes"]), drill=DRILLS.get(fid),
                       drill_source=DRILL_SOURCE)
            size = cand["size"]
            L.add("fix.size", size["value"], size["unit"], pl, f"fix finder ({res.get('basis')}): the change to make",
                  direction=size.get("direction"))
            fix["size_direction"] = size.get("direction") or ""
            g = cand["gain"]
            for k in ("middle", "low", "high"):
                L.add(f"fix.gain_{k}", g[k]["value"], "cm", pl,
                      f"fix finder ({res.get('basis')}): how much closer to the target, {k} of its range",
                      direction=g[k].get("direction"))
            L.count("fix.gain_hits", g.get("hits_used") or 0, "drives the predicted gain rests on")
            det = cand["retest"]["detectable"]
            L.add("fix.detectable", det["value"], "cm", dl if det["label"] in ("MEASURED", "MOCK") else
                  ("ASSUMED (MOCK)" if t.mock else "ASSUMED"),
                  "the smallest gain a retest can tell from the noise of the balls")
            L.count("fix.balls_after", cand["retest"]["balls_after"], "balls hit after the cue", unit="balls")
            fix["model"] = cand.get("model")
        else:
            fix["none_why"] = ("No change is backed: none has a predicted gain bigger than a five-ball retest "
                               "could tell from the noise of the balls, on a swing near ones you have played.")
        fix["not_checked"] = {k.replace("_", " "): v for k, v in (res.get("not_checked") or {}).items()}
    else:
        fix["none_why"] = found["why"]

    # ---- best vs worst ----------------------------------------------------------------------------------------
    contrast = None
    if bw["basis"] == "shotq":
        con = sess.shotq_contrast or {}
        status = con.get("status") if tp is None else "run block by block, in Target practice"
        contrast = {"rule": bw.get("rule"), "label": bw.get("label"), "status": status,
                    "multiple": con.get("multiple_comparisons")}
        for k in ("good", "bad", "uncertain", "unlabelled"):
            if k in bw["counts"]:
                L.count(f"shotq.{k}", int(bw["counts"][k]), f"drives shotq labelled {k}")
        sep = [m["measure"] for m in con.get("measures", []) if m.get("verdict") == "separates"]
        contrast["separates"] = sep

    # ---- skeleton -------------------------------------------------------------------------------------------
    size_entry = L.get("fix.size")
    skeleton = skeleton_inputs(sess, clean, best, fix, None if size_entry is None else float(size_entry["value"]))
    if skeleton.get("why"):
        not_measured.append({"what": "Skeleton figure", "why": skeleton["why"], "column": ""})
    stills = None
    if video:
        from report.frames import contact_stills

        stills = contact_stills(video, {"typical": typical_row(clean, skeleton),
                                        "best": best[0] if best else None})

    # ---- what else was not measured ---------------------------------------------------------------------------
    if not result["length"]["ok"] and not shots:
        not_measured.append({"what": "Where the ball bounced (length and width)",
                             "why": result["length"]["why"], "column": ""})
    lab = sess.shotq_labels
    if lab:
        wl = Counter(str((s.get("outcome") or {}).get("wall_label")) for s in lab.get("shots", []))
        if wl.get("PREDICTED"):
            maps = (lab.get("labels_how") or {}).get("wall_maps") or {}
            how = "; ".join(f"spot {k}: {v.get('how')}" for k, v in maps.items()) or "the wall map is not hand-clicked"
            not_measured.append({"what": "Front-wall points as MEASURED",
                                 "why": f"shotq counts them as PREDICTED ({how})", "column": ""})
    unclean = [r for r in all_drives if not r.get("clean")]
    if unclean:
        L.count("unclean_n", len(unclean), "drives left out of the medians (not clean)")
        not_measured.append({"what": "Shots left out", "count_key": "unclean_n", "column": "",
                             "why": "; ".join(_unclean_reasons(sess, unclean)) or "not clean: a number the fix "
                             "finder needs is missing, and no reason was recorded"})
    if fix.get("not_checked"):
        names = list(fix["not_checked"])
        not_measured.append({"what": "Fault checks not run: " + ", ".join(names),
                             "why": "each reads a number the hit table does not hold at contact (details in "
                                    "report.json)", "column": ""})
    not_measured.append({"what": "Spin", "why": "Ghost does not measure spin", "column": ""})

    # ---- next session -----------------------------------------------------------------------------------------
    L.count("next.drives", NEXT_BLOCK_DRIVES, "drives in the next session's block")
    L.count("next.before", NEXT_BEFORE, "drives played as usual first")
    L.count("next.after", NEXT_BLOCK_DRIVES - NEXT_BEFORE, "drives played with the cue")
    L.add("next.cue_n", NEXT_BLOCK_DRIVES - NEXT_BEFORE, "n", "COUNT", "drives in the drill: the block's drives "
          "with the cue")
    L.count("next.retest", RETEST_BALLS, "balls a retest needs, at least", unit="balls")
    advice = []
    for words, line in ADVICE:
        if any(any(w in (n["why"] + " " + n["what"]).lower() for w in words) for n in not_measured
               if not n["what"].startswith(("Fault checks", "Spin", "Front-wall points as"))):
            advice.append(line)

    # ---- the saved coach turn -------------------------------------------------------------------------------
    coach = None
    if coach_run_path:
        from pathlib import Path
        turn, why = coach_turn(Path(coach_run_path), t.session)
        if turn is None:
            coach = {"used": False, "why": why}
        else:
            kept, dropped = check.keep_sourced(turn["text"], L.as_json())
            cue_ok = bool(turn.get("cue")) and not check.unsourced(str(turn["cue"]), L.as_json(), is_html=False)
            coach = {"used": True, "sentences": kept[:4], "dropped": dropped + max(0, len(kept) - 4),
                     "cue": turn["cue"] if cue_ok else None, "live_api": turn["live_api"], "run_id": turn["run_id"]}
            if coach["dropped"]:
                L.count("coach.dropped", coach["dropped"], "coach sentences left out (numbers not in this report, "
                                                           "or past the first four)", unit="shots")

    return {
        "schema": SCHEMA, "title": "Ghost session report", "player": player, "session": t.session,
        "date": session_date(t.session), "mock": t.mock, "data_label": dl,
        "sport": "Squash", "stroke": _stroke(tp) if shots else "Forehand straight drive",
        "hit_table": t.source if t.mock else t.session,
        "geometry_label": t.geometry_label, "best_worst": {"basis": bw["basis"], "rule": bw.get("rule"),
                                                           "why": bw.get("why")},
        "measured": measured, "fix": fix, "contrast": contrast, "skeleton": skeleton,
        "not_measured": [dict(n, short="some fault checks" if n["what"].startswith("Fault checks") else
                              SHORT.get(n["what"], n["what"][:1].lower() + n["what"][1:]))
                         for n in not_measured[:9]],
        "advice": advice[:3], "coach": coach, "notes": sess.notes, "outcome": result, "stills": stills,
        "numbers": L.as_json(), **({"practice": tp, "hand": hand or "right"} if tp is not None else {}),
    }


def _stroke(tp: dict[str, Any] | None) -> str:
    """The header's stroke with shot types: the shots of the session's blocks, in play order."""
    names = list(dict.fromkeys(b["shot_words"] for b in (tp or {}).get("blocks", []) if b.get("shot")))
    if not names:
        return "Forehand shots"
    return "Shots: " + (", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0])


def typical_row(clean: list[dict[str, Any]], skeleton: dict[str, Any]) -> dict[str, Any] | None:
    """The typical drive: the skeleton's typical shot when drawn, else the clean drive of median distance."""
    by_id = {str(r["hit_id"]): r for r in clean}
    tid = (skeleton.get("typical") or {}).get("hit_id")
    if tid in by_id:
        return by_id[tid]
    withmiss = sorted((r for r in clean if finite(r.get("miss_m")) is not None), key=lambda r: float(r["miss_m"]))
    return withmiss[len(withmiss) // 2] if withmiss else None


def skeleton_inputs(sess: Session, clean: list[dict[str, Any]], best: list[dict[str, Any]],
                    fix: dict[str, Any], amount: float | None) -> dict[str, Any]:
    """The swings to draw: a typical shot (median distance from target), the best shot, and the ghost."""
    from physics.ghost import apply_fix

    withmiss = sorted((r for r in clean if finite(r.get("miss_m")) is not None), key=lambda r: float(r["miss_m"]))
    pool = withmiss or clean
    if not pool:
        return {"why": "no clean drive to draw"}
    mid = len(pool) // 2
    order = sorted(range(len(pool)), key=lambda i: (abs(i - mid), i))
    typical, tswing = None, None
    best_ids = {str(r["hit_id"]) for r in best[:1]}
    for i in order:
        if str(pool[i]["hit_id"]) in best_ids:
            continue
        s = sess.swing_for(pool[i])
        if s is not None:
            typical, tswing = pool[i], s
            break
    if tswing is None:
        return {"why": "no skeleton file for these drives (measure.build writes swings/<hit>.json when pose runs)"}
    out: dict[str, Any] = {"label": sess.skeleton_label, "typical": {"hit_id": str(typical["hit_id"]),
                                                                    "swing": tswing}}
    if best:
        bs = sess.swing_for(best[0])
        if bs is not None:
            out["best"] = {"hit_id": str(best[0]["hit_id"]), "swing": bs}
    if fix.get("fix") and amount is not None:
        try:
            out["ghost"] = {"swing": apply_fix(tswing, fix["fix"], amount), "fix": fix["fix"]}
        except Exception as exc:  # an edit the swing can't take (a guessed joint, no turn to change)
            out["ghost_why"] = f"the ghost could not be drawn on this swing: {exc}"
    return out
