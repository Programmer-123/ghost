"""Is the data ready for the blind trials? A read-only check, run right after the data day is measured and again
on the trial morning.

Run from services/, with the environment active:

    python ../scripts/trial_ready.py 2026-12-08-data1                        # one data session
    python ../scripts/trial_ready.py 2026-12-08-data1 2026-12-08-data2       # two: the last is the held-out test day
    python ../scripts/trial_ready.py 2026-12-08-data1 --trial 2026-12-09-trial            # and the trial-day checks
    python ../scripts/trial_ready.py 2026-12-08-data1 --trial 2026-12-09-trial --offline  # a court with no internet
    python ../scripts/trial_ready.py 2026-12-08-data1 --json                 # the same, as JSON

It answers, in order:

1. Each data session: its drives and clean drives, block by block, and why the rest aren't clean. A drive is clean
   only when all twelve of its numbers were measured (measure/build.py `is_clean`), so one missing sensor makes
   every drive unclean. Each missing group gets one plain line on what to change.
2. The baseline the trials will freeze (coach/baseline.py `build`, run in memory on these sessions): how many
   drives, whether the Normal blocks give the usual swing for the two columns the faults move (where the hand
   meets the ball, for late and early contact, and forearm roll, for an open or closed face), and whether the
   miss spread is measured or ASSUMED. The usual swing needs blocks whose names start with "normal".
3. IN-SAMPLE: the offline court's own decision (coach/trial_run.py `CodeAgent`, the code's top backed fix,
   through the same tools and fix finder as on court) on every five drives in a row of each block named for a
   condition (late, early, open, closed, normal). The baseline was built from these drives, so this says the
   chain from the measured numbers to a named fix works. It is not a trial result and never counts for C1.
4. With --trial: the trial runner's own preflight (coach/trial_run.py `preflight`): the secret order, the trial
   log, the frozen baseline, the API key.

It only reads data/. It never writes a file there, never logs a prediction to the real trial log, never opens
the secret order and never calls Claude: step 3's predictions go to a temporary folder that is deleted after.

Exit code 0: nothing blocks the trials (risks are still listed). 1: something does (listed under BLOCKERS).
2: a session can't be read.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from coach.analysis import HELDOUT_FILE, AnalysisError, read_heldout  # noqa: E402
from coach.baseline import (  # noqa: E402
    ASSUMED_MISS_SD_M, BASELINES_DIR, MIN_NORMAL_HITS, Baseline, BaselineError, is_normal_block,
)
from coach.baseline import build as build_baseline  # noqa: E402
from coach.baseline import load as load_baseline  # noqa: E402
from coach.hit_table import FEATURE_COLUMNS, OUTCOME_COLUMNS  # noqa: E402
from coach.hits import PROCESSED_SESSIONS, HitTable, HitTableError, load_table  # noqa: E402
from coach.tools import ToolContext  # noqa: E402
from coach.trial_design import BASELINE_BALLS, CONDITIONS, named_fault  # noqa: E402

CHECKED = FEATURE_COLUMNS + OUTCOME_COLUMNS  # the twelve numbers a clean drive needs
DOUBT = ("possible feed", "not swinging")  # measure/build.py DOUBT_REASONS: a drive with one is never clean
# The two columns the trial's faults move, and the faults each one shows (coach/rules_fix.py DEVIATION_FIXES).
FAULT_COLUMNS = {"hand_vs_front_foot_m": ("late", "early"), "forearm_roll_deg": ("open", "closed")}
BODY_COLS = ("elbow_deg", "shoulder_turn_deg", "stance_deg", "hand_vs_front_foot_m", "hand_speed_mps",
             "contact_height_m")
WATCH_COLS = ("forearm_roll_deg", "roll_rate_dps", "heading_change_deg")
WALL_COLS = ("wall_x_m", "wall_y_m")
SPEED_COLS = ("speed_launch_mps",)
ADVICE = (  # (columns, what to change), in the order they are shown
    (BODY_COLS, ("the phone didn't see the body at contact: keep the whole body, both feet and the floor in frame, "
                 "in good light")),
    (WATCH_COLS, ("the watch numbers are missing: the watch must record through every block, and forearm roll needs "
                  "the calibration pose (forearm level, palm down, held 2 s) at the start and end of each block")),
    (WALL_COLS, ("no front-wall point: put `wall_points: auto` in session.yaml before measuring (or mark the points "
                 "by hand), with the front wall in view")),
    (SPEED_COLS, "no ball speed: the phone must hear both the hit and the ball on the front wall"),
)
NAMED_BAR = 0.5  # C1's own bar (8 of 16): a condition named in fewer than half its windows is a risk


def finite(v: Any) -> bool:
    try:
        return v is not None and not isinstance(v, bool) and float(v) == float(v) and abs(float(v)) != float("inf")
    except (TypeError, ValueError):
        return False


def condition_of(block: str) -> str | None:
    """The condition a training block was hit with, from its name ("late", "Late-2", "open face"), or None."""
    if is_normal_block(block):
        return "normal"
    m = re.search(r"\b(late|early|open|closed)\b", block.replace("_", " ").replace("-", " "), re.IGNORECASE)
    return m.group(1).lower() if m else None


def flags_of(row: dict[str, Any]) -> list[str]:
    return [f.split(":", 1)[0].strip() for f in str(row.get("flags") or "").split(";") if f.strip()]


def drives_of(table: HitTable) -> list[dict[str, Any]]:
    return [r for r in table.rows if r.get("event", "drive") == "drive"]


# ---- 1. the sessions ------------------------------------------------------------------------------------------

def session_report(table: HitTable) -> dict[str, Any]:
    drives = drives_of(table)
    blocks: dict[str, dict[str, Any]] = {}
    for r in drives:
        b = blocks.setdefault(str(r.get("block")), {"drives": 0, "clean": 0, "condition": None})
        b["drives"] += 1
        b["clean"] += int(r.get("clean") is True)
        b["condition"] = condition_of(str(r.get("block")))
    missing = {c: sum(not finite(r.get(c)) for r in drives) for c in CHECKED}
    unclean = [r for r in drives if r.get("clean") is not True]
    other = {
        "failed source": sum(any(r.get(c) == "failed" for c in ("src_contact", "src_wall_time", "src_wall_point"))
                             for r in drives),
        "side wall first": sum(r.get("side_wall_first") is True for r in drives),
        "possible feed or not swinging": sum(any(f in DOUBT for f in flags_of(r)) for r in drives),
    }
    advice = []
    for cols, line in ADVICE:
        worst = max(missing[c] for c in cols)
        if drives and worst:
            advice.append({"columns": [c for c in cols if missing[c]], "missing_in": worst, "of": len(drives),
                           "advice": line})
    return {
        "session": table.session, "label": "MOCK" if table.mock else "MEASURED", "player": table.player,
        "hits": len(table.rows), "drives": len(drives), "clean": sum(r.get("clean") is True for r in drives),
        "blocks": blocks, "missing": {c: k for c, k in missing.items() if k}, "other": {k: v for k, v in other.items() if v},
        "top_reasons": Counter(f for r in unclean for f in flags_of(r)).most_common(6), "advice": advice,
    }


# ---- 2. the baseline -------------------------------------------------------------------------------------------

def baseline_report(tables: list[HitTable], baselines_dir: Path) -> tuple[dict[str, Any], Baseline | None]:
    rows = [r for t in tables for r in t.rows]
    player = tables[0].player
    out: dict[str, Any] = {"player": player, "sessions": [t.session for t in tables]}
    try:
        b = build_baseline(rows, player=player, sessions=out["sessions"], mock=any(t.mock for t in tables))
    except BaselineError as exc:
        out["error"] = str(exc)
        return out, None
    normal_drives = [r for r in rows if r.get("clean") is True and r.get("event", "drive") == "drive"
                     and is_normal_block(r.get("block"))]
    out.update({
        "drives": b.drives, "normal_drives": len(normal_drives),
        "usual": {c: (None if c not in b.normal else {"median": round(b.normal[c]["median"], 4),
                                                      "sd": round(b.normal[c]["sd"], 4),
                                                      "hits": int(b.normal[c]["hits"])})
                  for c in FAULT_COLUMNS},
        "own_ranges": len(b.own_ranges),
        "miss_sd_m": None if b.miss_sd_m is None else round(b.miss_sd_m, 4), "miss_blocks": b.miss_blocks,
        "miss_label": "MEASURED" if b.miss_sd_m is not None else f"ASSUMED ({ASSUMED_MISS_SD_M:.2f} m)",
        "normal_miss_m": None if b.normal_miss_m is None else round(b.normal_miss_m, 4),
    })
    saved = None
    try:
        saved = load_baseline(player, baselines_dir)
    except BaselineError as exc:
        out["saved"] = {"problem": str(exc)}
    if saved is not None:
        out["saved"] = {"sessions": list(saved.sessions), "drives": saved.drives, "built": saved.built,
                        "matches": sorted(saved.sessions) == sorted(out["sessions"]) and saved.drives == b.drives}
    elif "saved" not in out:
        out["saved"] = None
    return out, b


# ---- 3. in-sample: the offline court's decision on each window of five --------------------------------------

def in_sample(table: HitTable, baseline: Baseline, sessions_dir: Path) -> dict[str, Any]:
    from coach.trial_run import CodeAgent  # noqa: PLC0415 - heavy, and only this step needs it
    from model.agent import fix_finder_basis  # noqa: PLC0415

    by_block: dict[str, list[dict[str, Any]]] = {}
    for r in drives_of(table):
        by_block.setdefault(str(r.get("block")), []).append(r)
    windows = []
    with tempfile.TemporaryDirectory(prefix="trial-ready-") as tmp:
        scratch = Path(tmp)
        for block, rows in by_block.items():
            condition = condition_of(block)
            if condition is None:
                continue
            for i in range(0, len(rows) - BASELINE_BALLS + 1, BASELINE_BALLS):
                ids = [str(r["hit_id"]) for r in rows[i:i + BASELINE_BALLS]]
                ctx = ToolContext(table=table, trials_dir=scratch / "trials", players_dir=scratch / "players",
                                  baselines_dir=scratch / "baselines", baseline=baseline, blind=False,
                                  height_lock=None, vision=False, analysis=False, sessions_dir=sessions_dir)
                out = CodeAgent().decide(ctx, block, ids)
                right = None if condition == "normal" else named_fault(condition, out.fix)
                windows.append({"block": block, "condition": condition, "hits": ids, "answer": out.answer,
                                "fix": out.fix, "named": right, "why": out.why})
    per: dict[str, dict[str, int]] = {}
    for w in windows:
        p = per.setdefault(w["condition"], {"windows": 0, "named": 0, "declined": 0, "no_answer": 0})
        p["windows"] += 1
        p["named"] += int(bool(w["named"]))
        p["declined"] += int(w["answer"] == "decline")
        p["no_answer"] += int(w["answer"] == "no answer")
    return {"label": "IN-SAMPLE", "session": table.session, "fix_finder": fix_finder_basis(table),
            "by_condition": {c: per[c] for c in CONDITIONS if c in per}, "windows": windows}


# ---- the verdict -----------------------------------------------------------------------------------------------

def verdict(sessions: list[dict[str, Any]], base: dict[str, Any], sample: dict[str, Any] | None,
            preflight: list[str] | None, heldout: dict[str, Any] | None) -> dict[str, list[str]]:
    blockers, risks = [], []
    for s in sessions:
        if s["label"] == "MOCK":
            blockers.append(f"{s['session']} is the MOCK table, not a measured session")
        if s["drives"] and not s["clean"]:
            blockers.append(f"{s['session']}: none of its {s['drives']} drives is clean (see what to change above)")
    if "error" in base:
        blockers.append(f"the baseline can't be built: {base['error']}")
    else:
        if base["normal_drives"] < MIN_NORMAL_HITS:
            risks.append(f"only {base['normal_drives']} clean drives in blocks named normal...: the usual swing needs "
                         f"{MIN_NORMAL_HITS}, so the coach can't see a fault as a change from your usual swing. Name "
                         "the Normal blocks 'normal' and 'normal-2' in GhostCapture")
        for col, faults in FAULT_COLUMNS.items():
            if base["usual"].get(col) is None and base["normal_drives"] >= MIN_NORMAL_HITS:
                risks.append(f"no usual {col} (fewer than {MIN_NORMAL_HITS} Normal drives measured it): "
                             f"{' and '.join(faults)} faults can't be seen as a change from the usual swing")
        if base["miss_sd_m"] is None:
            risks.append(f"the miss spread is {base['miss_label']}: no block has 3 clean drives with a wall point")
        saved = base.get("saved")
        if saved is None:
            risks.append("no frozen baseline yet: run `python -m coach.baseline " + " ".join(base["sessions"]) + "`")
        elif "problem" in saved:
            blockers.append(f"the frozen baseline can't be read: {saved['problem']}")
        elif not saved["matches"]:
            risks.append(f"the frozen baseline was built from {', '.join(saved['sessions'])} ({saved['drives']} drives), "
                         f"not from these sessions now ({base['drives']} drives): build it again with "
                         "`python -m coach.baseline " + " ".join(base["sessions"]) + "`")
    if sample is not None:
        for cond, p in sample["by_condition"].items():
            if cond == "normal":
                if p["windows"] and p["declined"] < p["windows"] / 2:
                    risks.append(f"IN-SAMPLE: the code offered a fix on {p['windows'] - p['declined']} of "
                                 f"{p['windows']} Normal windows (a control should mostly decline)")
            elif p["named"] < NAMED_BAR * p["windows"]:
                risks.append(f"IN-SAMPLE: {cond} named in only {p['named']} of {p['windows']} windows")
        if not any(c in sample["by_condition"] for c in ("late", "early", "open", "closed")):
            risks.append("no block is named for a fault (late, early, open, closed), so the chain to a named fix "
                         "couldn't be checked")
    if heldout is not None and not heldout["held_out"]:
        risks.append(f"{heldout['test']} is not held out from Claude's own statistics tool ({heldout['basis']}): run "
                     f"`python -m coach.analysis heldout {heldout['test']}` before any coaching on it")
    if heldout is not None and heldout["training_held_out"]:
        risks.append(f"the training day {', '.join(heldout['training_held_out'])} is held out too, so Claude's own "
                     f"statistics tool sees none of it: run `python -m coach.analysis heldout {heldout['test']}`")
    for p in preflight or []:
        blockers.append(f"trial preflight: {p}")
    return {"blockers": blockers, "risks": risks}


def heldout_report(sessions: list[str], path: Path) -> dict[str, Any] | None:
    """With two or more data sessions, the last is the held-out test day: is it kept from coach/analysis.py?"""
    if len(sessions) < 2:
        return None
    test = sessions[-1]
    try:
        held = read_heldout(path)
    except AnalysisError as exc:
        return {"test": test, "held_out": False, "basis": str(exc), "training_held_out": []}
    return {"test": test, "held_out": held.holds(test), "basis": held.source,
            "training_held_out": [s for s in sessions[:-1] if held.holds(s)]}


# ---- printing ---------------------------------------------------------------------------------------------------

def _cm(v: float | None) -> str:
    return "-" if v is None else f"{100 * v:.0f} cm"


def format_report(rep: dict[str, Any]) -> str:
    out: list[str] = []
    for s in rep["sessions"]:
        out.append(f"{s['session']} ({s['label']}, {s['player']}): {s['hits']} hits, {s['drives']} drives, "
                   f"{s['clean']} clean")
        for name, b in s["blocks"].items():
            cond = f" [{b['condition']}]" if b["condition"] else ""
            out.append(f"  {name}{cond}: {b['clean']} of {b['drives']} clean")
        if s["missing"]:
            out.append("  missing in drives: " + ", ".join(f"{c} {k}" for c, k in s["missing"].items()))
        if s["other"]:
            out.append("  also: " + ", ".join(f"{k} {v}" for k, v in s["other"].items()))
        if s["top_reasons"]:
            out.append("  top reasons: " + "; ".join(f"{k} ({n})" for k, n in s["top_reasons"]))
        for a in s["advice"]:
            out.append(f"  TO CHANGE ({a['missing_in']} of {a['of']} drives): {a['advice']}")
    b = rep["baseline"]
    out.append("")
    if "error" in b:
        out.append(f"Baseline: CAN'T BUILD: {b['error']}")
    else:
        out.append(f"Baseline from {', '.join(b['sessions'])}: {b['drives']} clean drives, {b['normal_drives']} in "
                   f"Normal blocks, {b['own_ranges']} own ranges")
        for col, u in b["usual"].items():
            out.append(f"  usual {col}: " + ("none" if u is None else
                                             f"median {u['median']}, spread {u['sd']} over {u['hits']} drives"))
        out.append(f"  miss spread: {b['miss_label']}" + (f" {_cm(b['miss_sd_m'])} over {b['miss_blocks']} blocks"
                                                          if b["miss_sd_m"] is not None else "")
                   + f"; usual miss {_cm(b['normal_miss_m'])}")
        saved = b.get("saved")
        out.append("  frozen baseline: " + ("none yet" if saved is None else saved.get("problem") or
                                            (f"{', '.join(saved['sessions'])}, {saved['drives']} drives, built "
                                             f"{saved['built'][:16]}" + ("" if saved["matches"] else " (DIFFERENT)"))))
    smp = rep.get("in_sample")
    if smp is not None:
        out.append("")
        out.append(f"IN-SAMPLE check on {smp['session']} (fix finder: {smp['fix_finder']}). Not a trial result:")
        for cond, p in smp["by_condition"].items():
            tail = (f"declined {p['declined']} of {p['windows']}" if cond == "normal"
                    else f"named {p['named']} of {p['windows']}, declined {p['declined']}")
            out.append(f"  {cond}: {tail}" + (f", no answer {p['no_answer']}" if p["no_answer"] else ""))
        misses = [w for w in smp["windows"] if w["named"] is False][:4]
        for w in misses:
            out.append(f"    e.g. {w['block']} {w['hits'][0]}..: {w['answer']} {w['fix'] or ''} {w['why'] or ''}".rstrip())
    if rep.get("preflight") is not None:
        out.append("")
        out.append(f"Trial preflight for {rep['trial']}: " + ("ready" if not rep["preflight"] else
                                                              f"{len(rep['preflight'])} problem(s)"))
    v = rep["verdict"]
    out.append("")
    for x in v["blockers"]:
        out.append(f"BLOCKER: {x}")
    for x in v["risks"]:
        out.append(f"RISK: {x}")
    out.append("NOT READY" if v["blockers"] else ("READY, with the risks above" if v["risks"] else "READY"))
    return "\n".join(out)


def run(sessions: list[str], *, trial: str | None = None, offline: bool = False,
        sessions_dir: Path = PROCESSED_SESSIONS, baselines_dir: Path = BASELINES_DIR,
        heldout_path: Path = HELDOUT_FILE, check_sample: bool = True) -> dict[str, Any]:
    tables = [load_table(s, sessions_dir=sessions_dir) for s in sessions]
    players = {t.player for t in tables}
    if len(players) > 1:
        raise HitTableError(f"the sessions are different players' ({', '.join(sorted(players))})")
    srep = [session_report(t) for t in tables]
    base, b = baseline_report(tables, baselines_dir)
    sample = in_sample(tables[0], b, sessions_dir) if (check_sample and b is not None and not tables[0].mock) else None
    pre = None
    if trial is not None:
        from coach.trial_run import TrialPaths, preflight  # noqa: PLC0415

        pre = preflight(TrialPaths(), trial, offline=offline)
    held = heldout_report(sessions, heldout_path)
    rep = {"sessions": srep, "baseline": base, "in_sample": sample, "trial": trial, "preflight": pre,
           "heldout": held}
    rep["verdict"] = verdict(srep, base, sample, pre, held)
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Is the data ready for the blind trials? Reads only.")
    ap.add_argument("sessions", nargs="+", help="data session folders under data/processed/sessions, training day "
                                                "first; with two, the last is the held-out test day")
    ap.add_argument("--trial", help="the trial session (e.g. 2026-12-09-trial): also run the trial runner's preflight")
    ap.add_argument("--offline", action="store_true", help="with --trial: no API key needed")
    ap.add_argument("--no-sample", action="store_true", help="skip the in-sample check")
    ap.add_argument("--sessions-dir", type=Path, default=PROCESSED_SESSIONS)
    ap.add_argument("--baselines-dir", type=Path, default=BASELINES_DIR)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        rep = run(args.sessions, trial=args.trial, offline=args.offline, sessions_dir=args.sessions_dir,
                  baselines_dir=args.baselines_dir, check_sample=not args.no_sample)
    except HitTableError as exc:
        print(f"trial_ready.py: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(rep, indent=2, default=str) if args.json else format_report(rep))
    return 1 if rep["verdict"]["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
