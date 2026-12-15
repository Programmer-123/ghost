"""Command line: python -m fixpolicy pick | experiment | experiment-score. Owner: aryan.

    python -m fixpolicy pick <processed session> [--level recreational|club|advanced] [--also <session> ...]
        [--out <folder>]
    python -m fixpolicy experiment --goal pace|margin|timing|depth <processed session> [<session> ...]
        [--tweak N] [--seed 0] [--feasible <feasible report.json>] [--out <folder>]
    python -m fixpolicy experiment-score --plan <plan.json> <processed session> [--earlier <score.json>]
        [--by-order] [--out <folder>]

A session is "mock" (the coach's MOCK hit table), a MOCK hit-table .json, or a processed session folder with
hits.parquet. Each command prints its decision in plain words and writes one JSON file (fixpolicy.json,
experiment_plan.json or experiment_score.json) into --out, by default
data/processed/frontier/fixpolicy/<first session>/ (git-ignored). Exit 0 written, 2 bad input. Report only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from coach.hits import REPO_ROOT

from fixpolicy import data, experiment, policy, rules, stats

OWN_DIR = REPO_ROOT / "data" / "processed" / "frontier" / "fixpolicy"


def fmt(v: float | None, unit: str) -> str:
    if v is None or not math.isfinite(v):
        return "n/a"
    places = {"m": 2, "deg": 1, "m/s": 1, "deg/s": 0, "cm": 1}.get(unit, 2)
    return f"{v:.{places}f} {unit}".rstrip()


def gate_words(c: dict[str, Any]) -> str:
    n = c["n_better"] + c["n_worse"]
    m = c["drives_needed"]
    about = f"more than {2 * stats.MAX_NEEDED}" if c["per_group_needed"] >= stats.MAX_NEEDED else f"about {m}"
    return f"enough ({n} drives, {about} needed)" if c["enough"] else f"not enough shots yet: {n} of {about} drives"


def _cand_line(c: dict[str, Any], dl: str) -> str:
    m = rules.BY_KEY[c["key"]]
    form = " spread" if m.form == rules.SPREAD else ""
    head = f"  - {m.key.replace('_', ' ')} ({m.column}{form}): {c['status']}"
    bits = []
    if m.kind == rules.SHARED and c.get("broken_value") is not None:
        bits.append(f"{c['broken_stat']} {fmt(c['broken_value'], m.unit)} ({dl}), clearly broken "
                    f"{c['broken_if']} {fmt(c['threshold'], m.unit)} (ASSUMED)")
    if c.get("compared") and c.get("ok"):
        bits.append(f"d = {c['d']:+.2f} (95% {c['d_low']:+.2f} to {c['d_high']:+.2f}, {dl}), p = {c['p']:.3f}")
        bits.append(gate_words(c))
    return head + ("; " + "; ".join(bits) if bits else "")


def plain_pick(res: dict[str, Any], sessions: list[data.SessionData]) -> str:
    mock = sessions[0].mock
    dl = "MOCK" if mock else "MEASURED"
    pl = "PREDICTED (MOCK)" if mock else "PREDICTED"
    lines = [f"Ghost fix policy (report only) for {sessions[0].player}, "
             f"{'session' if len(sessions) == 1 else 'sessions'} {', '.join(s.name for s in sessions)}. "
             f"Data: {dl}.",
             f"{res['n_drives']} clean drives with a front-wall point (MOCK data)." if mock else
             f"{res['n_drives']} clean drives with a front-wall point.",
             "Each block of each session is split by distance from your target into a better and a worse half."]
    lv = res["level"]
    lines.append(f"Level: {lv['treated']} ({lv['why']}).")
    cands = {c["key"]: c for c in res["candidates"]}
    dec = res["decision"]
    if dec["kind"] == "fix":
        c = cands[dec["fix"]]
        m = rules.BY_KEY[c["key"]]
        lines.append(f"Your one fix: {c['words'][:1].upper()}{c['words'][1:]} ({m.kind}; {dec['why']}).")
        if m.form == rules.LEVEL:
            lines.append(f"  Your better drives: {fmt(c['better_median_raw'], m.unit)}; all your drives: "
                         f"{fmt(c['all_median_raw'], m.unit)} (medians, {dl}).")
        lines.append(f"  If your typical drive moved to your better half: about {fmt(c['pred_gain'], 'cm')} closer "
                     f"to your target ({pl}: from how your own drives vary, not a tested change).")
        lines.append(f"  Gate: {gate_words(c)}.")
    elif dec["kind"] == "advanced":
        lines.append("No automatic technical fix: at an advanced level Ghost does not prescribe technique.")
        if dec["allowed"]:
            lines.append("  Your data do show a lead: " + ", ".join(cands[k]["words"] for k in dec["allowed"]) +
                         ". Test it as an experiment rather than take it as a fix.")
        lines.append("  Next: python -m fixpolicy experiment --goal pace|margin|timing|depth <session>. Tactics "
                     "(what wins you points) are not built yet.")
    else:
        lines.append("Nothing is advised yet: nothing passes the shot-count gate.")
        if dec.get("closest"):
            c = cands[dec["closest"]]
            lines.append(f"  Closest: {c['key'].replace('_', ' ')} ({c['kind']}): {gate_words(c)}, if the "
                         "difference stays as big as it looks so far.")
    lines.append("What Ghost looked at (shot-count gate: shots per group = ceil(15.7 / d^2), 80% power at 5% "
                 "two-sided; drives = 2 x that):")
    lines.append(" Shared rules (prescribed only when clearly broken AND your misses track them):")
    lines += [_cand_line(c, dl) for c in res["candidates"] if c["kind"] == rules.SHARED]
    lines.append(" Style (never prescribed against your own best drives, never towards a norm):")
    lines += [_cand_line(c, dl) for c in res["candidates"] if c["kind"] == rules.STYLE]
    lines.append(" Not measured yet (no hit-table column): " + "; ".join(n for n, _, _ in rules.NO_COLUMN) + ".")
    return "\n".join(lines)


def plain_experiment(tweaks: list[dict[str, Any]], plan: dict[str, Any] | None, goal: str, mock: bool) -> str:
    dl = "MOCK" if mock else "MEASURED"
    words, unit = data.OUTCOME_WORDS[goal]
    ok = [t for t in tweaks if t["ok"]]
    lines = [f"Experiment mode (report only), goal: {goal} ({words}). Data: {dl}."]
    if not ok:
        lines.append("No tweak qualifies: none of your own drives' variation moved this goal clearly enough.")
    for k, t in enumerate(ok[:experiment.EXP_MAX_TWEAKS], 1):
        lines.append(f"  {k}. {t['words'][:1].upper()}{t['words'][1:]} ({t['column']}): from your usual "
                     f"{fmt(t['usual'], t['unit'])} to {fmt(t['target'], t['unit'])} (your own range "
                     f"{fmt(t['own_p10'], t['unit'])} to {fmt(t['own_p90'], t['unit'])}, {dl}); "
                     f"{t['own_beyond']} of your drives already do it; d = {t['d']:+.2f} ({dl}).")
    if 0 < len(ok) < 2:
        lines.append("  Only one tweak qualifies.")
    if plan:
        order = ", ".join(f"{b['block']} {b['play']}" for b in plan["blocks"])
        lines.append(f"A/B plan for tweak '{plan['tweak']['words']}': {len(plan['blocks'])} blocks of "
                     f"{experiment.BLOCK_DRIVES} drives in this order: {order}.")
        lines.append(f"  Name the blocks so in session.yaml. Rule, fixed now: B less A on the block means must beat "
                     f"chance (one-sided permutation over blocks, p <= {experiment.PLAN_ALPHA}) and hold again in a "
                     "later session. Seal " + plan["seal"][:12] + ".")
        fz = plan["feasible"]
        lines.append("  feasible: " + (f"read {fz['file']}" if fz.get("asked") else fz["why"]) + ".")
    return "\n".join(lines)


def plain_score(s: dict[str, Any]) -> str:
    dl = s["label"]
    lines = [f"Experiment score (report only), session {s['session']}, goal {s['goal']}. Data: {dl}.",
             f"Verdict: {s['verdict']}."]
    if s.get("passed") is None:
        lines.append(f"  {s['why']}.")
        return "\n".join(lines)
    unit = data.OUTCOME_WORDS[s["goal"]][1]
    lines.append(f"  B less A, block means: {fmt(s['block_diff'], unit)} ({dl}); permutation p = {s['p']:.3f} over "
                 f"{s['permutations']} ways of naming the blocks.")
    lines.append(f"  Coach's retest rule beside it: {fmt(s['coach_gain'], unit)} on {s['drives_a']} and "
                 f"{s['drives_b']} drives, {'bigger' if s['coach_beats'] else 'not bigger'} than two standard "
                 "errors.")
    if s.get("change_made") is not None:
        lines.append(f"  The tweak itself: changed by {s['change_made']:+.2f} against {s['change_asked']:+.2f} asked "
                     f"({dl}), {'the planned way' if s['change_made_right_way'] else 'not the planned way'}.")
    return "\n".join(lines)


def out_dir(arg: str | None, first: str, inputs: list[str]) -> Path:
    path = Path(arg).expanduser() if arg else OWN_DIR / Path(first).name.replace(".json", "")
    full = path.resolve()
    for bad in (REPO_ROOT / "docs" / "showcase", REPO_ROOT / "data" / "raw"):
        if full == bad.resolve() or bad.resolve() in full.parents:
            raise data.DataError(f"--out {path}: never writes under {bad.relative_to(REPO_ROOT)}")
    for s in inputs:
        p = Path(s).expanduser()
        if p.is_dir() and (full == p.resolve() or p.resolve() in full.parents):
            raise data.DataError(f"--out {path}: never writes inside a session folder it reads")
    return full


def write(folder: Path, name: str, payload: dict[str, Any]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(json.dumps(payload, indent=1, default=float) + "\n", encoding="utf-8")
    return path


def cmd_pick(a: argparse.Namespace) -> int:
    specs = [a.session] + (a.also or [])
    sessions = data.load_many(specs, a.player)
    drives = data.scored(sessions, "miss")
    res = policy.pick(drives, a.level)
    text = plain_pick(res, sessions)
    payload = {"schema": policy.SCHEMA, "report_only": True, "mock": sessions[0].mock,
               "label": sessions[0].label, "player": sessions[0].player, "sessions": [s.name for s in sessions],
               "outcome": "miss_m (distance from the target on the front wall), lower is better",
               "rules_table": [{"key": m.key, "kind": m.kind, "column": m.column, "form": m.form, "reason": m.reason,
                                "threshold_assumed": m.threshold} for m in rules.TABLE],
               "no_column": [{"measure": n, "kind": k, "why": w} for n, k, w in rules.NO_COLUMN],
               **res, "plain": text}
    print(text)
    print(f"Wrote {write(out_dir(a.out, a.session, specs), 'fixpolicy.json', payload)}")
    return 0


def cmd_experiment(a: argparse.Namespace) -> int:
    sessions = data.load_many(a.sessions, a.player)
    drives = data.scored(sessions, a.goal)
    if not drives:
        raise data.DataError(data.why_no_outcome(a.goal))
    tweaks = experiment.propose(drives, a.goal)
    ok = [t for t in tweaks if t["ok"]]
    plan = None
    if ok:
        if not 1 <= a.tweak <= min(len(ok), experiment.EXP_MAX_TWEAKS):
            raise data.DataError(f"--tweak {a.tweak}: pick one of 1 to {min(len(ok), experiment.EXP_MAX_TWEAKS)}")
        fz = experiment.read_feasible(a.feasible) if a.feasible else None
        plan = experiment.make_plan(ok[a.tweak - 1], a.goal, sessions, a.seed, fz)
    text = plain_experiment(tweaks, plan, a.goal, sessions[0].mock)
    print(text)
    folder = out_dir(a.out, a.sessions[0], a.sessions)
    write(folder, "experiment_tweaks.json", {"report_only": True, "goal": a.goal, "tweaks": tweaks, "plain": text})
    if plan:
        print(f"Wrote {write(folder, 'experiment_plan.json', plan)}")
    return 0


def cmd_score(a: argparse.Namespace) -> int:
    try:
        plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
        earlier = json.loads(Path(a.earlier).read_text(encoding="utf-8")) if a.earlier else None
    except (OSError, ValueError) as exc:
        raise data.DataError(str(exc)) from None
    sess = data.load(a.session, a.player)
    res = experiment.score(plan, sess, a.by_order, earlier)
    text = plain_score(res)
    print(text)
    print(f"Wrote {write(out_dir(a.out, a.session, [a.session]), 'experiment_score.json', dict(res, plain=text))}")
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m fixpolicy", description="How Ghost picks a fix. Report only.")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pick", help="the one fix, or why none")
    p.add_argument("session")
    p.add_argument("--level", choices=policy.LEVELS)
    p.add_argument("--also", action="append", help="another session of the same player, pooled")
    e = sub.add_parser("experiment", help="2 or 3 tweaks from your own variation and an A/B plan")
    e.add_argument("--goal", required=True, choices=data.GOALS)
    e.add_argument("sessions", nargs="+")
    e.add_argument("--tweak", type=int, default=1, help="which proposed tweak the plan tests (1 to 3)")
    e.add_argument("--seed", type=int, default=0, help="draws which arm starts")
    e.add_argument("--feasible", help="a feasible report (json) to read as data")
    s = sub.add_parser("experiment-score", help="score a finished A/B session against its plan")
    s.add_argument("--plan", required=True)
    s.add_argument("session")
    s.add_argument("--earlier", help="this plan's score from an earlier session")
    s.add_argument("--by-order", action="store_true", help="blocks by hit order in runs of 15, not by block name")
    for q in (p, e, s):
        q.add_argument("--out", help="folder for the JSON (default data/processed/frontier/fixpolicy/<session>)")
        q.add_argument("--player", help="whose rows to read (default the session's player)")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        return {"pick": cmd_pick, "experiment": cmd_experiment, "experiment-score": cmd_score}[a.command](a)
    except (data.DataError, experiment.ExperimentError, ValueError) as exc:
        print(f"fixpolicy: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
