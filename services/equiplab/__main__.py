"""Command line: python -m equiplab plan | score | mock | validate. Owner: aryan.

    python -m equiplab plan --a "<kit A>" --b "<kit B>" --sport squash|tennis --shot <name>
        [--goal pace|zone|depth|consistency] [--blocks 8] [--per-block N] [--min-d 0.5] [--seed 0] [--out <file>]
    python -m equiplab score <plan.json> <session folder> [<session folder> ...] [--player P] [--out <folder>]
    python -m equiplab mock --sport squash|tennis --case faster|same [--sessions 2] [--goal pace] [--out <folder>]
    python -m equiplab validate [--reps 1000]

plan writes the sealed plan (plan.py) to --out, by default data/processed/frontier/equiplab/plans/plan-<seal>.json
(git-ignored), never over an existing file, and prints the session.yaml lines that name each block with its kit.
Without --per-block, each block gets enough shots for the gate (about 18 for 8 blocks).

score reads each session (data.py: a squash processed session folder or MOCK hit-table .json, or a tennis folder
of serve tables), scores it against the plan (analysis.py) and writes equiplab_score.json and
equiplab_report.html into --out, by default data/processed/frontier/equiplab/<seal>/. It refuses (exit 2): a plan
changed after it was sealed, MOCK and real data mixed, blocks the plan does not name or played out of its order,
a session played before the plan was sealed, and sessions of two players.

mock writes a made-up plan and its sessions (mock.py), MOCK, by default into
data/processed/frontier/equiplab/mock/<sport>-<case>/, and prints the score command. validate is
python -m equiplab.validate. Never writes under data/raw, docs/showcase or data/processed/trials. Report only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from coach.hits import REPO_ROOT

from equiplab import analysis, data, page as pg, plan as pl
from equiplab.numbers import shown

OWN_DIR = REPO_ROOT / "data" / "processed" / "frontier" / "equiplab"
NEVER = (REPO_ROOT / "data" / "raw", REPO_ROOT / "docs" / "showcase", REPO_ROOT / "data" / "processed" / "trials")


def _jsonable(x: Any) -> Any:
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, (set, tuple)):
        return list(x)
    return float(x) if isinstance(x, (int, float)) else str(x)


def _clean(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        return _clean(x.item())
    return x


def safe_path(path: Path, reads: list[str] = ()) -> Path:
    full = path.expanduser().resolve()
    for bad in NEVER:
        b = bad.resolve()
        if full == b or b in full.parents:
            raise data.DataError(f"--out {path}: never writes under {bad.relative_to(REPO_ROOT)}")
    for s in reads:
        p = Path(s).expanduser().resolve()
        if p.is_dir() and (full == p or p in full.parents):
            raise data.DataError(f"--out {path}: never writes inside a session folder it reads")
    return full


def write_new(path: Path, text: str) -> Path:
    """Write text to a new file; FileExistsError when it is there (a sealed plan is never overwritten)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def plain_plan(plan: dict[str, Any]) -> str:
    g = plan["gate"]
    lines = [f"Equipment lab plan ({plan['label']}): {plan['sport']} {plan['shot_words']}, goal {plan['goal']}.",
             f"  Kit A: {plan['kit']['A']}",
             f"  Kit B: {plan['kit']['B']}",
             f"  (as you stated them, {plan['kit']['label']}: Ghost measures no string tension or frame property)",
             f"  {plan['n_blocks']} blocks of {plan['per_block']} shots, in this order: "
             + ", ".join(f"{b['block']}" for b in plan["blocks"]) + f" (seed {plan['seed']}).",
             f"  Smallest effect worth calling: d = {plan['min_d']:g} (ASSUMED), so {g['per_kit_needed']} shots per "
             f"kit ({g['shots_needed']} in all) before 'no difference' can be said; planned {g['planned_per_kit']} per "
             "kit" + ("." if g["meets_gate"] else ", below the gate: the verdict will say not enough shots yet."),
             f"  Sealed: SHA-256 {plan['seal']}.", "", "How to run it:"]
    lines += [f"  {i}. {s}" for i, s in enumerate(plan["how_to_run"], start=1)]
    lines += ["", "Put these lines in the session's session.yaml:", "", plan["session_yaml"]]
    return "\n".join(lines)


def plain_score(sc: dict[str, Any]) -> str:
    ov = sc["overall"]
    lines = [f"Equipment lab score ({sc['label']}): {sc['sport']} {sc['shot_words']}, goal {sc['goal']}."]
    for s in sc["sessions"]:
        res = s["goals"][sc["goal"]]
        bits = [f"  {s['name']}: {s['verdict']}"]
        t, d, fl = res.get("test"), res.get("d"), res.get("floor")
        g = analysis.GOALS[sc["goal"]]
        if t:
            bits.append(f"B less A {shown(t['diff_raw'] * g.factor, g.diff_unit)}, p {t['p']:.3f}")
        if d:
            bits.append(f"d {d['d']:+.2f} (95% {d['low']:+.2f} to {d['high']:+.2f})")
        if fl:
            bits.append(f"noise floor {shown(fl['floor'] * g.factor, g.diff_unit)} (PREDICTED)")
        if (res.get("checks") or {}).get("order_explains"):
            bits.append("the order could explain the gap")
        lines.append("; ".join(bits))
    lines.append(f"Verdict: {ov['verdict']} ({ov['status']}).")
    return "\n".join(lines)


def cmd_plan(a: argparse.Namespace) -> int:
    plan = pl.make(a.a, a.b, a.sport, a.shot, goal=a.goal, n_blocks=a.blocks, per_block=a.per_block,
                   min_d=a.min_d, seed=a.seed, mock=a.mock)
    path = Path(a.out) if a.out else OWN_DIR / "plans" / f"plan-{plan['seal'][:12]}.json"
    full = safe_path(path)
    try:
        write_new(full, json.dumps(plan, indent=1) + "\n")
    except FileExistsError:
        raise data.DataError(f"{path} is there already: a sealed plan is never overwritten") from None
    print(plain_plan(plan))
    print(f"Wrote {full}")
    return 0


def load_plan(path: str) -> dict[str, Any]:
    try:
        raw = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise pl.PlanError(f"{path}: not a readable plan ({exc})") from None
    return pl.check(raw)


def score_files(plan: dict[str, Any], specs: list[str], player: str | None, out: Path) -> dict[str, Any]:
    sessions = [data.load(s, plan, player) for s in specs]
    sc = analysis.score(plan, sessions)
    text, numbers = pg.page(sc, plan)
    sc = _clean(dict(sc, numbers=numbers, plain=plain_score(sc)))
    out.mkdir(parents=True, exist_ok=True)
    (out / "equiplab_score.json").write_text(json.dumps(sc, indent=1, default=_jsonable) + "\n", encoding="utf-8")
    (out / "equiplab_report.html").write_text(text, encoding="utf-8")
    return sc


def cmd_score(a: argparse.Namespace) -> int:
    plan = load_plan(a.plan)
    out = safe_path(Path(a.out) if a.out else OWN_DIR / plan["seal"][:12], a.sessions)
    sc = score_files(plan, a.sessions, a.player, out)
    print(sc["plain"])
    print(f"Wrote {out / 'equiplab_score.json'} and {out / 'equiplab_report.html'}")
    return 0


def cmd_mock(a: argparse.Namespace) -> int:
    from equiplab import mock

    out = safe_path(Path(a.out) if a.out else OWN_DIR / "mock" / f"{a.sport}-{a.case}")
    got = mock.write(a.sport, a.case, out, sessions=a.sessions, goal=a.goal)
    print(f"MOCK equipment lab ({a.sport}, {a.case}): made-up plan and {len(got['sessions'])} session(s) in {out}.")
    print("Score it:")
    print(f"  python -m equiplab score {got['plan']} " + " ".join(str(p) for p in got["sessions"]))
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m equiplab", description="Ghost's equipment lab: kit A against kit "
                                 "B, in blocks. Report only.")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="write the sealed A/B plan before the session")
    p.add_argument("--a", required=True, help="kit A as you know it (frame, strings, tension)")
    p.add_argument("--b", required=True, help="kit B as you know it")
    p.add_argument("--sport", required=True, choices=pl.SPORTS)
    p.add_argument("--shot", required=True, help="squash: drive; tennis: first, second or flat")
    p.add_argument("--goal", default=pl.DEFAULT_GOAL, choices=pl.GOALS)
    p.add_argument("--blocks", type=int, default=pl.DEFAULT_BLOCKS, help="blocks in all, even (default 8)")
    p.add_argument("--per-block", type=int, help="shots per block (default: enough for the gate)")
    p.add_argument("--min-d", type=float, default=pl.MIN_D, help="smallest effect worth calling (ASSUMED, 0.5)")
    p.add_argument("--seed", type=int, default=0, help="draws which kit starts each pair")
    p.add_argument("--mock", action="store_true", help="a plan for MOCK sessions")
    p.add_argument("--out", help="the plan file (default data/processed/frontier/equiplab/plans/plan-<seal>.json)")
    s = sub.add_parser("score", help="score sessions against their plan: the verdict and the HTML report")
    s.add_argument("plan")
    s.add_argument("sessions", nargs="+")
    s.add_argument("--player", help="whose rows to read (default the session's player)")
    s.add_argument("--out", help="folder for the score and report (default data/processed/frontier/equiplab/<seal>)")
    m = sub.add_parser("mock", help="a MOCK plan and its made-up sessions")
    m.add_argument("--sport", required=True, choices=pl.SPORTS)
    m.add_argument("--case", required=True, choices=("faster", "same"))
    m.add_argument("--sessions", type=int, default=2, choices=(1, 2, 3))
    m.add_argument("--goal", default=pl.DEFAULT_GOAL, choices=pl.GOALS)
    m.add_argument("--out", help="folder (default data/processed/frontier/equiplab/mock/<sport>-<case>)")
    v = sub.add_parser("validate", help="the false-call rate on made-up players with no difference")
    v.add_argument("--reps", type=int, default=1000)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if a.command == "validate":
        from equiplab import validate

        return validate.main(["--reps", str(a.reps)])
    try:
        return {"plan": cmd_plan, "score": cmd_score, "mock": cmd_mock}[a.command](a)
    except (data.DataError, pl.PlanError, pg.PageError, FileExistsError) as exc:
        print(f"equiplab: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
