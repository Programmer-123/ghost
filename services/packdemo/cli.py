"""Command line: python -m packdemo mock | report. Owner: aryan.

    python -m packdemo mock --pack tennis_forehand|badminton_clear|golf_7iron|boxing --out DIR [--seed 5]
                            [--kit phone,watch,launch_monitor]
        writes DIR/session.json: a made-up session, labelled MOCK (mock.py), and prints the report command;
        --kit replaces the mock's kit (the file keeps every made-up number; the report reads only what the kit makes)
    python -m packdemo report SESSION --out DIR
        checks the session against its pack (named in the file), writes DIR/<pack>_report.html and
        DIR/<pack>_report.json (new names each run, never an overwrite) and prints a plain summary

Both refuse (exit 2) with a plain message: a session the pack can't read, a page with a number the ledger does not
hold or a sentence the pack forbids, and any --out under data/raw, data/processed/trials or docs/showcase.
Report only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from packdemo import analysis, mock, packs, page, session
from packdemo.io import PackdemoError, check_out, new_name, read_json, write_json, write_new

DEFAULT_SEED = 5  # picked so each mock's planted gap is the only one the gate calls (PACKS2.md)


def report(path: str | Path) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """(the report json, the page, the analysis) for one session file."""
    raw = read_json(path)
    name = raw.get("pack") if isinstance(raw, dict) else None
    p = packs.pack(str(name))
    s = session.check(raw, p)
    rep = analysis.analyse(s, p)
    text, numbers = page.render(rep, p)
    plain_rep = {k: v for k, v in rep.items() if k != "flight"}
    if rep.get("flight"):
        fl = rep["flight"]
        plain_rep["flight"] = {k: v for k, v in fl.items() if k not in ("yours", "best")}
        for who in ("yours", "best"):
            if fl[who] is not None:
                plain_rep["flight"][who] = fl[who].flight.to_json()
    out = {"kind": f"{p.pack}_report", "pack": p.pack, "session": rep["session"], "label": s["label"],
           "mock": rep["mock"], "report_only": True, "analysis": plain_rep, "numbers": numbers}
    return out, text, rep


def summary(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    tag = "MOCK, report only" if rep["mock"] else "report only"
    good = f", {N['o.good']['shown']} good" if "o.good" in N else ""
    lines = [f"{rep['pack']} ({tag}): {N['n.strikes']['shown']}{good}"]
    rows = [("", r) for r in rep["own_best"]] + [(f"{sk['id']} ", r) for sk in rep.get("skills", [])
                                                  for r in sk["own_best"]]
    for pre, r in rows:
        if r.get("called"):
            lines.append(f"  called: {pre}{r['id']} (passes the shot gate)")
    for m in rep["not_measured"]:
        lines.append(f"  NOT MEASURED: {m['id']} ({m['why']})")
    if "fl.y.range" in N:
        lines.append(f"  predicted clear: {N['fl.y.range']['shown']}, falls at {N['fl.y.descent']['shown']}")
    return "\n".join(lines)


def cmd_mock(a: argparse.Namespace) -> int:
    out = check_out(a.out)
    kit = [k.strip() for k in a.kit.split(",") if k.strip()] if a.kit else None
    s = mock.session(a.pack, seed=a.seed, kit=kit)
    path = write_json(new_name(out, "session", ".json"), s)
    print(f"Wrote a MOCK {a.pack} session: {path}")
    print(f"Report it: python -m packdemo report {path} --out {out}")
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    out = check_out(a.out)
    rep_json, text, rep = report(a.session)
    html_path = write_new(new_name(out, f"{rep['pack']}_report", ".html"), text)
    json_path = write_json(new_name(out, f"{rep['pack']}_report", ".json"), rep_json)
    print(summary(rep, rep_json["numbers"]))
    print(f"  html: {html_path}")
    print(f"  json: {json_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m packdemo", description="Tennis forehand, badminton clear, golf "
                                 "7-iron and boxing reports (report only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mock", help="write a made-up MOCK session")
    m.add_argument("--pack", choices=packs.PACKS, required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--seed", type=int, default=DEFAULT_SEED)
    m.add_argument("--kit", default="", help="comma list of kit items, replacing the mock's (session.py checks them)")
    r = sub.add_parser("report", help="report one session")
    r.add_argument("session")
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        return cmd_mock(a) if a.cmd == "mock" else cmd_report(a)
    except (PackdemoError, page.PageError) as exc:
        print(f"packdemo: {exc}", file=sys.stderr)
        return 2


__all__ = ["DEFAULT_SEED", "main", "report", "summary"]
