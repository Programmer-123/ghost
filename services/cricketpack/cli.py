"""Command line: python -m cricketpack mock | report. Owner: aryan.

    python -m cricketpack mock --sport bowling|batting --out DIR [--seed 2] [--bowltarget target_practice.json]
        writes DIR/session.json: a made-up session, labelled MOCK (mock.py), and prints the report command
    python -m cricketpack report SESSION --out DIR [--bowltarget target_practice.json] [--deliveries deliveries.json]
        checks the session against its pack (bowling or batting, from the file), writes DIR/cricket_report.html and
        DIR/cricket_report.json (new names each run, never an overwrite) and prints a plain summary

Both refuse (exit 2) with a plain message: a session the pack can't read, a page with a number the ledger does not
hold or a sentence the pack forbids, and any --out under data/raw, data/processed/trials or docs/showcase.
Report only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from cricketpack import batting, bowling, mock, packs, page, session
from cricketpack.io import CricketError, check_out, new_name, read_json, write_json, write_new

DEFAULT_SEED = 2  # picked so the batting mock's planted gap is the only one the gate calls (CRICKET.md)


def report(path: str | Path, bowltarget: str | None = None, deliveries: str | None = None
           ) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """(the report json, the page, the analysis) for one session file."""
    raw = read_json(path)
    sport = raw.get("sport") if isinstance(raw, dict) else None
    p = packs.pack(str(sport))
    s = session.check(raw, p, str(sport))
    if sport == "bowling":
        rep = bowling.analyse(s, p, bowltarget=bowltarget, deliveries=deliveries)
        text, numbers = page.bowling_page(rep, p)
    else:
        rep = batting.analyse(s, p)
        text, numbers = page.batting_page(rep, p)
    out = {"kind": f"cricket_{sport}_report", "pack": p.pack, "session": rep["session"], "label": s["label"],
           "mock": rep["mock"], "report_only": True, "analysis": rep, "numbers": numbers}
    return out, text, rep


def summary(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    tag = "MOCK, report only" if rep["mock"] else "report only"
    if rep["sport"] == "bowling":
        ld = rep["load"]
        lines = [f"Fast bowling ({tag}): {ld['message']}",
                 f"  today: {N['load.day.deliveries']['shown']} deliveries, {N['load.day.overs']['shown']}"]
        for i, sp in enumerate(ld["spells"]):
            lines.append(f"  spell {sp['spell']}: {N[f'load.s{i}.deliveries']['shown']} deliveries"
                         + (" (limit reached)" if sp["reached"] else ""))
        if rep["target"] and "t.total.rate" in N:
            lines.append(f"  line and length: {N['t.total.in']['shown']} of {N['t.total.judged']['shown']} in the "
                         f"zone ({N['t.total.rate']['shown']})")
        lines.append(f"  bowling action: {rep['legality']['status']}")
        return "\n".join(lines)
    lines = [f"Batting ({tag}):"]
    for i, g in enumerate(rep["groups"]):
        lines.append(f"  {g['feed'].get('type')} ({g['feed'].get('ball')} ball): {N[f'f{i}.n']['shown']}, "
                     f"{N[f'f{i}.good']['shown']} good outcomes")
        for x in g["differently"]:
            for m in x["measures"]:
                if m.get("called"):
                    lines.append(f"    called: {x['shot']} {m['id']} (passes the shot gate)")
    return "\n".join(lines)


def cmd_mock(a: argparse.Namespace) -> int:
    out = check_out(a.out)
    s = mock.session(a.sport, seed=a.seed, bowltarget=a.bowltarget)
    path = write_json(new_name(out, "session", ".json"), s)
    print(f"Wrote a MOCK {a.sport} session: {path}")
    print(f"Report it: python -m cricketpack report {path} --out {out}")
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    out = check_out(a.out)
    rep_json, text, rep = report(a.session, a.bowltarget, a.deliveries)
    html_path = write_new(new_name(out, "cricket_report", ".html"), text)
    json_path = write_json(new_name(out, "cricket_report", ".json"), rep_json)
    print(summary(rep, rep_json["numbers"]))
    print(f"  html: {html_path}")
    print(f"  json: {json_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cricketpack", description="Cricket reports (report only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mock", help="write a made-up MOCK session")
    m.add_argument("--sport", choices=("bowling", "batting"), required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--seed", type=int, default=DEFAULT_SEED)
    m.add_argument("--bowltarget", default=None, help="a target_practice.json to name in a bowling session")
    r = sub.add_parser("report", help="report one session")
    r.add_argument("session")
    r.add_argument("--out", required=True)
    r.add_argument("--bowltarget", default=None, help="the target practice report's target_practice.json")
    r.add_argument("--deliveries", default=None, help="the target practice report's deliveries.json")
    a = ap.parse_args(argv)
    try:
        return cmd_mock(a) if a.cmd == "mock" else cmd_report(a)
    except (CricketError, page.PageError) as exc:
        print(f"cricketpack: {exc}", file=sys.stderr)
        return 2


__all__ = ["DEFAULT_SEED", "main", "report", "summary"]
