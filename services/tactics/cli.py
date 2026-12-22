"""Command line: python -m tactics mock | check | report. Owner: aryan.

    python -m tactics mock --out DIR [--seed 6]
        writes DIR/rallytrack_mock.json (a rallytrack-shaped shot table) and DIR/points.yaml, both MOCK
    python -m tactics check points.yaml
        reads the points sheet, rebuilds the score and lists every problem (exit 2), or prints the score (exit 0)
    python -m tactics report --rallytrack PATH --points points.yaml [--svimport DIR] --out DIR
        writes DIR/tactics_report.html and DIR/tactics_report.json (new names each run, never an overwrite)

All refuse (exit 2) with a plain message: a file that is not what it should be, a points sheet with problems, a
page with a number the ledger does not hold or a finding the screen blocks, and any --out under data/raw,
data/processed/trials or docs/showcase. Report only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from report.ledger import LedgerError

from tactics import analysis, features, mock, page, points
from tactics.io import TacticsError, check_out, new_name, write_json, write_new


def report(rallytrack: str, points_path: str, svimport: str | None = None) -> tuple[dict[str, Any], str]:
    """(the report json, the page)."""
    sheet, scored, result = points.load(points_path)
    rt = features.read_rallytrack(rallytrack)
    if sheet["mock"] != rt["mock"]:
        raise TacticsError("the points sheet and the shot table must both be MOCK or both be real")
    pts, notes = features.from_rallytrack(scored, rt)
    sv = features.read_svimport(svimport) if svimport else None
    rep = analysis.analyse(pts, result, sheet, notes, rt["mock"], sv)
    text, numbers = page.page(rep)
    out = {**rep, "numbers": numbers, "label": "MOCK" if rep["mock"] else "COUNT, MEASURED, PREDICTED, IMPORTED",
           "inputs": {"rallytrack": str(rallytrack), "points": str(points_path), "svimport": svimport}}
    return out, text


def _score_text(result: dict[str, Any]) -> str:
    sets = [f"{s['wearer']}-{s['other']}" for s in result["set_scores"]]
    if not result["finished"]:
        sets.append(f"{result['games_now']['wearer']}-{result['games_now']['other']} (unfinished)")
    return ", ".join(sets) or "no game finished"


def cmd_mock(a: argparse.Namespace) -> int:
    out = check_out(a.out)
    table, sheet = mock.generate(a.seed)
    tp = write_json(new_name(out, "rallytrack_mock", ".json"), table)
    pp = write_new(new_name(out, "points", ".yaml"), mock.sheet_yaml(sheet))
    print(f"Wrote a MOCK practice match: {len(sheet['points'])} points, {len(table['rows'])} shot rows.")
    print(f"  shot table: {tp}\n  points sheet: {pp}")
    print(f"Report it: python -m tactics report --rallytrack {tp} --points {pp} --out {out}")
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    sheet, scored, result = points.load(a.points)
    tag = "MOCK" if sheet["mock"] else "COUNT, typed by hand"
    pres = sum(1 for p in scored if p["pressure"])
    print(f"points sheet OK ({tag}): {len(scored)} points, {pres} pressure points; score, you first: "
          f"{_score_text(result)}{'' if result['finished'] else ' (the match is not finished)'}")
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    out = check_out(a.out)
    rep, text = report(a.rallytrack, a.points, a.svimport)
    hp = write_new(new_name(out, "tactics_report", ".html"), text)
    jp = write_json(new_name(out, "tactics_report", ".json"), rep)
    print(f"tactics report ({'MOCK, ' if rep['mock'] else ''}report only): {rep['n_points']} points, "
          f"{rep['m_tests']} comparisons corrected together, {len(rep['best'])} pattern(s) called as best.")
    for g in rep["best"]:
        print(f"  called: {g['source']} {g['family']} {g['cat']} ({g['cls']}): won {g['k']} of {g['n']}")
    print(f"  html: {hp}\n  json: {jp}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tactics", description="Match and tactics report (report only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mock", help="write a made-up MOCK practice match")
    m.add_argument("--out", required=True)
    m.add_argument("--seed", type=int, default=mock.DEFAULT_SEED)
    c = sub.add_parser("check", help="check a points sheet and rebuild its score")
    c.add_argument("points")
    r = sub.add_parser("report", help="the tactics report")
    r.add_argument("--rallytrack", required=True, help="rallytrack's JSON (its rows)")
    r.add_argument("--points", required=True, help="the hand-typed points.yaml")
    r.add_argument("--svimport", default=None, help="a folder svimport wrote (shots.csv, points.csv)")
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        return {"mock": cmd_mock, "check": cmd_check, "report": cmd_report}[a.cmd](a)
    except (TacticsError, page.PageError, LedgerError) as exc:
        print(f"tactics: {exc}", file=sys.stderr)
        return 2


__all__ = ["main", "report"]
