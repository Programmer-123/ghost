"""Command line: python -m svimport read | insights | mock. Owner: aryan.

    python -m svimport read <export.csv|.xlsx> --player P00 [--sv-player "<name>"] [--columns map.yaml]
        [--allow-extra] [--out <folder>]
    python -m svimport insights <folder>/shots.csv [--out <folder>]
    python -m svimport mock [--out <folder>] [--seed 7] [--run]

read writes shots.csv, bounces.csv, points.csv (only when the export has point outcomes) and svimport_meta.json
into --out, by default data/processed/frontier/svimport/<player>/ (git-ignored). It refuses (exit 2), listing
what to fix: a column the map does not know (unless --allow-extra), a required column missing, a value the map
does not know, or no way to tell which player is you.

insights reads that folder's tables and writes insights.json (the findings and every number, with its label)
and svimport_report.html beside them, or into --out. mock writes a MOCK export (mock.py) and, with --run, reads
it and writes its insights too. Never writes under data/raw, docs/showcase or data/processed/trials. Report only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from coach.hits import REPO_ROOT

from svimport import columns as cols
from svimport import insights as ins
from svimport import page as pg
from svimport import table as tb

OWN_DIR = REPO_ROOT / "data" / "processed" / "frontier" / "svimport"
NEVER = (REPO_ROOT / "data" / "raw", REPO_ROOT / "docs" / "showcase", REPO_ROOT / "data" / "processed" / "trials")


class OutError(ValueError):
    """An --out folder svimport never writes into."""


def safe_out(path: Path) -> Path:
    full = path.expanduser().resolve()
    for bad in NEVER:
        b = bad.resolve()
        if full == b or b in full.parents:
            raise OutError(f"--out {path}: never writes under {bad.relative_to(REPO_ROOT)}")
    return full


def write_tables(imp: tb.Imported, out: Path) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    got = {"shots": tb.write_csv(out / "shots.csv", imp.shots, tb.SHOT_COLUMNS),
           "bounces": tb.write_csv(out / "bounces.csv", imp.bounces, tb.BOUNCE_COLUMNS)}
    if imp.points:
        got["points"] = tb.write_csv(out / "points.csv", imp.points, tb.POINT_COLUMNS)
    elif (out / "points.csv").exists():
        (out / "points.csv").unlink()  # a points table from an earlier export must not be read with this one
    meta = dict(imp.meta, tables={k: v.name for k, v in got.items()},
                columns_doc="docs/frontier/SVIMPORT.md", shot_columns=tb.SHOT_COLUMNS,
                bounce_columns=tb.BOUNCE_COLUMNS, point_columns=tb.POINT_COLUMNS)
    (out / "svimport_meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    got["meta"] = out / "svimport_meta.json"
    return got


def cmd_read(a: argparse.Namespace) -> int:
    out = safe_out(Path(a.out) if a.out else OWN_DIR / a.player)
    imp = tb.read_export(a.export, a.player, cols.load(a.columns), sv_player=a.sv_player, allow_extra=a.allow_extra)
    got = write_tables(imp, out)
    c = imp.meta["counts"]
    print(f"Read {imp.meta['file']} ({imp.meta['label']}): {c['shots']} shots, {c['player_shots']} by "
          f"{imp.meta['sv_player']} (Ghost {a.player}), {c['bounces']} with a bounce, {c['points']} points.")
    if imp.meta["ignored_columns"]:
        print("Read past: " + ", ".join(imp.meta["ignored_columns"]))
    if imp.meta["absent_fields"]:
        print("Not in this export: " + ", ".join(imp.meta["absent_fields"]))
    print("Wrote " + ", ".join(str(p) for p in got.values()))
    print(f"Next: python -m svimport insights {got['shots']}")
    return 0


def load_tables(shots_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    folder = shots_path.parent
    meta_p = folder / "svimport_meta.json"
    if not shots_path.is_file() or not meta_p.is_file():
        raise cols.ImportRefused(f"{shots_path}: needs shots.csv and svimport_meta.json side by side (from "
                                 "python -m svimport read)")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    shots = tb.read_csv(shots_path)
    head = list(shots[0]) if shots else []
    if shots and head != tb.SHOT_COLUMNS:
        raise cols.ImportRefused(f"{shots_path}: not svimport's shot table (its columns differ)")
    pts_p = folder / "points.csv"
    points = tb.read_csv(pts_p) if pts_p.is_file() else []
    return shots, points, meta


def run_insights(shots_path: Path, out: Path) -> dict[str, Any]:
    shots, points, meta = load_tables(shots_path)
    res = ins.analyse(shots, points, meta)
    text, numbers = pg.page(res, meta, shots)
    out.mkdir(parents=True, exist_ok=True)
    doc = {"report_only": True, "label": res["ledger"].data_label(), "mock": bool(meta.get("mock")),
           "source": meta.get("source"), "file": meta.get("file"), "sha256": meta.get("sha256"),
           "player_id": meta.get("player_id"), "findings": res["findings"], "numbers": numbers,
           "note": "Every number is SwingVision's (IMPORTED) or a count or setting; none is MEASURED by Ghost."}
    (out / "insights.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    (out / "svimport_report.html").write_text(text, encoding="utf-8")
    return doc


def cmd_insights(a: argparse.Namespace) -> int:
    shots_path = Path(a.shots).expanduser()
    out = safe_out(Path(a.out) if a.out else shots_path.parent)
    doc = run_insights(shots_path, out)
    for f in doc["findings"]:
        print(f"- [{f['kind']}] {f['text']}")
    print(f"Wrote {out / 'insights.json'} and {out / 'svimport_report.html'}")
    return 0


def cmd_mock(a: argparse.Namespace) -> int:
    from svimport import mock

    out = safe_out(Path(a.out) if a.out else OWN_DIR / "mock")
    p = mock.write(out, seed=a.seed)
    print(f"MOCK SwingVision-style export (made-up players, not real data): {p}")
    if a.run:
        imp = tb.read_export(p, "P00", cols.load())
        got = write_tables(imp, out)
        run_insights(got["shots"], out)
        print(f"Read and wrote its tables and {out / 'svimport_report.html'}")
    else:
        print(f"Read it: python -m svimport read {p} --player P00 --out {out}")
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m svimport", description="Your own SwingVision export into Ghost's "
                                 "tables, and what Ghost reads on top of it. Report only.")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("read", help="the export into shots.csv, bounces.csv and points.csv")
    r.add_argument("export")
    r.add_argument("--player", required=True, help="your Ghost player id, e.g. P00")
    r.add_argument("--sv-player", help="your name as the export spells it (default: the Settings sheet's host)")
    r.add_argument("--columns", help="your own column map (YAML), merged over svimport/columns.yaml")
    r.add_argument("--allow-extra", action="store_true", help="read past columns the map does not know")
    r.add_argument("--out", help="folder (default data/processed/frontier/svimport/<player>)")
    i = sub.add_parser("insights", help="the findings and the HTML report from a shot table")
    i.add_argument("shots", help="shots.csv written by read")
    i.add_argument("--out", help="folder (default: the shot table's)")
    m = sub.add_parser("mock", help="a MOCK export with made-up players")
    m.add_argument("--out", help="folder (default data/processed/frontier/svimport/mock)")
    m.add_argument("--seed", type=int, default=7)
    m.add_argument("--run", action="store_true", help="also read it and write its insights")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        return {"read": cmd_read, "insights": cmd_insights, "mock": cmd_mock}[a.command](a)
    except (cols.ImportRefused, OutError, pg.PageError, ins.FindingError) as exc:
        print(f"svimport: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
