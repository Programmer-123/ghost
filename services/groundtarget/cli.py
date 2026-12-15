"""Command line: check, mock and report. Owner: aryan.

    python -m groundtarget check <raw session folder or session.yaml> [--rallytrack <json>]
        prints each block's target from session.yaml's groundstrokes: map in plain words (exit 0), or what is wrong
        with it (exit 2). With rallytrack's JSON (given, or named in session.yaml) it also says how many of the
        wearer's shots each block's clips hold.
    python -m groundtarget mock --out <new folder>
        writes the MOCK three-block session (mock.py): session.yaml and rallytrack_mock.json.
    python -m groundtarget report --config <raw session folder or session.yaml> [--rallytrack <json>] [--out <folder>]
    python -m groundtarget report --mock [--out <folder>]
        writes <out>/<session>/target_practice.html and target_practice.json (new names each run, never an
        overwrite). --mock makes the MOCK session in a temporary folder first.

rallytrack's JSON is found as given, else beside session.yaml, else under data/processed/frontier/rallytrack/.
Exit codes: 0 done, 2 bad input (the message says what to fix).
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from groundtarget import io
from groundtarget import mock as mk
from groundtarget import report as rp
from groundtarget import shots as sh
from groundtarget.targets import Plan, TargetError, check_lines, plan

SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _load(config: Path, rallytrack: str | None) -> tuple[Path, dict[str, Any], Plan, Path | None]:
    p, raw = io.session_yaml(config)
    pl = plan(raw)
    given = rallytrack or pl.rallytrack
    rt = io.find_rallytrack(given, p.parent) if given else None
    return p, raw, pl, rt


def check(config: Path, rallytrack: str | None = None) -> tuple[int, str]:
    try:
        p, _, pl, rt = _load(config, rallytrack)
        lines = [f"Groundstroke targets in {p}:", *[f"  {ln}" for ln in check_lines(pl)]]
        if rt is not None:
            picked = sh.select(io.read_rallytrack(rt), pl)
            for b, shots in picked["blocks"].items():
                m = sum(1 for s in shots if s.pool == sh.MEASURED)
                lines.append(f"  Block {b}: {len(shots)} of your shots in rallytrack's file ({m} measured, "
                             f"{len(shots) - m} predicted).")
            if picked["counts"]["no_block"]:
                lines.append(f"  {picked['counts']['no_block']} of your shots are in clips no block names: "
                             f"{', '.join(picked['no_block_clips'])}.")
    except (io.GroundError, TargetError) as exc:
        return 2, f"groundtarget: {exc}"
    return 0, "\n".join(lines)


def build(config: Path, rallytrack: str | None = None, out: str | Path | None = None) -> dict[str, Path]:
    """The whole report from session.yaml and rallytrack's JSON; the paths written."""
    p, raw, pl, rt = _load(config, rallytrack)
    if rt is None:
        raise io.GroundError("no rallytrack JSON: give --rallytrack, or rallytrack: under groundstrokes: in "
                             "session.yaml")
    data = io.read_rallytrack(rt)
    mock = bool(raw.get("mock")) or data.get("label") == "MOCK" or any(r.get("label") == "MOCK" for r in data["rows"])
    picked = sh.select(data, pl)
    rep = rp.analyse(data, pl, picked, mock)
    html = rp.page(rep)
    session = SAFE.sub("-", str(data.get("session_name") or p.parent.name or "session")).strip("-.") or "session"
    folder = io.out_folder(out) / session
    folder.mkdir(parents=True, exist_ok=True)
    return {"html": io.write_text(io.new_name(folder, "target_practice", ".html"), html),
            "json": io.write_json(io.new_name(folder, "target_practice", ".json"), rp.as_json(rep))}


def _summary(paths: dict[str, Path], rep: dict[str, Any]) -> str:
    N = rep["numbers"]
    lines = [f"Groundstroke target practice ({rep['label']}, report only):"]
    for b in rep["blocks"]:
        k = b["key"]
        if f"{k}.m.rate" in N:
            lines.append(f"  {b['block']}: {N[k + '.m.in']['shown']} of {N[k + '.m.of']['shown']} measured in the "
                         f"zone, {N[k + '.m.rate']['shown']} ({N['ci']['shown']} interval {N[k + '.m.lo']['shown']} "
                         f"to {N[k + '.m.hi']['shown']}); {N[k + '.p.n']['shown']} predicted, counted apart")
        else:
            lines.append(f"  {b['block']}: no measured shot judged")
    lines += [f"  {k}: {v}" for k, v in paths.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m groundtarget",
                                 description="Tennis groundstroke target practice (report only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="print each block's target in plain words")
    c.add_argument("config", help="the raw session folder (with session.yaml), or the file")
    c.add_argument("--rallytrack", default=None, help="rallytrack's JSON for the session")
    m = sub.add_parser("mock", help="write the MOCK three-block session")
    m.add_argument("--out", required=True, help="a new folder")
    r = sub.add_parser("report", help="the target practice report")
    r.add_argument("--config", help="the raw session folder (with session.yaml), or the file")
    r.add_argument("--rallytrack", default=None, help="rallytrack's JSON for the session")
    r.add_argument("--out", default=None, help="the output folder (default data/processed/frontier/groundtarget)")
    r.add_argument("--mock", action="store_true", help="make the MOCK session first and report on it")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            code, text = check(Path(a.config).expanduser(), a.rallytrack)
            print(text, file=sys.stdout if code == 0 else sys.stderr)
            return code
        if a.cmd == "mock":
            try:
                paths = mk.write(Path(a.out))
            except FileExistsError:
                print(f"groundtarget: {a.out} already exists: give a new --out", file=sys.stderr)
                return 2
            print(f"MOCK session {mk.NAME}:\n" + "\n".join(f"  {k}: {v}" for k, v in paths.items()))
            return 0
        if a.mock:
            with tempfile.TemporaryDirectory(prefix="groundtarget-mock-") as tmp:
                mp = mk.write(Path(tmp) / "m")
                paths = build(mp["session"], out=a.out)
        else:
            if not a.config:
                print("groundtarget: report needs --config <raw session folder> (or --mock)", file=sys.stderr)
                return 2
            paths = build(Path(a.config).expanduser(), a.rallytrack, a.out)
        print(_summary(paths, io.read_json(paths["json"])))
        return 0
    except (io.GroundError, TargetError, rp.PageError, ValueError) as exc:
        print(f"groundtarget: {exc}", file=sys.stderr)
        return 2


__all__ = ["build", "check", "main"]
