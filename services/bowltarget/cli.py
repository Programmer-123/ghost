"""Command line: check, mock, label and report. Owner: aryan.

    python -m bowltarget check <raw session folder>
        prints the bowler and each block's target from session.yaml's bowling: map in plain words (exit 0), or what
        is wrong with it (exit 2). Reads only session.yaml.
    python -m bowltarget mock --out <new folder>
        writes the MOCK three-block session (mock.py): raw/<name>/session.yaml, labels/<name>.jsonl, measures.json.
    python -m bowltarget label --clip <clip> --session <name> --config <raw session folder> [--out <folder>]
    python -m bowltarget label --mock
        opens the click page on this computer (labelpage.py): crease corners, then each delivery's pitching point.
    python -m bowltarget report --config <raw session folder> --labels <log.jsonl or snapshot.json>
                                [--radar <csv or json>] [--measures <csv or json>] [--out <folder>]
    python -m bowltarget report --mock [--out <folder>]
        writes <out>/<session>/deliveries.json, target_practice.html and target_practice.json (new names each run,
        never an overwrite). --mock makes the MOCK session in a temporary folder first.

Exit codes: 0 done, 2 bad input (the message says what to fix).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any

from bowltarget import deliveries as dv
from bowltarget import io
from bowltarget import labels as lb
from bowltarget import mock as mk
from bowltarget import report as rp
from bowltarget.homography import CalibrationError, calibrate
from bowltarget.targets import TargetError, check_lines, plan


def check(folder: Path) -> tuple[int, str]:
    try:
        p, raw = io.session_yaml(folder)
        pl = plan(raw)
    except (io.BowlError, TargetError) as exc:
        return 2, f"bowltarget: {exc}"
    return 0, "\n".join([f"Bowling targets in {p}:", *[f"  {ln}" for ln in check_lines(pl)]])


def build(config: Path, labels_path: Path, radar: Path | None = None, measures: Path | None = None,
          out: Path | None = None) -> dict[str, Path]:
    """The whole report from a session's files (module doc); the paths written."""
    _, raw = io.session_yaml(config)
    pl = plan(raw)
    labs = lb.load(io.check_file(labels_path))
    meta = lb.check_meta(labs["meta"])
    mock = bool(raw.get("mock")) or meta.get("label") == lb.MOCK
    try:
        cal, why = calibrate(labs["pitch_points"], tuple(meta["size"])), ""
    except CalibrationError as exc:
        cal, why = None, str(exc)
    radar_rows = io.read_rows(radar)[0] if radar else None
    meas_rows, meas_label = io.read_rows(measures) if measures else (None, None)
    table = dv.build(labs, cal, pl, radar=radar_rows, measures=meas_rows, measures_label=meas_label, mock=mock,
                     cal_why=why)
    rep = rp.analyse(table, pl)
    session = io.check_session(str(meta.get("session") or raw.get("session") or "session"))
    folder = io.out_folder(out) / session
    folder.mkdir(parents=True, exist_ok=True)
    label = table["label"]
    paths = {"deliveries": io.write_json(io.new_name(folder, "deliveries", ".json"), table),
             "html": io.write_text(io.new_name(folder, "target_practice", ".html"), rp.render(rep)),
             "json": io.write_json(io.new_name(folder, "target_practice", ".json"), io.stamp(rp.as_json(rep), label))}
    return paths


def _summary(paths: dict[str, Path], rep_json: dict[str, Any]) -> str:
    lines = [f"Target practice ({rep_json.get('label')}, report only):"]
    for b in rep_json["blocks"]:
        n = rep_json["numbers"]
        k = b["key"]
        if f"{k}.in" in n:
            lines.append(f"  {b['block']}: {n[k + '.in']['shown']} of {n[k + '.of']['shown']} in the zone")
        else:
            lines.append(f"  {b['block']}: not judged ({b.get('why', '')})")
    lines += [f"  {k}: {v}" for k, v in paths.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bowltarget", description="Bowling target practice (report only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="print each block's target in plain words")
    c.add_argument("folder", help="the raw session folder (with session.yaml)")
    m = sub.add_parser("mock", help="write the MOCK three-block session")
    m.add_argument("--out", required=True, help="a new folder")
    lab = sub.add_parser("label", help="open the click page for a clip (or --mock)")
    lab.add_argument("--clip")
    lab.add_argument("--session")
    lab.add_argument("--config", help="the raw session folder, for the block names")
    lab.add_argument("--out", default=None)
    lab.add_argument("--port", type=int, default=None)
    lab.add_argument("--mock", action="store_true")
    r = sub.add_parser("report", help="the target practice report")
    r.add_argument("--config", help="the raw session folder (with session.yaml)")
    r.add_argument("--labels", help="the label page's click log (.jsonl) or a snapshot (.json)")
    r.add_argument("--radar", default=None)
    r.add_argument("--measures", default=None)
    r.add_argument("--out", default=None)
    r.add_argument("--mock", action="store_true", help="make the MOCK session first and report on it")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            code, text = check(Path(a.folder).expanduser())
            print(text, file=sys.stdout if code == 0 else sys.stderr)
            return code
        if a.cmd == "mock":
            try:
                paths = mk.write(Path(a.out).expanduser())
            except FileExistsError as exc:
                print(f"bowltarget: {exc} already exists: give a new --out", file=sys.stderr)
                return 2
            print(f"MOCK session {mk.NAME}:\n" + "\n".join(f"  {k}: {v}" for k, v in paths.items()))
            return 0
        if a.cmd == "label":
            from bowltarget import labelpage

            return labelpage.run(a)
        if a.mock:
            with tempfile.TemporaryDirectory(prefix="bowltarget-mock-") as tmp:
                mp = mk.write(Path(tmp) / "m")
                paths = build(mp["session"], mp["labels"], measures=mp["measures"], out=a.out)
        else:
            if not a.config or not a.labels:
                print("bowltarget: report needs --config <raw session folder> and --labels <click log> (or --mock)",
                      file=sys.stderr)
                return 2
            paths = build(Path(a.config).expanduser(), Path(a.labels).expanduser(),
                          Path(a.radar).expanduser() if a.radar else None,
                          Path(a.measures).expanduser() if a.measures else None, a.out)
        print(_summary(paths, io.read_json(paths["json"])))
        return 0
    except (io.BowlError, TargetError, ValueError) as exc:
        print(f"bowltarget: {exc}", file=sys.stderr)
        return 2


__all__ = ["build", "check", "main"]
