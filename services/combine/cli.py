"""The combine's command line. Owner: aryan.

    python -m combine drills [--sport S]                 every drill card in plain words
    python -m combine template DRILL [--player P07] [--label MEASURED]
                                                         an empty run to fill in by hand; MOCK unless --label
                                                         MEASURED says it is a real session
    python -m combine check RUN.json ...                 does each run count? exit 1 when any does not
    python -m combine from-hits HITS --player P00 --run 1 --date D --adult-checked-by NAME [--label L]
                                [--box X,Y[,HW,HH]] [--block B] [--placement GO] [--out RUN.json]
    python -m combine from-serves TABLE.json --player P00 --run 1 --date D --adult-checked-by NAME
                                [--radar radar.csv] [--placement GO] [--out RUN.json]
    python -m combine from-bowling TARGET_PRACTICE.json DELIVERIES.json --block B --ball hard --player P00 --run 1
                                --date D --adult-checked-by NAME [--placement GO] [--out RUN.json]
    python -m combine board RUNS_FOLDER [--consent FOLDER] [--owner P00] [--drill ID ...] [--allow-untested]
                                [--include-entered] [--out FOLDER]
    python -m combine card RUNS_FOLDER --player P07 [--consent FOLDER] [--owner P00] [--out FOLDER]
    python -m combine demo [--players 40] [--seed 0] [--out FOLDER]   a MOCK pool for every drill

Outputs go to data/processed/combine/ unless --out says otherwise (git-ignored); a file is never overwritten,
the new one gets a -2, -3 ... suffix. Exit codes: 0 done, 1 a run did not count (check, from-hits, from-serves,
from-bowling), 2 a bad request.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from combine import board as bd
from combine import consent as cs
from combine import drills as dr
from combine import page, readers, runs, sim
from combine.guards import GuardError

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "processed" / "combine"
ERRORS = (dr.DrillError, runs.RunError, readers.ReaderError, cs.ConsentError, bd.BoardError, GuardError, OSError)


def _new(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return path
    for i in range(2, 1000):
        p = path.with_name(f"{path.stem}-{i}{path.suffix}")
        if not p.exists():
            return p
    raise OSError(f"too many files named like {path}")


def _write(path: Path, text: str) -> Path:
    p = _new(path)
    p.write_text(text, encoding="utf-8")
    print(f"wrote {p}")
    return p


def _json(obj: Any) -> str:
    return json.dumps(obj, indent=1, allow_nan=False) + "\n"


def cmd_drills(a: argparse.Namespace) -> int:
    for d in dr.load().values():
        if a.sport and d.sport != a.sport:
            continue
        print(f"{d.id}  {d.title}  [{d.status}]")
        print(f"  {d.what}")
        print(f"  film: {d.view}, at least {d.fps_min:g} fps; kit: {', '.join(d.kit)}; "
              f"{d.reps} {d.load_unit} count, at most {d.max_reps_per_day} a day")
        for m in d.measures:
            print(f"  - {m.id}{' (main)' if m.main else ''}: {m.name}, {m.unit}, {m.kind}, {m.better} is better"
                  f"{' (typed in from a device)' if runs.entered(m) else ''}")
        for s in d.safety:
            print(f"  safety: {s}")
        print()
    return 0


def cmd_template(a: argparse.Namespace) -> int:
    print(_json(runs.template(dr.get(a.drill), a.player, a.label)), end="")
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    drills, bad = dr.load(), 0
    checks = bd.checked([runs.read(p) for p in a.runs], drills)
    for path, c in zip(a.runs, checks):
        print(f"{path}: {'counts' if c.ok else 'does NOT count'} ({len(c.counted)} reps counted)")
        for p in c.problems:
            print(f"  problem: {p}")
        for n in c.notes:
            print(f"  note: {n}")
        for mid, why in c.not_measured.items():
            print(f"  not measured: {mid} ({why})")
        bad += not c.ok
    return 1 if bad else 0


def _box(text: str | None) -> readers.Box:
    if not text:
        return readers.Box()
    try:
        v = [float(x) for x in text.split(",")]
    except ValueError as exc:
        raise readers.ReaderError("--box is X,Y or X,Y,HALF_WIDTH,HALF_HEIGHT in metres") from exc
    if len(v) not in (2, 4) or any(x <= 0 for x in v):
        raise readers.ReaderError("--box is X,Y or X,Y,HALF_WIDTH,HALF_HEIGHT in metres, all above zero")
    return readers.Box(*v)


def _save_run(run: dict[str, Any], out: str | None) -> int:
    c = bd.checked([run], dr.load())[0]
    path = Path(out) if out else OUT / "runs" / f"{run['player']}-{run['drill']}-run{run['run']}.json"
    _write(path, _json(run))
    print(f"{'counts' if c.ok else 'does NOT count'}: " + "; ".join(c.problems or c.notes or ["no notes"]))
    return 0 if c.ok else 1


def cmd_from_hits(a: argparse.Namespace) -> int:
    run = readers.from_hits(a.table, a.player, a.run, a.date, a.adult_checked_by, a.label, _box(a.box), a.block,
                            a.placement)
    return _save_run(run, a.out)


def cmd_from_serves(a: argparse.Namespace) -> int:
    radar = readers.read_radar(a.radar) if a.radar else None
    run = readers.from_serves(a.table, a.player, a.run, a.date, a.adult_checked_by, radar, a.placement)
    return _save_run(run, a.out)


def cmd_from_bowling(a: argparse.Namespace) -> int:
    run = readers.from_bowling(a.table, a.deliveries, a.block, a.player, a.run, a.date, a.adult_checked_by, a.ball,
                               a.placement)
    return _save_run(run, a.out)


def _drill_text(drills: dict[str, dr.Drill]) -> dict[str, str]:
    return {k: d.what for k, d in drills.items()}


def cmd_board(a: argparse.Namespace) -> int:
    drills = dr.load()
    for did in a.drill or []:
        dr.get(did, drills)
    b = bd.build(runs.read_folder(a.runs), drills, cs.read_folder(a.consent), set(a.owner or [cs.DEFAULT_OWNER]),
                 a.drill, a.allow_untested, a.include_entered)
    if not a.drill:
        b["drills"] = [d for d in b["drills"] if d["groups"]]
    out = Path(a.out) if a.out else OUT
    _write(out / "board.json", _json(b))
    _write(out / "board.html", page.board_html(b, _drill_text(drills)))
    return 0


def cmd_card(a: argparse.Namespace) -> int:
    drills = dr.load()
    all_runs = runs.read_folder(a.runs)
    records, owners = cs.read_folder(a.consent), set(a.owner or [cs.DEFAULT_OWNER])
    b = bd.build(all_runs, drills, records, owners)
    c = bd.card(a.player, all_runs, drills, b, records, owners)
    out = Path(a.out) if a.out else OUT
    _write(out / f"card-{a.player}.json", _json(c))
    _write(out / f"card-{a.player}.html", page.card_html(c))
    return 0


def demo(players: int = 40, seed: int = 0) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]],
                                                       dict[str, Any]]:
    """MOCK runs for every drill, MOCK consent and the board (nothing written)."""
    drills = dr.load()
    sports = list(dict.fromkeys(d.sport for d in drills.values()))
    if not 1 <= players <= 900 // len(sports) - 1:
        raise dr.DrillError(f"--players must be 1 to {900 // len(sports) - 1}")
    all_runs: list[dict[str, Any]] = []
    for i, d in enumerate(drills.values()):
        # each sport has its own players (the same players run a sport's drills): P001-..., P051-... and so on
        w = sim.make(d, players=players, retest=min(players, max(24, (3 * players) // 4)), seed=seed + i,
                     learn=players // 3 if d.coachability else 0, code_start=1 + sports.index(d.sport) * (
                         900 // len(sports)))
        all_runs += w.runs
        if i == 0:
            all_runs += sim.broken_runs(d, w.runs[0])
    broken = [r["player"] for r in all_runs if r["player"] in sim.BROKEN]
    codes = sorted({r["player"] for r in all_runs} - set(broken))
    records = {**sim.consent_records(codes), **sim.consent_records(sorted(set(broken)), without=0)}
    return all_runs, records, bd.build(all_runs, drills, records, set())


def cmd_demo(a: argparse.Namespace) -> int:
    drills = dr.load()
    all_runs, records, b = demo(a.players, a.seed)
    out = Path(a.out) if a.out else OUT / "demo"
    out = _new(out) if out.exists() and any(out.iterdir()) else out
    for r in all_runs:
        (out / "runs").mkdir(parents=True, exist_ok=True)
        (out / "runs" / f"{r['player']}-{r['drill']}-run{r['run']}.json").write_text(_json(r), encoding="utf-8")
    for code, rec in records.items():
        (out / "consent").mkdir(parents=True, exist_ok=True)
        (out / "consent" / f"{code}.json").write_text(_json(rec), encoding="utf-8")
    print(f"wrote {len(all_runs)} MOCK runs and {len(records)} MOCK consent records under {out}")
    _write(out / "board.json", _json(b))
    _write(out / "board.html", page.board_html(b, _drill_text(drills)))
    firsts = {}
    for r in all_runs:  # the first player of each sport with a ready drill
        d = drills[r["drill"]]
        if d.status == "ready" and d.sport not in firsts:
            firsts[d.sport] = r["player"]
    for player in firsts.values():
        c = bd.card(player, all_runs, drills, b, records, set())
        _write(out / f"card-{player}.json", _json(c))
        _write(out / f"card-{player}.html", page.card_html(c))
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m combine", description="Ghost Combine (report only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("drills", help="every drill card in plain words")
    s.add_argument("--sport")
    s.set_defaults(fn=cmd_drills)
    s = sub.add_parser("template", help="an empty run for a drill")
    s.add_argument("drill")
    s.add_argument("--player", default=cs.DEFAULT_OWNER)
    s.add_argument("--label", choices=runs.LABELS, default="MOCK", help="MEASURED only for a real session")
    s.set_defaults(fn=cmd_template)
    s = sub.add_parser("check", help="does each run count?")
    s.add_argument("runs", nargs="+")
    s.set_defaults(fn=cmd_check)
    for name, fn, help_ in (("from-hits", cmd_from_hits, "a squash.drive_box run from a hit table"),
                            ("from-serves", cmd_from_serves, "a tennis.serve_box run from a serve table"),
                            ("from-bowling", cmd_from_bowling, "a cricket.bowling_spell run from the bowling "
                             "target report")):
        s = sub.add_parser(name, help=help_)
        s.add_argument("table")
        if name == "from-bowling":
            s.add_argument("deliveries", help="the report's deliveries.json")
            s.add_argument("--block", required=True, help="the block aimed at the combine's zone")
            s.add_argument("--ball", required=True, help="hard, tennis ... (never compared with each other)")
        s.add_argument("--player", required=True)
        s.add_argument("--run", type=int, required=True)
        s.add_argument("--date", required=True)
        s.add_argument("--adult-checked-by", required=True, help="who checked the player is 18 or over")
        s.add_argument("--placement", choices=("GO", "MOVE"))
        s.add_argument("--out")
        if name == "from-hits":
            s.add_argument("--label", choices=runs.LABELS)
            s.add_argument("--box")
            s.add_argument("--block")
        elif name == "from-serves":
            s.add_argument("--radar", help="csv with serve_id,mps typed from the radar gun")
        s.set_defaults(fn=fn)
    for name, fn in (("board", cmd_board), ("card", cmd_card)):
        s = sub.add_parser(name)
        s.add_argument("runs")
        s.add_argument("--consent")
        s.add_argument("--owner", action="append")
        s.add_argument("--out")
        if name == "board":
            s.add_argument("--drill", action="append")
            s.add_argument("--allow-untested", action="store_true")
            s.add_argument("--include-entered", action="store_true")
        else:
            s.add_argument("--player", required=True)
        s.set_defaults(fn=fn)
    s = sub.add_parser("demo", help="a MOCK pool for every drill")
    s.add_argument("--players", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out")
    s.set_defaults(fn=cmd_demo)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        return int(a.fn(a))
    except ERRORS as exc:
        print(f"combine: {exc}", file=sys.stderr)
        return 2


__all__ = ["OUT", "demo", "main", "parser"]
