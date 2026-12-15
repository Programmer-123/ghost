"""The command: plan a session's phone placement, or check one placement measured on court. Owner: aryan.

    python -m placement plan [--out DIR] [--lenses 1x,0.5x,ipad] [--hfov 1x=64] [--max-behind 4.0]
    python -m placement check --lens 1x --from-forehand-wall 0.4 --behind-glass 4.0 --height 2.1 --yaw -24 --pitch -14

plan writes index.html and placement.json into --out (default data/processed/frontier/placement/). check prints
every requirement for one placement and exits 0 when it passes them all, 1 when it does not; --json writes the
record. Bad input exits 2. Everything is PREDICTED by a geometric model from ASSUMED inputs, and report only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from placement import io, reality, render, search
from placement.camera import focal_from_hfov
from placement.court import PLAYER_HEIGHT_M, W
from placement.evaluate import PlacementError, evaluate, make
from placement.lenses import ASSUMPTIONS, LENSES, MAX_BEHIND_GLASS_M


def _frame(text: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--frame takes WIDTHxHEIGHT, such as 1920x1080, not {text!r}") from exc
    return w, h


def _hfovs(items: list[str]) -> dict[str, float]:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        if k not in LENSES or not v:
            raise PlacementError(f"--hfov takes LENS=DEGREES with a lens of {', '.join(LENSES)}, not {it!r}")
        out[k] = float(v)
    return out


def fov_test_px(width: int, height: int, hfov: dict[str, float] | None = None) -> dict[str, int]:
    """Pixels between the two front corners seen square on from 8.00 m, per lens (the A1, A2, A4 checks)."""
    hf = {k: (hfov or {}).get(k, lens.hfov_deg) for k, lens in LENSES.items()}
    keys = {"1x": "px_1x", "0.5x": "px_05x", "ipad": "px_ipad"}
    return {keys[k]: int(round(focal_from_hfov(width, height, v) * W / 8.0)) for k, v in hf.items()}


def build_record(grid: search.Grid, n_top: int = 4) -> dict[str, Any]:
    plan = search.plan(grid, n_top)
    px = fov_test_px(grid.width, grid.height, grid.hfov)
    return {"tool": io.TOOL, "report_only": True, "label": "PREDICTED",
            "what": "phone placement planner: a pinhole model of planned placements, from ASSUMED inputs",
            "plan": plan, "dec11": reality.check(), "fov_test_px": px,
            "assumptions": [{**a, "check": a["check"].format(**px), "label": "ASSUMED"} for a in ASSUMPTIONS]}


def _print_report(rep: dict[str, Any]) -> None:
    w, f, z, b, ball = rep["wall"], rep["floor"], rep["zone"], rep["body"], rep["ball"]
    yes = {True: "yes", False: "NO"}
    print(f"  front wall map: {yes[w['solvable']]} ({w['n_in_frame']} of 6 marks"
          f"{'; ' + w['missing'] if w['missing'] else ''})")
    print(f"  floor map: {yes[f['solvable']]} ({f['n_in_frame']} of 14 floor points"
          f"{'; ' + f['missing'] if f['missing'] else ''}); floor seen to {f['floor_seen_to_z_m']} m")
    print(f"  landing zone 5 to 9 m, full width: {yes[z['all_in_view']]} ({z['n_in_view']} of {z['n_points']})")
    print(f"  whole body at contact: {yes[b['all_in_view']]} ({b['n_in_view']} of {b['n_points']} corners)")
    print(f"  ball at the front wall: {ball['px_at_target']} px ({ball['verdict']}); per frame "
          f"{ball['step_px_per_frame']['240']} px at 240 fps, {ball['step_px_per_frame']['60']} px at 60 fps")
    print(f"  spare margin {rep['margin_px']} px, aim slack {rep['aim_slack_deg']} deg; {rep['aim']['text']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m placement", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("plan", help="search placements and write the page and its JSON")
    pp.add_argument("--out", type=Path, default=io.DEFAULT_OUT)
    pp.add_argument("--lenses", default="1x,0.5x,ipad")
    pp.add_argument("--hfov", action="append", default=[], help="LENS=DEGREES, overrides a preset (repeatable)")
    pp.add_argument("--max-behind", type=float, default=MAX_BEHIND_GLASS_M)
    pp.add_argument("--top", type=int, default=4)
    pp.add_argument("--quick", action="store_true", help="a coarse grid (seconds, for a first look)")
    pc = sub.add_parser("check", help="judge one placement measured on court")
    pc.add_argument("--lens", default="1x")
    pc.add_argument("--hfov", type=float, default=None)
    pc.add_argument("--from-forehand-wall", type=float, required=True)
    where = pc.add_mutually_exclusive_group(required=True)
    where.add_argument("--from-front-wall", type=float)
    where.add_argument("--behind-glass", type=float)
    pc.add_argument("--height", type=float, required=True, help="the lens's height above the floor, m")
    pc.add_argument("--yaw", type=float, default=0.0, help="deg right of square to the front wall")
    pc.add_argument("--pitch", type=float, default=0.0, help="deg up (tilted down is negative)")
    pc.add_argument("--json", type=Path, default=None)
    for p in (pp, pc):
        p.add_argument("--frame", type=_frame, default=(1920, 1080), help="WIDTHxHEIGHT, landscape")
        p.add_argument("--hand", choices=("right", "left"), default="right")
        p.add_argument("--player-height", type=float, default=PLAYER_HEIGHT_M)
    a = ap.parse_args(argv)
    try:
        if not 1.0 <= a.player_height <= 2.3:
            raise PlacementError(f"--player-height must be 1.0 to 2.3 m, got {a.player_height}")
        if a.cmd == "check":
            pl = make(a.lens, from_forehand_m=a.from_forehand_wall, from_front_m=a.from_front_wall,
                      behind_glass_m=a.behind_glass, height_m=a.height, yaw_deg=a.yaw, pitch_deg=a.pitch,
                      hfov_deg=a.hfov, width=a.frame[0], height=a.frame[1], hand=a.hand)
            rep = evaluate(pl, player_height_m=a.player_height)
            print(f"placement check (PREDICTED, report only): {'PASSES' if rep['passes_all'] else 'DOES NOT PASS'}")
            _print_report(rep)
            if a.json is not None:
                print(f"wrote {io.write_json(a.json, {'tool': io.TOOL, **rep})}")
            return 0 if rep["passes_all"] else 1
        lenses = tuple(s.strip() for s in a.lenses.split(",") if s.strip())
        bad = [k for k in lenses if k not in LENSES]
        if bad or not lenses:
            raise PlacementError(f"--lenses takes a comma list of {', '.join(LENSES)}, got {a.lenses!r}")
        if not 0.0 <= a.max_behind <= 10.0 or not 1 <= a.top <= 10:
            raise PlacementError("--max-behind must be 0 to 10 m and --top 1 to 10")
        kw = dict(lenses=lenses, hfov=_hfovs(a.hfov), width=a.frame[0], height=a.frame[1], hand=a.hand,
                  player_height_m=a.player_height, max_behind_m=a.max_behind)
        grid = search.small_grid(**kw) if a.quick else search.Grid(**kw)
        if grid.width < grid.height:
            raise PlacementError("--frame must be landscape (width at least height)")
        rec = build_record(grid, a.top)
        html_path, json_path = io.write_page(a.out, render.page(rec), rec)
        plan = rec["plan"]
        print(f"placement plan (PREDICTED, report only): {plan['n_passing']} of {plan['n_spots']} spots pass")
        for rep in plan["top"]:
            print(f"{rep['rank']}. {rep['instructions']}")
            print(f"   ball {rep['ball']['px_at_target']} px at the wall; spare {rep['margin_px']} px "
                  f"(aim slack {rep['aim_slack_deg']} deg); gives up: {'; '.join(rep['gives_up']) or 'nothing listed'}")
        print(f"wrote {html_path}\nwrote {json_path}")
        return 0
    except (PlacementError, io.OutputError, ValueError) as exc:
        print(f"placement: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
