"""The command: plan a session's phone placement, or check one placement measured on court. Owner: aryan.

    python -m placement plan [--out DIR] [--lenses 1x,0.5x,ipad] [--hfov 1x=64] [--max-behind 4.0]
    python -m placement plan --no-glass --zone forehand-half --frame 3840x2160 --chosen 0.5x --compare-frame 1920x1080
    python -m placement check --lens 1x --from-forehand-wall 0.4 --behind-glass 4.0 --height 2.1 --yaw -24 --pitch -14
    python -m placement cover --points FILE.json

plan writes index.html and placement.json into --out (default data/processed/frontier/placement/). check prints
every requirement for one placement and exits 0 when it passes them all, 1 when it does not; --json writes the
record. Bad input exits 2. Everything is PREDICTED by a geometric model from ASSUMED inputs, and report only.
--no-glass searches on court only (a back wall with no glass), with the wide aim grid (--wide-aim: yaw to 60 deg,
tilt to 55 deg down). --zone forehand-half requires the landing zone's forehand half, not the full width. --chosen
LENS leads the page with that lens's best placement and on-court steps. --compare-frame adds a second frame's
search as context. Without these the plan is the same as before. cover (cover.py) prints, as JSON, which of a
caller's court points each given placement sees: for target mode, which runs it as a command (nothing imports
placement).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from placement import cover as cv
from placement import io, reality, render, search
from placement.camera import focal_from_hfov
from placement.court import PLAYER_HEIGHT_M, W
from placement.evaluate import PlacementError, evaluate, make
from placement.lenses import LENSES, MAX_BEHIND_GLASS_M, assumptions_for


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


def _brief(rep: dict[str, Any] | None) -> dict[str, Any] | None:
    """A top placement in a few numbers, for a second frame's context."""
    if rep is None:
        return None
    return {"rank": rep["rank"], "lens": rep["placement"]["lens"], "where": rep["placement"]["where"],
            "instructions": rep["instructions"], "ball_px": rep["ball"]["px_at_target"],
            "ball_verdict": rep["ball"]["verdict"],
            "margin_px": rep["margin_px"], "aim_slack_deg": rep["aim_slack_deg"], "passes_all": rep["passes_all"]}


def build_record(grid: search.Grid, n_top: int = 4, compare: tuple[int, int] | None = None) -> dict[str, Any]:
    plan = search.plan(grid, n_top)
    px = fov_test_px(grid.width, grid.height, grid.hfov)
    fmt = {**px, "k_px": int(round(0.4 * grid.width))}  # 2 atan(0.4 W / P): W / 2 x 6.40 m / 8.00 m
    rows = assumptions_for(grid.width, grid.height, grid.glass, grid.zone)
    rec = {"tool": io.TOOL, "report_only": True, "label": "PREDICTED",
           "what": "phone placement planner: a pinhole model of planned placements, from ASSUMED inputs",
           "plan": plan, "dec11": reality.check(), "fov_test_px": px,
           "assumptions": [{**a, "check": a["check"].format(**fmt), "label": "ASSUMED"} for a in rows]}
    if compare is not None:
        other = search.plan(replace(grid, width=compare[0], height=compare[1]), n_top)
        ch = other["chosen"]
        rec["compare"] = {"label": "PREDICTED", "frame": list(compare), "n_spots": other["n_spots"],
                          "n_passing": other["n_passing"], "by_lens": other["by_lens"],
                          "top": [_brief(r) for r in other["top"]],
                          "chosen": None if ch is None else {**{k: v for k, v in ch.items() if k != "report"},
                                                             "report": _brief(ch["report"])}}
    return rec


def _print_report(rep: dict[str, Any]) -> None:
    w, f, z, b, ball = rep["wall"], rep["floor"], rep["zone"], rep["body"], rep["ball"]
    yes = {True: "yes", False: "NO"}
    print(f"  front wall map: {yes[w['solvable']]} ({w['n_in_frame']} of 6 marks"
          f"{'; ' + w['missing'] if w['missing'] else ''})")
    print(f"  floor map: {yes[f['solvable']]} ({f['n_in_frame']} of 14 floor points"
          f"{'; ' + f['missing'] if f['missing'] else ''}); floor seen to {f['floor_seen_to_z_m']} m")
    half = z["requirement"] == "forehand half"
    print(f"  landing zone 5 to 9 m, full width{'' if half else ' (required)'}: {yes[z['all_in_view']]} "
          f"({z['n_in_view']} of {z['n_points']})")
    if half:
        print(f"  landing zone 5 to 9 m, forehand half (required): {yes[z['forehand_half_in_view']]} "
              f"({z['n_half_in_view']} of {z['n_half_points']})")
    print(f"  whole body at contact: {yes[b['all_in_view']]} ({b['n_in_view']} of {b['n_points']} corners)")
    step = (f"{ball['step_px_per_frame']['60']} px at 60 fps (no 240 fps)" if rep["placement"]["width"] > 1920
            else f"{ball['step_px_per_frame']['240']} px at 240 fps, {ball['step_px_per_frame']['60']} px at 60 fps")
    print(f"  ball at the front wall: {ball['px_at_target']} px ({ball['verdict']}); per frame {step}")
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
    pp.add_argument("--no-glass", action="store_true", help="no glass back wall: search on court only (wide aim)")
    pp.add_argument("--wide-aim", action="store_true", help="search yaw -60 to 60 deg and pitch -55 to 10 deg")
    pp.add_argument("--chosen", default=None, help="a lens to lead the page with: the setup you chose")
    pp.add_argument("--compare-frame", type=_frame, default=None, help="WIDTHxHEIGHT searched too, as context")
    pc = sub.add_parser("check", help="judge one placement measured on court")
    pc.add_argument("--lens", default="1x")
    pc.add_argument("--hfov", type=float, default=None)
    side = pc.add_mutually_exclusive_group(required=True)
    side.add_argument("--from-forehand-wall", type=float)
    side.add_argument("--from-backhand-wall", type=float, help="instead of --from-forehand-wall")
    where = pc.add_mutually_exclusive_group(required=True)
    where.add_argument("--from-front-wall", type=float)
    where.add_argument("--behind-glass", type=float)
    pc.add_argument("--height", type=float, required=True, help="the lens's height above the floor, m")
    pc.add_argument("--yaw", type=float, default=0.0, help="deg right of square to the front wall")
    pc.add_argument("--pitch", type=float, default=0.0, help="deg up (tilted down is negative)")
    pc.add_argument("--json", type=Path, default=None)
    pv = sub.add_parser("cover", help="print which of a caller's court points each placement sees (JSON)")
    pv.add_argument("--points", required=True, help="the request: a JSON file, or - for standard input")
    for p in (pp, pc):
        p.add_argument("--frame", type=_frame, default=(1920, 1080), help="WIDTHxHEIGHT, landscape")
        p.add_argument("--hand", choices=("right", "left"), default="right")
        p.add_argument("--player-height", type=float, default=PLAYER_HEIGHT_M)
        p.add_argument("--zone", choices=("full", "forehand-half"), default="full",
                       help="the landing zone that must be in view: full width (default) or the forehand half")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "cover":
            text = sys.stdin.read() if a.points == "-" else Path(a.points).expanduser().read_text(encoding="utf-8")
            print(json.dumps(cv.cover(cv.read_request(text))))
            return 0
        if not 1.0 <= a.player_height <= 2.3:
            raise PlacementError(f"--player-height must be 1.0 to 2.3 m, got {a.player_height}")
        if a.cmd == "check":
            fh = a.from_forehand_wall if a.from_forehand_wall is not None else W - a.from_backhand_wall
            pl = make(a.lens, from_forehand_m=fh, from_front_m=a.from_front_wall,
                      behind_glass_m=a.behind_glass, height_m=a.height, yaw_deg=a.yaw, pitch_deg=a.pitch,
                      hfov_deg=a.hfov, width=a.frame[0], height=a.frame[1], hand=a.hand)
            rep = evaluate(pl, player_height_m=a.player_height, zone=a.zone)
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
        if a.chosen is not None and a.chosen not in lenses:
            raise PlacementError(f"--chosen must be one of the searched lenses ({', '.join(lenses)}), got {a.chosen!r}")
        kw: dict[str, Any] = dict(lenses=lenses, hfov=_hfovs(a.hfov), width=a.frame[0], height=a.frame[1],
                                  hand=a.hand, player_height_m=a.player_height, max_behind_m=a.max_behind,
                                  glass=not a.no_glass, zone=a.zone, chosen=a.chosen)
        if a.no_glass or a.wide_aim:
            kw.update(search.QUICK_WIDE_AIM if a.quick else {"yaws": search.YAWS_WIDE,
                                                             "pitches": search.PITCHES_STEEP})
        grid = search.small_grid(**kw) if a.quick else search.Grid(**kw)
        for w_, h_ in [(grid.width, grid.height)] + ([a.compare_frame] if a.compare_frame else []):
            if w_ < h_ or w_ < 64 or h_ < 64:
                raise PlacementError("--frame and --compare-frame must be landscape (width at least height)")
        rec = build_record(grid, a.top, a.compare_frame)
        html_path, json_path = io.write_page(a.out, render.page(rec), rec)
        plan = rec["plan"]
        print(f"placement plan (PREDICTED, report only): {plan['n_passing']} of {plan['n_spots']} spots pass"
              f"{'' if grid.glass else ', on court only (no glass)'}; landing zone: {plan['grid']['zone_words']}")
        ch = plan["chosen"]
        if ch is not None:
            print(f"chosen {ch['lens']}: " + (ch["report"]["instructions"] if ch["report"] else
                                              f"no spot passes (closest miss {ch['closest_miss_margin_px']} px)"))
        for rep in plan["top"]:
            print(f"{rep['rank']}. {rep['instructions']}")
            print(f"   ball {rep['ball']['px_at_target']} px at the wall; spare {rep['margin_px']} px "
                  f"(aim slack {rep['aim_slack_deg']} deg); gives up: {'; '.join(rep['gives_up']) or 'nothing listed'}")
        print(f"wrote {html_path}\nwrote {json_path}")
        return 0
    except OSError as exc:
        print(f"placement: cannot read the points file ({exc})", file=sys.stderr)
        return 2
    except (PlacementError, io.OutputError, ValueError) as exc:
        print(f"placement: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
