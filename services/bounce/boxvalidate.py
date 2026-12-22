"""The box count's MOCK bars (BOXCOUNT_BARS.md M1 to M6, G1, and P2 on the same balls). Owner: aryan.

    python -m bounce.boxvalidate run --out <folder> [--workers 4]     (the registered run: writes one json per set)
    python -m bounce.boxvalidate bars --out <folder>                  (the bar table from those files)

Everything here is MOCK (boxsynth.py's worlds). The seeds below were fixed in this file before the run (the commit
that adds this file comes before any result of the run), and so were every constant of the count; no constant is
tuned on this run. The box is the coach page's after PR #195 (straight drive standard 7.14 to 8.64 m from the front
wall). A first run on the old box (6.2 to 8.2 m) was started at commit 2edd893 with these seeds and stopped by the
builder when the box moved, with 0 sets finished: no result of it exists. The same seeds were kept. A set is 40
balls at the recommended placement (boxsynth.RECOMMENDED, moved by the world's tripod errors), counted exactly as
`python -m bounce.box count` counts a clip (box.count_balls: the sound's wall moments, the finder, the box map and
the call). Each call is matched to the simulated ball by its wall sound (MATCH_S); a
simulated ball with no call is a ball the count dropped (none should be), and a call with no ball is a phantom.

M6 judges the same found bounce pixels three ways: the 4 tape corners alone (the count's map), the corners and the
side wall edge clicks in one least-squares homography, and a full clicked court map (bounce's own floor map from the
court's painted points in view) with the coach's box at its plan place (the tape is not used).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SEEDS = {"tidy": list(range(7001, 7026)), "messy": list(range(8001, 8026))}  # registered: 25 sets per world
N_BALLS = 40
MATCH_S = 0.010
NEAR_EDGE_M = 0.10
SOUND_C = 343.0


def _truth(bs: Any) -> list[dict[str, Any]]:
    C = bs.cam.C
    out = []
    for b in bs.balls:
        out.append({"ball": b.k + 1, "kind": b.flight.kind, "truth": "IN" if b.truth_in else "OUT",
                    "edge_m": round(float(b.truth_edge_m), 4), "hidden_near": bool(b.hidden_near),
                    "hidden": bool(b.hidden), "in_view": bool(b.in_view),
                    "t_wall_heard": float(b.t_wall + np.linalg.norm(b.flight.wall_point - C) / SOUND_C),
                    "t_racket_heard": float(b.t_hit + np.linalg.norm(b.contact - C) / SOUND_C)})
    return out


def _other_maps(bs: Any, bm: Any, calls: list[Any]) -> dict[str, list[str | None]]:
    """M6: each found bounce judged through the two other maps (module doc)."""
    from bounce import boxcall, boxmap

    plan = bm.plan
    out: dict[str, list[str | None]] = {"corners_and_edge": [], "court_map": []}
    try:
        He = boxmap.fit_h_with_edge(bm.box, bm.H)
    except Exception:  # noqa: BLE001 - a failed fit is reported as no call through that map
        He = None
    try:
        fm = boxmap.court_map(bs.court_clicks, bs.cam.width, bs.cam.height, None)
    except Exception:  # noqa: BLE001
        fm = None
    for c in calls:
        if c.bounce_px is None or c.sd_x_m is None:
            out["corners_and_edge"].append(None)
            out["court_map"].append(None)
            continue
        px = np.array([c.bounce_px], float)
        if He is not None:
            xz = bm.floor_of(px, H=He)[0]
            out["corners_and_edge"].append(boxcall.decide(plan.from_forehand(float(xz[0])), float(xz[1]),
                                                          c.sd_x_m, c.sd_z_m, plan.lo_m, plan.hi_m, plan.near_m,
                                                          plan.far_m, plan.on_wall)[0])
        else:
            out["corners_and_edge"].append(None)
        if fm is not None:
            xz = boxmap.court_floor_of(fm, px)[0]
            sd_map = fm.pixel_sd_m(px)[0]
            sx, sz = (math.hypot(a, b) for a, b in zip((c.sd_x_m, c.sd_z_m), sd_map))
            out["court_map"].append(boxcall.decide(plan.from_forehand(float(xz[0])), float(xz[1]), sx, sz,
                                                   plan.lo_m, plan.hi_m, plan.near_m, plan.far_m, plan.on_wall)[0]
                                    if np.all(np.isfinite(xz)) else None)
        else:
            out["court_map"].append(None)
    return out


def run_set(world: str, seed: int, out_dir: str) -> dict[str, Any]:
    """One registered set, written to <out_dir>/<world>-<seed>.json."""
    from bounce import box as bxc
    from bounce import boxmap
    from bounce import boxsynth as bx

    t0 = time.time()
    path = Path(out_dir) / f"{world}-{seed}.json"
    bs = bx.make_set(seed, bx.WORLDS[world], bx.RECOMMENDED, n_balls=N_BALLS)
    rec: dict[str, Any] = {"label": "MOCK", "report_only": True, "world": world, "seed": seed,
                           "setup": bs.setup.words(), "truth": _truth(bs)}
    try:
        bm = boxmap.build(bs.box)
    except boxmap.BoxMapError as exc:
        rec["refused"] = str(exc)
        path.write_text(json.dumps(rec, indent=1))
        return rec
    clock = bx.set_clock(bs)
    calls, sounds, info = bxc.count_balls(None, clock, bx.set_audio(bs), bs.box, bm,
                                          bx.set_reader(bx.Renderer(bs), clock))
    rec["calls"] = [c.row() for c in calls]
    rec["sounds"] = [s.row() for s in sounds]
    rec["m6"] = _other_maps(bs, bm, calls)
    rec["box_map"] = bm.describe()
    rec["wall_moments"] = info["wall_moments"]
    rec["seconds"] = round(time.time() - t0, 1)
    path.write_text(json.dumps(rec, indent=1, default=float))
    return rec


def _run_one(args: tuple[str, int, str]) -> str:
    world, seed, out = args
    if (Path(out) / f"{world}-{seed}.json").exists():
        return f"{world}-{seed} already done"
    import cv2

    cv2.setNumThreads(1)  # speed only: one worker per core (OpenCV's own threads are not OMP_NUM_THREADS's)
    try:
        r = run_set(world, seed, out)
    except Exception as exc:  # noqa: BLE001 - one set's crash is written down and the run goes on
        (Path(out) / f"{world}-{seed}.error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
        return f"{world}-{seed} FAILED {type(exc).__name__}: {exc}"
    return f"{world}-{seed} done in {r.get('seconds')} s"


def run(out: str, workers: int = 4) -> None:
    import multiprocessing as mp

    Path(out).mkdir(parents=True, exist_ok=True)
    jobs = [(w, SEEDS[w][i], out) for i in range(len(SEEDS["tidy"])) for w in SEEDS]  # tidy and messy in turn
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with mp.get_context("spawn").Pool(workers) as pool:
        for msg in pool.imap_unordered(_run_one, jobs):
            print(msg, flush=True)


# ---- the bars --------------------------------------------------------------------------------------------------------


def match(rec: dict[str, Any]) -> tuple[list[dict[str, Any] | None], int]:
    """Each simulated ball's call (None: dropped), and the number of phantom calls."""
    truth = rec["truth"]
    calls = rec.get("calls", [])
    used: set[int] = set()
    got: list[dict[str, Any] | None] = []
    for t in truth:
        best, bd = None, MATCH_S
        for i, c in enumerate(calls):
            if i in used:
                continue
            if c["t_wall_s"] is not None:
                d = abs(c["t_wall_s"] - t["t_wall_heard"])
            else:
                s = rec["sounds"][i]
                d = abs((s.get("t_racket_s") or -9.0) - t["t_racket_heard"])
            if d <= bd:
                best, bd = i, d
        if best is not None:
            used.add(best)
            got.append({**calls[best], "_i": best})
        else:
            got.append(None)
    return got, len(calls) - len(used)


def world_bars(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n_sets = len(recs)
    balls = decided = right = 0
    in_range = narrow = dropped = phantom = refused = 0
    near = {"n": 0, "right": 0, "unsure": 0, "not_seen": 0, "wrong": 0}
    m6 = {k: {"decided": 0, "right": 0, "changed": 0} for k in ("corners", "corners_and_edge", "court_map")}
    why: dict[str, int] = {}
    hidden_near = hidden_at = lost = 0
    widths = []
    checks = {"side_wall": 0, "service_line": 0}
    for rec in recs:
        truth = rec["truth"]
        balls += len(truth)
        if "refused" in rec:
            refused += 1
            continue
        got, ph = match(rec)
        phantom += ph
        bmd = rec.get("box_map", {})
        checks["side_wall"] += bool(bmd.get("side_wall_check", {}).get("passed"))
        checks["service_line"] += bool(bmd.get("service_line_check", {}).get("passed"))
        calls = rec["calls"]
        k = {c: sum(1 for x in calls if x["call"] == c) for c in ("IN", "OUT", "UNSURE", "NOT SEEN")}
        lo, hi = k["IN"], k["IN"] + k["UNSURE"] + k["NOT SEEN"]
        n_in = sum(1 for t in truth if t["truth"] == "IN")
        in_range += lo <= n_in <= hi
        narrow += (hi - lo) <= 4
        widths.append(hi - lo)
        for t, c in zip(truth, got):
            hidden_near += t["hidden_near"]
            hidden_at += t["hidden"] and t["in_view"]
            if c is None:
                dropped += 1
                continue
            if c["call"] == "NOT SEEN":
                w = c["why"].split(" (")[0].split(":")[0]
                why[w] = why.get(w, 0) + 1
                lost += w.startswith("ball lost")
            if c["call"] in ("IN", "OUT"):
                decided += 1
                right += c["call"] == t["truth"]
            if abs(t["edge_m"]) <= NEAR_EDGE_M:
                near["n"] += 1
                near["right"] += c["call"] == t["truth"]
                near["unsure"] += c["call"] == "UNSURE"
                near["not_seen"] += c["call"] == "NOT SEEN"
                near["wrong"] += c["call"] in ("IN", "OUT") and c["call"] != t["truth"]
            for name in m6:
                call = c["call"] if name == "corners" else rec["m6"][name][c["_i"]]
                if c["call"] == "NOT SEEN" or call is None:
                    continue
                if call in ("IN", "OUT"):
                    m6[name]["decided"] += 1
                    m6[name]["right"] += call == t["truth"]
                m6[name]["changed"] += call != c["call"]
    return {"sets": n_sets, "balls": balls, "decided": decided, "right": right, "in_range_sets": in_range,
            "narrow_sets": narrow, "range_widths": widths, "dropped": dropped, "phantom": phantom,
            "refused_sets": refused, "near_edge": near, "m6": m6, "not_seen_why": why,
            "hidden_near": hidden_near, "hidden_at_bounce": hidden_at, "lost_before_bounce": lost, "checks": checks}


def pct(a: float, b: float) -> str:
    return "n/a" if not b else f"{100.0 * a / b:.1f}%"


def bars_text(out: str) -> str:
    recs: dict[str, list[dict[str, Any]]] = {w: [] for w in SEEDS}
    for w in SEEDS:
        for s in SEEDS[w]:
            p = Path(out) / f"{w}-{s}.json"
            if p.exists():
                recs[w].append(json.loads(p.read_text()))
    lines = ["MOCK box count bars (bounce.boxvalidate; BOXCOUNT_BARS.md wording; MOCK, report_only)"]
    for w, rr in recs.items():
        if not rr:
            lines.append(f"{w}: no sets yet")
            continue
        b = world_bars(rr)
        m1 = b["right"] / b["decided"] if b["decided"] else 0.0
        m2 = b["decided"] / b["balls"] if b["balls"] else 0.0
        m3 = b["in_range_sets"] / b["sets"]
        m4 = b["narrow_sets"] / b["sets"]
        ne = b["near_edge"]
        lines += [
            f"{w}: {b['sets']} sets, {b['balls']} balls; dropped {b['dropped']}, phantom {b['phantom']}, refused "
            f"sets {b['refused_sets']}; map checks passed: side wall {b['checks']['side_wall']}, service line "
            f"{b['checks']['service_line']} of {b['sets'] - b['refused_sets']} counted sets",
            f"  M1 of IN/OUT calls, share matching truth >= 97%: {pct(b['right'], b['decided'])} "
            f"({b['right']} of {b['decided']}) {'PASS' if m1 >= 0.97 else 'FAIL'}",
            f"  M2 IN + OUT >= 85% of balls: {pct(b['decided'], b['balls'])} ({b['decided']} of {b['balls']}) "
            f"{'PASS' if m2 >= 0.85 else 'FAIL'}",
            f"  M3 true IN count inside RANGE in >= 95% of sets: {pct(b['in_range_sets'], b['sets'])} "
            f"({b['in_range_sets']} of {b['sets']}) {'PASS' if m3 >= 0.95 else 'FAIL'}",
            f"  M4 RANGE <= 4 wide in >= 90% of sets: {pct(b['narrow_sets'], b['sets'])} ({b['narrow_sets']} of "
            f"{b['sets']}; widths {sorted(b['range_widths'])}) {'PASS' if m4 >= 0.90 else 'FAIL'}",
            f"  M5 (REPORT) balls within 10 cm of an edge: {ne['n']}; right {pct(ne['right'], ne['n'])}, unsure "
            f"{pct(ne['unsure'], ne['n'])}, not seen {pct(ne['not_seen'], ne['n'])}, wrong {pct(ne['wrong'], ne['n'])}",
            "  M6 (REPORT) the same found bounces judged three ways (the count uses the 4 corners):"]
        for name, m in b["m6"].items():
            lines.append(f"    {name}: decided {m['decided']}, right {pct(m['right'], m['decided'])}, calls changed "
                         f"from the count's {m['changed']}")
        lines.append(f"  NOT SEEN why: {b['not_seen_why']}")
        lines.append(f"  P2 on these balls: the player hides the bounce point {pct(b['hidden_at_bounce'], b['balls'])}"
                     f", the ball at some moment 0.15 s before to 0.05 s after it {pct(b['hidden_near'], b['balls'])}"
                     f"; lost before a bounce {pct(b['lost_before_bounce'], b['balls'])}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bounce.boxvalidate", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=4)
    b = sub.add_parser("bars")
    b.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.out, a.workers)
    print(bars_text(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
