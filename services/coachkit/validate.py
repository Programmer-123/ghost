"""validate: the registered MOCK bars and the report rows of coachkit. Owner: aryan.

`python -m coachkit validate --synthetic [--seed-set K] [--json PATH]` builds simulated shots on validate seeds (set 0
is the registered run), hands the reader only the samples, and scores it against the truth. The bar numbers are in
BARS, were written down in docs/frontier/COACHKIT.md on 21 Dec 2026 before the first run on validate seeds, and a
test pins the two together. A bar that fails prints FAIL; no number moves to rescue it. Everything here is MOCK.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from . import core, join, parts, report, scene, speed

WITHIN = 0.03
BARS = {  # id: (what, kind, bar)
    "T1": ("tennis, tidy world: read within 3% / all hits", "min", 0.90),
    "T2": ("tennis, tidy world: wrong by more than 3% / hits read", "max", 0.02),
    "T3": ("tennis, tidy world: truth within 2 SD of the reading / hits read", "min", 0.90),
    "T4": ("tennis, tidy world: a speed given for a swing with no ball / swings", "max", 0.02),
    "G1": ("golf bay with a net at 3 m: read within 3% / all hits", "min", 0.90),
    "M1": ("tennis, messy world: read within 3% / all hits", "min", 0.90),
    "M2": ("tennis, messy world: wrong by more than 3% / hits read", "max", 0.05),
    "J1": ("matching, hand-fed rhythm: right pairs / pairs there to find", "min", 0.95),
    "J2": ("matching, both rhythms: wrong pairs / pairs made", "max", 0.01),
    "R1": ("report: BETTER said when nothing changed / sessions", "max", 0.05),
}
MID_TENNIS, MID_GOLF = -35.0, -23.3  # the middle guess for each ball at 24.2 GHz (dBsm), from mie.spread
SIZES = {"tennis": 300, "swing": 200, "golf": 200, "curve": 100, "join": 40, "report": 1000}
SKIPS = ("a real radar: its true sensitivity, its start-up, its trigger timing and its own faults",
         "a real ball: how much a tennis ball reflects is worked out from assumed rubber and felt, not measured",
         "rain, a wet ball, metal fences and nets that ring, a person stepping in front of the box",
         "the sound trigger on a real court")


def _shot(job: tuple) -> tuple:
    """(true speed, read speed, sd, fastest line-of-sight speed, why)."""
    radar, stand, ball, world, rcs, hit, reach, place = job
    session = core.rng_for("validate", *place[:-1], place[-1] // 10, 1)
    kd = ball.k_drag * math.exp(session.normal(0.0, world.drag_sd))
    aim = float(session.normal(0.0, world.aim_sd))
    s = scene.shoot(radar, stand, ball, world, core.rng_for("validate", *place, 2), rcs, kd, aim, hit)
    r = speed.read(s.iq, radar, ball, stand, reach_m=reach)
    return s.speed, r.speed, r.sd, r.raw_peak, r.why


def shots(pool: Any, n: int, place: tuple[int, ...], radar: parts.Radar, stand: parts.Stand, ball: parts.Ball,
          world: scene.World, rcs: float, hit: bool = True, reach: float | None = None) -> dict[str, float]:
    got = pool.map(_shot, [(radar, stand, ball, world, rcs, hit, reach, (*place, i)) for i in range(n)], chunksize=8)
    read = [g for g in got if g[1] is not None]
    out: dict[str, float] = {"n": n, "read": len(read), "read_share": len(read) / n}
    if hit:
        err = np.array([g[1] / g[0] - 1.0 for g in read])
        z = np.array([(g[1] - g[0]) / g[2] for g in read])
        raw = np.array([g[3] / g[0] - 1.0 for g in read])
        k = max(len(read), 1)
        out.update(within=float(np.sum(np.abs(err) <= WITHIN)) / n, wrong=float(np.sum(np.abs(err) > WITHIN)) / k,
                   covered=float(np.sum(np.abs(z) <= 2.0)) / k, plain=float(np.sum(np.abs(raw) <= WITHIN)) / n,
                   median_abs_pct=100.0 * float(np.median(np.abs(err))) if len(err) else math.nan,
                   p90_abs_pct=100.0 * float(np.percentile(np.abs(err), 90)) if len(err) else math.nan)
    return out


def _rhythm(rng: np.random.Generator, even: bool, n: int = 60) -> tuple[int, int, int, bool]:
    """(right pairs, wrong pairs, pairs there to find, refused) on one simulated session of two lists."""
    gaps = 3.0 + rng.normal(0.0, 0.05, n) if even else rng.uniform(2.5, 7.0, n)
    t = np.cumsum(gaps)
    off, gain = float(rng.uniform(-4000, 4000)), 1.0 + float(rng.normal(0.0, 6e-5))
    lists = []
    for own in (t + rng.normal(0.0, 0.004, n), off + gain * t + rng.normal(0.0, 0.008, n)):
        keep = rng.random(n) > 0.08
        extra = rng.uniform(own[0], own[-1], 3)
        names = [i for i in range(n) if keep[i]] + [-1] * 3
        lists.append((np.concatenate([own[keep], extra]), names))
    (a, na), (b, nb) = lists
    m = join.match([float(x) for x in a], [float(x) for x in b])
    right = sum(na[i] == nb[j] and na[i] >= 0 for i, j in m.pairs)
    return right, len(m.pairs) - right, len(({*na} & {*nb}) - {-1}), not m.ok


def _nothing_changed(rng: np.random.Generator, n: int = 40) -> str:
    p = float(rng.uniform(0.2, 0.7))
    rows = []
    for name in ("before", "after"):
        for _ in range(n):
            inside = rng.random() < p
            rows.append({"set": name, "player": "", "label": core.MOCK, "speed_mps": float(rng.normal(30.0, 2.0)),
                         "landing_x_m": 0.0, "landing_y_m": 1.0 if inside else 6.0, "landing_unc_m": 0.05})
    return report.compare(rows, report.TARGETS["deep"])["verdict"]


def line(cid: str, value: float, n: int) -> dict[str, Any]:
    what, kind, bar = BARS[cid]
    ok = math.isfinite(value) and (value >= bar if kind == "min" else value <= bar)
    return {"id": cid, "status": core.PASS if ok else core.FAIL, "label": core.MOCK, "what": what,
            "value": round(value, 4), "bar": f"{'at least' if kind == 'min' else 'at most'} {100 * bar:.0f}%", "n": n}


def synthetic(seed_set: int = 0, json_path: str | None = None, sizes: dict[str, int] | None = None,
              quiet: bool = False) -> int:
    t0 = time.monotonic()
    z = {**SIZES, **(sizes or {})}
    k = int(seed_set)
    tennis, golf = parts.BALLS["tennis"], parts.BALLS["golf"]
    ts, gs = parts.TENNIS_STAND, parts.GOLF_STAND
    lines, rep = [], []

    def say(text: str) -> None:
        if not quiet:
            print(text, flush=True)

    def bar(cid: str, value: float, n: int) -> None:
        ln = line(cid, value, n)
        lines.append(ln)
        say(f"{cid:<4}{ln['status']:<6}[MOCK] {ln['what']}: {100 * value:.1f}% (n {n})  (bar: {ln['bar']})")

    def row(name: str, d: dict[str, float]) -> None:
        rep.append({"name": name, **{a: round(b, 4) for a, b in d.items()}})
        say(f"    REPORT [MOCK] {name}: read {100 * d['read_share']:.0f}%, within 3% {100 * d['within']:.0f}%, "
            f"wrong {100 * d['wrong']:.1f}% of reads, a plain speed gun's figure within 3% {100 * d['plain']:.0f}%")

    with get_context("fork").Pool(min(4, os.cpu_count() or 1)) as pool:
        d = shots(pool, z["tennis"], (k, 1), parts.OPS243A, ts, tennis, scene.VERDICT, MID_TENNIS)
        bar("T1", d["within"], int(d["n"]))
        bar("T2", d["wrong"], int(d["read"]))
        bar("T3", d["covered"], int(d["read"]))
        row("tennis, tidy world, the board as its car claim says, middle ball", d)
        s = shots(pool, z["swing"], (k, 2), parts.OPS243A, ts, tennis, scene.VERDICT, MID_TENNIS, hit=False)
        bar("T4", s["read_share"], int(s["n"]))
        g = shots(pool, z["golf"], (k, 3), parts.OPS243A_GOLF, gs, golf, scene.GOLFBAY, MID_GOLF, reach=3.0)
        bar("G1", g["within"], int(g["n"]))
        m = shots(pool, z["tennis"], (k, 4), parts.OPS243A, ts, tennis, scene.MISMATCH, MID_TENNIS)
        bar("M1", m["within"], int(m["n"]))
        bar("M2", m["wrong"], int(m["read"]))
        n = z["curve"]
        row("golf bay, the board as its person claim says",
            shots(pool, n, (k, 5), replace(parts.OPS243A_GOLF, link_db=parts.LINK_PERSON), gs, golf, scene.GOLFBAY,
                  MID_GOLF, reach=3.0))
        row("tennis, the board as its person claim says, middle ball",
            shots(pool, n, (k, 6), parts.OPS243A_LOW, ts, tennis, scene.VERDICT, MID_TENNIS))
        for j, rcs in enumerate((-25.0, -31.0, -39.0, -43.0)):
            row(f"tennis, car claim, a ball of {rcs:.0f} dB",
                shots(pool, n, (k, 7, j), parts.OPS243A, ts, tennis, scene.VERDICT, rcs))
        for j, back in enumerate((1.5, 2.0, 3.0, 3.5, 4.5)):
            row(f"tennis, car claim, middle ball, box {back} m behind",
                shots(pool, n, (k, 8, j), parts.OPS243A, replace(ts, behind_m=back), tennis, scene.VERDICT, MID_TENNIS))
        for j, side in enumerate((0.3, 0.6, 1.0)):
            row(f"tennis, car claim, middle ball, box {side} m to the side of the hit",
                shots(pool, n, (k, 9, j), parts.OPS243A, replace(ts, side_m=side), tennis, scene.VERDICT, MID_TENNIS))
        row("tennis, a 10.587 GHz board, a dim ball there (-28 dB)",
            shots(pool, n, (k, 10), parts.XBAND, ts, tennis, scene.VERDICT, -28.0))
        row("tennis, messy world, a 10.587 GHz board, a dim ball there (-28 dB)",
            shots(pool, n, (k, 11), parts.XBAND, ts, tennis, scene.MISMATCH, -28.0))
    right = wrong = there = 0
    made = refused = 0
    for even in (False, True):
        for i in range(z["join"]):
            r, w, t, no = _rhythm(core.rng_for("validate", k, 12, int(even), i), even)
            wrong, made = wrong + w, made + r + w
            if not even:
                right, there = right + r, there + t
            refused += no
    bar("J1", right / max(there, 1), there)
    bar("J2", wrong / max(made, 1), made)
    say(f"    REPORT [MOCK] matching: refused {refused} of {2 * z['join']} sessions rather than guess")
    said = [_nothing_changed(core.rng_for("validate", k, 13, i)) for i in range(z["report"])]
    bar("R1", sum(v == "BETTER" for v in said) / len(said), len(said))
    chance = {f"{int(100 * a)} to {int(100 * b)}%, {q} balls each": round(report.power(a, b, q), 3)
              for a, b in ((0.35, 0.55), (0.35, 0.65)) for q in (20, 40, 80)}
    say("    REPORT [PREDICTED] how often a real rise is shown: "
        + "; ".join(f"{a}: {100 * b:.0f}%" for a, b in chance.items()))
    failed = [ln["id"] for ln in lines if ln["status"] != core.PASS]
    say(f"{len(lines) - len(failed)} of {len(lines)} bars pass" + (f"; FAIL: {', '.join(failed)}" if failed else "")
        + f". MOCK only, {time.monotonic() - t0:.0f} s. Not in it: " + "; ".join(SKIPS) + ".")
    out = {"schema": "coachkit-validate-v1", "report_only": core.REPORT_ONLY, "label": core.MOCK, "seed_set": k,
           "bars": lines, "report": rep, "shown_chance": chance, "refused": refused, "skips": list(SKIPS)}
    if json_path:
        Path(json_path).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return core.EXIT_FAIL if failed else core.EXIT_PASS
