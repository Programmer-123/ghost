"""Every pass bar of the mechanics package, measured and printed one line a check. Owner: aryan.

    python -m mechanics.validate --synthetic [--json PATH]     every check with a known answer (all MOCK)
    python -m mechanics.validate --real [--json PATH]          the three committed swings, end to end

A line reads: the check's id, PASS, FAIL or REPORT, its label, what it checks, the value measured, and the
bar. REPORT means there is no bar: the number is printed for the reader. The command exits 1 when any check
FAILs. Tables (the power table, the real swings' tables) follow their check, indented.

The bars are the spec's (frontier-specs/02-mechanics.md) and are read strictly: where a bar says "each" or
names no summary, the WORST case over the made-up swings is the value measured. The made-up swings and
sessions here use seeds the code was never tuned on.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from mechanics import chain as ch
from mechanics import chain_sim as cs
from mechanics import io as mio
from mechanics import scatter as sc
from mechanics import scatter_sim as ss
from mechanics.errors import MechanicsError
from mechanics.labels import MOCK, PREDICTED, stamp

PASS, FAIL, REPORT = "PASS", "FAIL", "REPORT"
REAL_SWINGS = ("public/swings/swing_fh_over_rotation.json", "public/swings/swing_2116_bh_stereo.json",
               "data/samples/swing_sample.json")
UP = np.array([0.0, 1.0, 0.0])
# The worked example of the units, as printed in docs/frontier/MECHANICS.md. Typed by hand, checked against the code.
WORKED = {"rho_dps": 1800.0, "rho_rad_s": 31.41592653589793, "jitter_s": 0.002, "share": 0.3, "k_launch": 5.0,
          "c": 0.003, "roll_sd_m": 0.09424777960769379, "s0_m": 0.06, "total_sd_m": 0.1117257533471152}


@dataclass(frozen=True)
class Check:
    """One line of the table."""

    id: str
    what: str
    value: str
    bar: str  # "" for a REPORT
    status: str
    label: str = MOCK
    numbers: dict[str, Any] = field(default_factory=dict)
    lines: tuple[str, ...] = ()

    def line(self) -> str:
        bar = f"   bar: {self.bar}" if self.bar else ""
        return f"{self.id:<4} {self.status:<6} [{self.label}] {self.what}: {self.value}{bar}"


def _verdict(ok: bool) -> str:
    return PASS if ok else FAIL


# ---- part A: the kinetic chain on made-up swings -------------------------------------------------------------------

def chain_population(n: int, seed: int, draws: int = 2) -> dict[str, Any]:
    """Run the chain on n made-up swings with known joint rotations: clean at 240 fps, with 5 mm joint noise
    (15 mm in depth), at 60 fps, and thinned like a real hit file. Returns every error against the truth."""
    pop = cs.population(seed, n)
    rng = np.random.default_rng([seed, 1])
    scale = ch.noise_scale()
    out: dict[str, Any] = {k: [] for k in (
        "sum_clean", "sum_noisy", "split_err", "lever_err", "order_clean", "order_noisy", "gap_ms", "diff60",
        "diff_thin", "order_thin_noisy")}
    for name in ("peak_err_noisy", "peak_err_clean", "peak_err_thin_noisy", "value_err_clean", "thin_shift"):
        out[name] = {s: [] for s in ch.SIGNALS}
    for q in pop:
        split, peaks, order = cs.true_split(q), cs.true_peaks(q), cs.true_order(q)
        t = cs.frame_times(240.0, phase=float(rng.uniform()))
        C = ch.chain_joints(cs.joints_at(q, t), "R")
        clean = ch.chain_numbers(t, C, 0.0, UP, "R")
        noise = rng.normal(size=(draws,) + C.shape) * scale
        noisy = ch.chain_numbers(t, C[None] + noise, 0.0, UP, "R")
        slow = t[int(rng.integers(0, 4))::4]
        at60 = ch.chain_numbers(slow, ch.chain_joints(cs.joints_at(q, slow), "R"), 0.0, UP, "R")
        keep = np.isin(t, cs.thinned(t))
        thin = ch.chain_numbers(t[keep], C[keep], 0.0, UP, "R")
        thin_noisy = ch.chain_numbers(t[keep], C[None, keep] + noise[:, keep], 0.0, UP, "R")
        out["sum_clean"].append(float(clean["sum_error"]))
        out["sum_noisy"].append(float(noisy["sum_error"].max()))
        out["split_err"].append([float(clean[f"part_pct.{p}"]) - split["percent"][p] for p in ch.PARTS])
        out["lever_err"].append([float(clean[f"lever_pct.{p}"]) - split["lever_percent"][p] for p in ch.PARTS])
        out["diff60"].append([float(at60[f"part_pct.{p}"] - clean[f"part_pct.{p}"]) for p in ch.PARTS])
        out["diff_thin"].append([float(thin[f"part_pct.{p}"] - clean[f"part_pct.{p}"]) for p in ch.PARTS])
        out["order_clean"].append(ch.order_of({s: float(clean[f"peak_ms.{s}"]) for s in ch.SIGNALS}) == order)
        times = sorted(1000 * peaks[s]["t_s"] for s in ch.SIGNALS)
        for k in range(draws):
            out["order_noisy"].append(ch.order_of({s: float(noisy[f"peak_ms.{s}"][k]) for s in ch.SIGNALS}) == order)
            out["order_thin_noisy"].append(
                ch.order_of({s: float(thin_noisy[f"peak_ms.{s}"][k]) for s in ch.SIGNALS}) == order)
            out["gap_ms"].append(float(np.min(np.diff(times))))
        for s in ch.SIGNALS:
            true_ms = 1000 * peaks[s]["t_s"]
            true_value = peaks[s]["value"] if s == "hand_speed" else math.degrees(peaks[s]["value"])
            out["peak_err_clean"][s].append(float(clean[f"peak_ms.{s}"]) - true_ms)
            out["peak_err_noisy"][s] += (noisy[f"peak_ms.{s}"] - true_ms).tolist()
            out["peak_err_thin_noisy"][s] += (thin_noisy[f"peak_ms.{s}"] - true_ms).tolist()
            out["thin_shift"][s].append(float(thin[f"peak_ms.{s}"] - clean[f"peak_ms.{s}"]))
            out["value_err_clean"][s].append(100.0 * (float(clean[f"peak_value.{s}"]) / true_value - 1.0))
    done = {k: (np.array(v) if not isinstance(v, dict) else {s: np.array(x) for s, x in v.items()}) for k, v in out.items()}
    done.update(n=n, draws=draws, seed=seed)
    return done


def check_m1(run: dict[str, Any]) -> Check:
    worst = float(max(run["sum_clean"].max(), run["sum_noisy"].max()))
    return Check("M1", "the five parts add up to the hand's speed, with and without noise (worst relative error)",
                 f"{worst:.1e} over {run['n']} swings", "at most 1e-9", _verdict(worst <= 1e-9),
                 numbers={"clean": float(run["sum_clean"].max()), "noisy": float(run["sum_noisy"].max())})


def check_m2(run: dict[str, Any]) -> Check:
    err = np.abs(run["split_err"])
    worst = float(err.max())
    by_part = ", ".join(f"{p} {err[:, i].max():.2f}" for i, p in enumerate(ch.PARTS))
    return Check("M2", "each part's share against the truth, no noise, 240 fps (worst part of the worst swing)",
                 f"{worst:.2f} points over {run['n']} swings ({by_part})", "at most 3 points", _verdict(worst <= 3.0),
                 numbers={"worst_points": worst, "median_of_worst_points": float(np.median(err.max(axis=1)))})


def check_m3(run: dict[str, Any]) -> Check:
    clean, noisy = float(run["order_clean"].mean()), float(run["order_noisy"].mean())
    return Check("M3", "order of the five peaks right: without noise, and with 5 mm joint noise (15 mm in depth)",
                 f"{100 * clean:.1f}% of {run['n']} clean swings, {100 * noisy:.1f}% of {len(run['order_noisy'])} noisy ones",
                 "at least 95% and at least 80%", _verdict(clean >= 0.95 and noisy >= 0.80),
                 numbers={"clean": clean, "noisy": noisy})


def check_m4(run: dict[str, Any]) -> Check:
    med = {s: float(np.median(np.abs(run["peak_err_noisy"][s]))) for s in ch.SIGNALS}
    pooled = float(np.median(np.abs(np.concatenate([run["peak_err_noisy"][s] for s in ch.SIGNALS]))))
    worst = max(med.values())
    each = ", ".join(f"{ch.SIGNAL_NAMES[s]} {med[s]:.1f}" for s in ch.SIGNALS)
    return Check("M4", "median error of each peak's time with that noise, 240 fps (the worst of the five signals)",
                 f"{worst:.1f} ms ({each}; all five pooled {pooled:.1f})", "at most 8 ms", _verdict(worst <= 8.0),
                 numbers={"median_abs_ms": med, "pooled_ms": pooled})


def check_m5(run: dict[str, Any]) -> Check:
    diff = np.abs(run["diff60"])
    worst = float(diff.max())
    return Check("M5", "the same swing at 60 fps against 240 fps: change in each part's share (worst)",
                 f"{worst:.2f} points over {run['n']} swings (median swing {np.median(diff.max(axis=1)):.2f})",
                 "at most 10 points", _verdict(worst <= 10.0), numbers={"worst_points": worst})


def check_m6(n: int, seed: int) -> Check:
    """A swing and its mirror image (a left-hander's): the same contributions."""
    from reference.mirror import mirror_swing

    rng = np.random.default_rng([seed, 6])
    worst = 0.0
    for q in cs.population(seed + 6, n):
        t = cs.frame_times(240.0, phase=float(rng.uniform()))
        swing = cs.swing_file(q, t, joints=cs.add_noise(cs.joints_at(q, t), rng))
        left = mirror_swing(swing)
        a, b = ch.chain_input(swing), ch.chain_input(left)
        if (a.hand, b.hand) != ("R", "L"):
            return Check("M6", "a mirrored left-hander's swing gives the same contributions", "the mirror kept the hand",
                         "at most 1e-9", FAIL)
        na, nb = (ch.chain_numbers(i.t, i.C, i.t_contact, i.up, i.hand) for i in (a, b))
        for key in [f"part_mps.{p}" for p in ch.PARTS] + [f"part_pct.{p}" for p in ch.PARTS] + ["hand_speed_mps"]:
            worst = max(worst, abs(float(na[key]) - float(nb[key])))
    return Check("M6", "a mirrored left-hander's swing gives the same contributions (worst difference, m/s or points)",
                 f"{worst:.1e} over {n} noisy swings", "at most 1e-9", _verdict(worst <= 1e-9), numbers={"worst": worst})


def check_m7(run: dict[str, Any]) -> Check:
    worst = float(np.abs(run["diff_thin"]).max())
    return Check("M7", "frames thinned to every 4th outside the contact window: change in each part's share (worst)",
                 f"{worst:.1e} points over {run['n']} swings", "at most 2 points", _verdict(worst <= 2.0),
                 numbers={"worst_points": worst})


def chain_reports(run: dict[str, Any], seed: int, slide_swings: int = 60) -> list[Check]:
    """Numbers with no bar that a reader of the chain needs: its noise, thinned files, a sliding shoulder."""
    out = []
    t = cs.frame_times(240.0)
    C = ch.chain_joints(cs.joints_at(cs.RIGID, t), "R")
    spread = ch.chain_spread(t, C, 0.0, UP, "R", replace(ch.DEFAULT, draws=400, seed=seed))
    sds = {p: float(np.std(spread[f"part_pct.{p}"], ddof=1)) for p in ch.PARTS}
    out.append(Check("A1", "one swing's noise: sd of each part's share on the nominal swing with that joint noise",
                     ", ".join(f"{p} {sds[p]:.1f}" for p in ch.PARTS) + " points; hand speed "
                     f"{np.std(spread['hand_speed_mps'], ddof=1):.2f} m/s", "", REPORT, numbers={"sd_points": sds}))
    med = {s: float(np.median(np.abs(run["peak_err_thin_noisy"][s]))) for s in ch.SIGNALS}
    shift = {s: float(np.max(np.abs(run["thin_shift"][s]))) for s in ch.SIGNALS}
    out.append(Check("A2", "the same on files thinned like a real hit file: order right, and each peak's median time error",
                     f"{100 * run['order_thin_noisy'].mean():.1f}% right; "
                     + ", ".join(f"{ch.SIGNAL_NAMES[s]} {med[s]:.1f}" for s in ch.SIGNALS)
                     + f" ms (thinning alone moves a peak by up to {max(shift.values()):.1f} ms)", "", REPORT,
                     numbers={"order": float(run["order_thin_noisy"].mean()), "median_abs_ms": med, "worst_shift_ms": shift}))
    close = run["gap_ms"] < 10.0
    if close.any() and (~close).any():
        out.append(Check("A3", "order right with noise, split by how close the two nearest true peaks are",
                         f"{100 * run['order_noisy'][close].mean():.1f}% when under 10 ms apart ({int(close.sum())} swings), "
                         f"{100 * run['order_noisy'][~close].mean():.1f}% otherwise", "", REPORT))
    rng = np.random.default_rng([seed, 4])
    errs = []
    for q in cs.population(seed + 4, slide_swings):
        slid = replace(q, slide_m=0.03)
        tt = cs.frame_times(240.0, phase=float(rng.uniform()))
        got = ch.chain_numbers(tt, ch.chain_joints(cs.joints_at(slid, tt), "R"), 0.0, UP, "R")
        truth = cs.true_split(slid)
        errs.append([float(got[f"part_pct.{p}"]) - truth["percent"][p] for p in ch.PARTS])
    errs_a = np.abs(np.array(errs))
    out.append(Check("A4", "stress: the racket shoulder slides 3 cm forward on the thorax (worst error of each share)",
                     ", ".join(f"{p} {errs_a[:, i].max():.1f}" for i, p in enumerate(ch.PARTS)) + " points: a moving "
                     "shoulder blade is read as trunk turn, and 'rest' no longer holds it", "", REPORT,
                     numbers={"worst_points": {p: float(errs_a[:, i].max()) for i, p in enumerate(ch.PARTS)}}))
    out.append(Check("A5", "second table (lever view) against the truth, no noise (worst part of the worst swing)",
                     f"{np.abs(run['lever_err']).max():.2f} points", "", REPORT))
    low = {s: float(np.median(run["value_err_clean"][s])) for s in ch.SIGNALS}
    out.append(Check("A6", "how low the printed peak values read, no noise (median)",
                     ", ".join(f"{ch.SIGNAL_NAMES[s]} {low[s]:+.1f}%" for s in ch.SIGNALS), "", REPORT, numbers=low))
    return out


def check_m8() -> Check:
    """The three committed real swings, end to end, their tables printed. No claim is made from them."""
    lines: list[str] = []
    ran = 0
    for rel in REAL_SWINGS:
        path = mio.REPO / rel
        try:
            report = ch.chain_report(mio.read_swing(path))
            lines += [f"--- {rel}"] + ch.format_report(report).splitlines()
            ran += 1
        except MechanicsError as exc:
            lines += [f"--- {rel}", f"did not run: {exc}"]
    return Check("M8", "the three committed real swings run end to end (old hackathon recordings: no claim is made)",
                 f"{ran} of {len(REAL_SWINGS)} ran; their tables follow", "", REPORT if ran == len(REAL_SWINGS) else FAIL,
                 label=PREDICTED, numbers={"ran": ran}, lines=tuple(lines))


# ---- part B: the scatter law on made-up sessions ----------------------------------------------------------------------

def check_s1(made: list[ss.Design], copies: int, seed: int) -> Check:
    got = [ss.recover(j, made, copies, seed, spread=0.30) for j in (1.0, 2.0, 3.0)]
    worst = max(g["median_abs_rel_error"] for g in got)
    return Check("S1", f"a planted jitter of 1, 2 and 3 ms fitted back, n = {got[0]['n']}, 30% spread of rho "
                       "(median error of each)",
                 "; ".join(f"{g['planted_ms']:g} ms -> median fit {g['median_ms']:.2f} ms, median error "
                           f"{100 * g['median_abs_rel_error']:.0f}%" for g in got) + f" ({got[0]['runs']} sessions each)",
                 "each within 30%", _verdict(worst <= 0.30), numbers={"runs": got})


def check_s2(worlds: dict[str, tuple[list[ss.Design], float]], copies: int, seed: int) -> Check:
    rates = {}
    for name, (made, spread) in worlds.items():
        p = ss.pipeline_p_values(0.0, made, copies, seed=seed, spread=spread)
        rates[name] = (float(np.mean(p < sc.ALPHA)), int(len(p)))
    ok = all(0.02 <= r <= 0.08 and n >= 400 for r, n in rates.values())
    return Check("S2", "false alarms of the primary test when there is no law (whole made-up sessions, alpha 0.05)",
                 "; ".join(f"{100 * r:.1f}% of {n} sessions with {name}" for name, (r, n) in rates.items()),
                 "between 2% and 8%, at least 400 sessions", _verdict(ok),
                 numbers={k: {"rate": r, "runs": n} for k, (r, n) in rates.items()})


def check_s3(world: dict[str, float], runs: int, seed: int) -> Check:
    first = ss.power_table(world, runs, seed=seed)
    second = ss.power_table(world, runs, seed=seed)
    same = [a["power"] for a in first] == [b["power"] for b in second]
    lines = ["power of the primary test (share of made-up sessions with p < 0.05), residuals drawn from the law:",
             f"  s0 = {world['s0_m']:.4f} m, mean roll rate {math.degrees(world['rho_mean_rad_s']):.0f} deg/s, k_launch "
             f"{world['k_launch_m_per_rad']:.3f} m/rad (the made-up session's own), share {sc.SHARES[1]:g} (ASSUMED)",
             *ss.format_power_table(first),
             f"  {runs} sessions a cell, so a cell is good to about +-{100 * 0.5 / math.sqrt(runs):.0f} points"]
    return Check("S3", "the power table comes out the same when drawn again from its seed",
                 f"{len(first)} cells, {'identical' if same else 'DIFFERENT'} on the second run; the table follows",
                 "identical", _verdict(same), numbers={"cells": first, "world": world, "seed": seed}, lines=tuple(lines))


def check_s4() -> Check:
    w = WORKED
    c = sc.jitter_to_c(w["jitter_s"], w["share"], w["k_launch"])
    rho = float(sc.dps_to_rad_s(w["rho_dps"]))
    roll_sd = sc.roll_scatter_m(c, rho)
    errors = {
        "rho_rad_s": abs(rho - w["rho_rad_s"]), "c": abs(c - w["c"]), "roll_sd_m": abs(roll_sd - w["roll_sd_m"]),
        "jitter_back_s": abs(sc.c_to_jitter(c, w["share"], w["k_launch"]) - w["jitter_s"]),
        "total_sd_m": abs(math.sqrt(w["s0_m"] ** 2 + roll_sd ** 2) - w["total_sd_m"]),
    }
    worst = max(errors.values())
    return Check("S4", "the worked example of the units in the doc against the code (worst difference)",
                 f"{worst:.1e}", "at most 1e-9", _verdict(worst <= 1e-9), numbers={"errors": errors, "worked": w})


def check_s5(settings: sc.ScatterSettings) -> Check:
    lines, ok, numbers = [], True, {}
    for name, null in (("model.synthetic.session()", False), ("its null variant", True)):
        try:
            r = sc.scatter_report(mio.synthetic_tables(null=null), settings)
        except MechanicsError as exc:
            lines.append(f"{name}: did not run: {exc}")
            ok = False
            continue
        ok = ok and r["label"] == MOCK and r["report_only"] is True
        numbers[name] = {"p": r["primary_test"]["p"], "verdict": r["verdict"]["code"], "label": r["label"]}
        lines.append(f"{name}: {r['data']['hits_used']} hits, p = {r['primary_test']['p']:.3f}, verdict "
                     f"{r['verdict']['code']}, jitter ceiling {r['ceiling']['jitter_ms_at_mid_share']:.2f} ms, power for "
                     f"2 ms {100 * r['power']['mid_share']['power']:.0f}%, labelled {r['label']}")
    return Check("S5", "the scatter report runs end to end on the made-up session and on its null variant, labelled MOCK",
                 "both ran and are labelled MOCK" if ok else "see below", "both run, both MOCK", _verdict(ok),
                 numbers=numbers, lines=tuple(lines))


def held_out_is_blind(seed: int = 0) -> float:
    """Move one block's wall heights by 10 m and refit: that block's held-out predictions must not move at all.
    Returns the largest change in them (0 when the block was truly held out)."""
    table = mio.synthetic_tables(seed=seed)[0]
    data = sc.scatter_data(table)
    first = data.ds.groups[0]
    rows = [dict(r, wall_y_m=r["wall_y_m"] + 10.0) if str(r.get("block")) == first else r for r in table.rows]
    moved = sc.scatter_data(replace(table, rows=rows))
    block = data.ds.groups == first
    return float(np.max(np.abs((moved.e[block] - 10.0) - data.e[block])))


def check_s6(copies: int, seed: int) -> Check:
    bias = ss.in_sample_bias(copies=copies, seed=seed)
    inside, held = bias["in_sample"], bias["out_of_fold"]
    leak = held_out_is_blind()
    ok = (inside["mean_b_over_true"] + 2 * inside["se"] < 1.0
          and abs(held["mean_b_over_true"] - 1.0) < abs(inside["mean_b_over_true"] - 1.0) and leak <= 1e-9)
    return Check("S6", "in-sample residuals bias b, and the analysis does not use them",
                 f"fitted b over true b: {inside['mean_b_over_true']:.2f} +- {inside['se']:.2f} in-sample, "
                 f"{held['mean_b_over_true']:.2f} +- {held['se']:.2f} out of fold ({bias['copies']} regressions of "
                 f"{bias['n']} hits); moving a held-out block's balls by 10 m moves its predictions by {leak:.1e} m",
                 "in-sample below 1 by more than 2 se, out of fold nearer 1, held-out block unmoved (1e-9 m)",
                 _verdict(ok), numbers={**bias, "held_out_block_moved_m": leak})


def scatter_reports(world: dict[str, float], worlds: dict[str, tuple[list[ss.Design], float]], copies: int, runs: int,
                    seed: int) -> list[Check]:
    """Numbers with no bar: the table against whole sessions, what the fit can tell, and what a session needs."""
    out = []
    parts, fixed = [], []
    for name, (made, spread) in worlds.items():
        quiet = ss.made_up_sessions(made, 0.0, 10, seed, None)
        own = {**world, "s0_m": float(np.sqrt(np.mean(np.concatenate([e for e, _, _ in quiet]) ** 2)))}
        whole = float(np.mean(ss.pipeline_p_values(2.0, made, copies, seed=seed + 1, spread=spread) < sc.ALPHA))
        alone = ss.power_cell(2.0, spread, made[0].n, own, runs, seed=seed + 2)["power"]
        parts.append(f"{name}: {100 * whole:.0f}% on {copies * len(made)} whole sessions, {100 * alone:.0f}% from "
                     "residuals alone")
        fixed += [float(np.mean(ss.pipeline_p_values(0.0, [d], 100, seed=seed + 6 + k) < sc.ALPHA))
                  for k, d in enumerate(made)]
    out.append(Check("B1", "the power table's shortcut against whole made-up sessions (2 ms jitter, n = 190)",
                     "; ".join(parts), "", REPORT))
    out.append(Check("B5", "false alarms when the swings AND their roll rates are held fixed and only the noise is "
                           "redrawn (one figure for each made-up session)",
                     ", ".join(f"{100 * r:.0f}%" for r in fixed) + ": scatter that differs from hit to hit for other "
                     "reasons can line up with the roll rate in one session, and the shuffle cannot tell", "", REPORT,
                     numbers={"rates": fixed}))
    made = worlds["a 30% spread of rho"][0]
    rows = [ss.identification(j, c, made, runs=24, seed=seed + 3) for j, c in ((2.0, 0.0), (0.0, 2.0), (2.0, 2.0))]
    out.append(Check("B2", "what the fit reads when the WATCH sees the slip in the roll angle it reports (median fit)",
                     "; ".join(f"player {r['player_jitter_ms']:g} ms + watch clock {r['watch_clock_error_ms']:g} ms -> "
                               f"{r['nine_features_median_ms']:.2f} ms from the nine features, "
                               f"{r['roll_blind_median_ms']:.2f} ms with the roll angle left out" for r in rows),
                     "", REPORT, numbers={"rows": rows}))
    normal = world["spread_within_blocks"]
    base = [ss.power_cell(j, normal, 190, world, runs, seed=seed + 4) for j in (1.0, 2.0, 3.0)]
    lines = [f"power with 190 hits at the made-up session's own spread of rho ({100 * normal:.1f}% within blocks): "
             + ", ".join(f"{c['jitter_ms']:g} ms {100 * c['power']:.0f}%" for c in base),
             "the same 190 hits plus ONE roll-rate block (the forearm rolled slower and faster on purpose, 30% spread):"]
    extra = {}
    for hits in (20, 40, 60):
        cells = [ss.power_cell(j, normal, 190, world, runs, seed=seed + 4, extra_block=(hits, 0.30)) for j in (1.0, 2.0, 3.0)]
        extra[hits] = cells
        lines.append(f"    + {hits} drives: " + ", ".join(f"{c['jitter_ms']:g} ms {100 * c['power']:.0f}%" for c in cells))
    wide = [ss.power_cell(2.0, normal, 190, world, runs, seed=seed + 4, extra_block=(40, s)) for s in (0.40, 0.50)]
    lines.append("    + 40 drives at a wider spread, 2 ms: " + ", ".join(
        f"{100 * c['extra_block']['spread']:.0f}% spread {100 * c['power']:.0f}%" for c in wide))
    out.append(Check("B3", "can a normal session see the law, and what one extra block adds (power, p < 0.05)",
                     f"2 ms jitter: {100 * base[1]['power']:.0f}% as it is, {100 * extra[40][1]['power']:.0f}% with one "
                     "roll-rate block of 40 drives; the table follows", "", REPORT,
                     numbers={"normal": base, "with_block": {str(k): v for k, v in extra.items()}, "wider": wide},
                     lines=tuple(lines)))
    found = {j: sc.direct_check(ss.watch_windows(j, seed=seed + 5)) for j in (0.0, 2.0)}
    out.append(Check("B4", "the direct check on made-up watch windows at 100 samples a second (sd of contact minus peak)",
                     "; ".join(f"planted {j:g} ms -> {found[j]['sd_ms']:.2f} ms" for j in found), "", REPORT,
                     numbers={str(k): v for k, v in found.items()}))
    return out


# ---- running them -------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Sizes:
    """How much each check simulates. `full` is what the command runs; the tests use `small`."""

    swings: int = 200
    noise_draws: int = 2
    mirror_swings: int = 20
    slide_swings: int = 60
    designs: int = 4
    recover_copies: int = 30
    null_copies: int = 100
    power_runs: int = 300
    pipeline_copies: int = 30
    bias_copies: int = 400
    seed: int = 20261203


FULL = Sizes()


def synthetic_checks(sizes: Sizes = FULL, say: Any = None) -> list[Check]:
    """Every check with a known answer, in order."""
    say = say or (lambda _c: None)
    checks: list[Check] = []

    def add(*new: Check) -> None:
        for c in new:
            checks.append(c)
            say(c)

    seed = sizes.seed
    run = chain_population(sizes.swings, seed, sizes.noise_draws)
    add(check_m1(run), check_m2(run), check_m3(run), check_m4(run), check_m5(run),
        check_m6(sizes.mirror_swings, seed), check_m7(run))
    add(*chain_reports(run, seed, sizes.slide_swings))
    worlds = {"a 30% spread of rho": (ss.designs(sizes.designs, 0.30, seed=seed % 1000 + 31), 0.30),
              "the made-up session's own spread": (ss.designs(sizes.designs, None, seed=seed % 1000 + 32),
                                                   ss.NORMAL_SPREAD)}
    world = ss.reference_world()
    add(check_s1(worlds["a 30% spread of rho"][0], sizes.recover_copies, seed + 31),
        check_s2(worlds, sizes.null_copies, seed + 32), check_s3(world, sizes.power_runs, seed + 33), check_s4(),
        check_s5(replace(sc.DEFAULT, seed=seed + 35)), check_s6(sizes.bias_copies, seed + 36))
    add(*scatter_reports(world, worlds, sizes.pipeline_copies, sizes.power_runs, seed + 40))
    return checks


def real_checks(say: Any = None) -> list[Check]:
    check = check_m8()
    if say:
        say(check)
    return [check]


def as_report(checks: list[Check], mode: str, seconds: float) -> dict[str, Any]:
    """The table as a labelled report for --json."""
    label = PREDICTED if mode == "real" else MOCK
    return stamp({"what": f"mechanics pass bars ({mode})", "mode": mode, "seconds": round(seconds, 1),
                  "failed": [c.id for c in checks if c.status == FAIL],
                  "checks": [{"id": c.id, "what": c.what, "value": c.value, "bar": c.bar, "status": c.status,
                              "label": c.label, "numbers": c.numbers, "lines": list(c.lines)} for c in checks]}, label)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mechanics.validate",
                                     description="Measure every pass bar of the mechanics package. Report only.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="every check with a known answer, on made-up data (MOCK)")
    mode.add_argument("--real", action="store_true", help="the three committed real swings, end to end")
    parser.add_argument("--json", help="also write the table to this path")
    args = parser.parse_args(argv)
    start = time.perf_counter()

    def say(check: Check) -> None:
        print(check.line(), flush=True)
        for extra in check.lines:
            print("       " + extra)

    name = "synthetic" if args.synthetic else "real"
    print(f"mechanics.validate --{name}   report only   id, PASS/FAIL/REPORT, [label], what, value, bar")
    checks = synthetic_checks(say=say) if args.synthetic else real_checks(say=say)
    seconds = time.perf_counter() - start
    failed = [c.id for c in checks if c.status == FAIL]
    passed = sum(c.status == PASS for c in checks)
    print(f"{passed} PASS, {len(failed)} FAIL, {sum(c.status == REPORT for c in checks)} REPORT"
          + (f"   FAILED: {', '.join(failed)}" if failed else ""))
    if args.json:
        try:
            print(f"table written to {mio.write_report(args.json, as_report(checks, name, seconds))}")
        except MechanicsError as exc:
            print(f"mechanics.validate: {exc}", file=sys.stderr)
            return 2
    return 1 if failed else 0


__all__ = ["Check", "FULL", "REAL_SWINGS", "Sizes", "WORKED", "as_report", "chain_population", "chain_reports",
           "check_m1", "check_m2", "check_m3", "check_m4", "check_m5", "check_m6", "check_m7", "check_m8", "check_s1",
           "check_s2", "check_s3", "check_s4", "check_s5", "check_s6", "held_out_is_blind", "main", "real_checks",
           "scatter_reports", "synthetic_checks"]

if __name__ == "__main__":
    raise SystemExit(main())
