"""Check soundprint's pass bars S1 to S7 on MOCK sessions, or run the pre-registered court check. Owner: aryan.

    python -m soundprint.validate --synthetic [--seed-set K] [--json [PATH]]
    python -m soundprint.validate --real --session NAME [--labels racket|twoview] [--json [PATH]]

One line per check: id, what it checks, the value measured, the bar, and PASS, FAIL, REPORT or NOT RUN, with a
note when a pass is by construction, favoured by construction or within 10% of its bar (MARGINAL). Exit codes:
0 every bar passed, 1 a bar failed (on court: the hypothesis is falsified), 2 an input error, 3 NOT RUN (the court
check had nothing, or too little, to compare: it never exits 0 after comparing nothing). Everything --synthetic
prints is MOCK and report only. Seed set 0 is the pre-registered run; set 1 and up re-run every simulation on
fresh seeds. Development and the tests use seeds from 900000 up, never these. The plan, the worlds and the bars
were fixed before any validate result was seen; docs/frontier/SOUNDPRINT.md copies the numbers this prints.
"""

from __future__ import annotations

import argparse
import contextlib
import io as stdio
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from soundprint import io as sio
from soundprint import model as mdl
from soundprint import simulate as sim
from soundprint import synth
from soundprint import window as win
from soundprint import features as feat
from soundprint.core import ASSUMED, MOCK, NOISE_BEFORE_S, OFF_CENTRE_M, PREDICTED, REPORT_ONLY, WINDOW_AFTER_S
from soundprint.core import WINDOW_BEFORE_S, SoundprintError, WallSoundError

S1_BAR = 0.5  # held-out R^2 at least
S2_BAR = 0.8  # AUC at least
S3_BAR_M = 0.01  # median movement at most
S4_BAR_M = 0.01
S5_R2_MAX = 0.02
S5_AUC_BAND = (0.45, 0.55)
S5_SHARE = 0.95
S7_BAR_S = 25.0
MARGIN = 0.10  # a pass within 10% of its bar is MARGINAL
COURT_MIN_HITS = 40  # spec: minimum labelled hits for a verdict
COURT_MIN_BLOCKS = 3
COURT_AUC_BAR = 0.70  # pre-registered here (spec gives none), before any court data exist
COURT_P_BAR = 0.05
COURT_SHUFFLES = 199
# Added after the review of 8 Dec (no bar moved): a label set with fewer than this many hits on either side of 4 cm
# has no verdict (NOT RUN, exit 3), and neither has a non-finite AUC.
COURT_MIN_PER_SIDE = 5
R0_REAL_DB = (-17.1, -10.8)  # acoustic/slowed.py: the 14 Nov clips filmed and written at once (MEASURED)
AFTER = "added after the results (review of 8 Dec)"
NOT_COMPARED = "NONE: nothing was compared"  # the label of a NOT RUN report that read no hits
TESTS_DIR = Path(__file__).resolve().parent / "tests"


@dataclass(frozen=True)
class Plan:
    """How much simulation each check gets. PLAN is the pre-registered one; tests use a small one."""

    main_seeds: tuple[int, ...] = tuple(range(1000, 1008))  # 8 sessions of 16 blocks x 40 hits
    blocks: int = 16
    per_block: int = 40
    null_draws: int = 25  # fresh, independent labels per main session: 200 null runs
    null_pair_draws: int = 10  # S5b (REPORT): two main sessions pooled (twice the hits), 40 runs
    mismatch_seeds: tuple[int, ...] = (3000, 3001)
    grid_seeds: tuple[int, ...] = (5000, 5001, 5002)  # S3 and S4: one grid per model of the first main sessions
    grid_contacts: int = 30
    speeds_mps: tuple[float, ...] = (20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0)
    distances_m: tuple[float, ...] = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
    wall_swaps: int = 40  # S6: hits whose wall onset is swapped in
    null_seed: int = 77
    run_tests: bool = True  # S7 runs the package's tests in this process and times them


PLAN = Plan()


def seed_set(k: int, base: Plan = PLAN) -> Plan:
    """The plan with fresh seeds: set 0 is the pre-registered run, set 1 and up re-run every check on new draws."""
    if k < 0:
        raise SoundprintError("--seed-set must be 0 or more")
    off = 100 * k
    return replace(base, main_seeds=tuple(s + off for s in base.main_seeds),
                   mismatch_seeds=tuple(s + off for s in base.mismatch_seeds),
                   grid_seeds=tuple(s + off for s in base.grid_seeds), null_seed=base.null_seed + k)


@dataclass
class Check:
    id: str
    what: str
    value: str
    bar: str
    result: str  # PASS, FAIL, REPORT or NOT RUN
    note: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        tail = f"  {self.note}" if self.note else ""
        return f"{self.id:<4} {self.what:<70} {self.value:>32}  {self.bar:>11}  {self.result}{tail}"


def verdict(value: float, bar: float, at_least: bool) -> tuple[str, str]:
    """(PASS or FAIL, "MARGINAL" or ""). A pass within 10% of the bar is marginal."""
    if not np.isfinite(value):
        return "FAIL", "no value"
    ok = value >= bar if at_least else value <= bar
    if not ok:
        return "FAIL", ""
    near = value < bar * (1 + MARGIN) if at_least else value > bar * (1 - MARGIN)
    return "PASS", "MARGINAL" if near else ""


def _notes(*parts: str) -> str:
    return "; ".join(p for p in parts if p)


def _effects(w: synth.World) -> str:
    """Row A11: the contact-effect sizes the features read (synth.dry_sound; the laws are in synth's docstring)."""
    return (f"{w.frame_gain:g}, {w.frame_floor:g}, {w.frame_square_gain:g}; {w.torsion_gain:g}, {w.torsion_floor:g}; "
            f"{w.mode_decay_ratios[0]:g}, {w.mode_decay_ratios[1]:g}; {w.j2_gain:g}; {w.pop_gain:g}, "
            f"{w.pop_rim_drop:g}; {1000 * w.pop_tau_s:g}, {w.pop_decay_rim:g}; {w.rho_cap:g}")


def _hanley_sd(n_pos: float, n_neg: float) -> float:
    """The sd of AUC under the null for these class sizes (Hanley and McNeil 1982, AUC = 0.5)."""
    return float(np.sqrt((n_pos + n_neg + 1) / (12.0 * n_pos * n_neg)))


# ---- the main sessions: S1, S2, S5 and the models S3 and S4 use -------------------------------------------------

def null_labels(n: int, rng: np.random.Generator) -> np.ndarray:
    """Labels for the null world: distances of contact points drawn afresh, independent of the sounds. The
    sounds come from a main session, so this is synth.NULL's world (sound from one contact, label from another)."""
    return np.array([np.hypot(*synth.draw_contact(synth.MAIN, rng)) for _ in range(n)])


def run_main(plan: Plan, log: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"sessions": [], "ridge": [], "knn": [], "null": [], "models": [], "used": 0, "total": 0}
    for i, seed in enumerate(plan.main_seeds):
        t0 = time.perf_counter()
        s = sim.session(synth.MAIN, seed, plan.blocks, plan.per_block)
        out["used"] += s.n_used
        out["total"] += s.n_total
        ridge = mdl.cross_validate(s.X, s.L, s.y, s.groups, "ridge")
        knn = mdl.cross_validate(s.X, s.L, s.y, s.groups, "knn")
        out["ridge"].append(ridge)
        out["knn"].append(knn)
        rng = np.random.default_rng([plan.null_seed, seed])
        rng_after = np.random.default_rng([plan.null_seed, seed, 2])  # S5q only: its own stream, so S5 is unchanged
        for _ in range(plan.null_draws):
            y0 = null_labels(s.n_used, rng)
            sc = mdl.cross_validate(s.X, s.L, y0, s.groups, "ridge")
            control = mdl.auc(y0 > OFF_CENTRE_M, rng.normal(size=len(y0)))
            y_perm = mdl.shuffle_within_blocks(y0, s.groups, rng_after)
            refit_free = mdl.auc(y_perm > OFF_CENTRE_M, sc.pred - sc.offset)
            out["null"].append((sc.r2, sc.auc, int((y0 > OFF_CENTRE_M).sum()), len(y0), control, sc.at_edge,
                                len(sc.settings), sc.auc_pooled, refit_free))
        if i < len(plan.grid_seeds):
            out["models"].append({
                "ridge": mdl.fit(s.X, s.L, s.y, s.groups, "ridge"),
                "no_loudness": mdl.fit(s.X, s.L, s.y, s.groups, "ridge", loudness=False),
                "no_geometry": mdl.fit(s.X_raw, s.L_raw, s.y, s.groups, "ridge"),
            })
        out["sessions"].append(s)
        if i % 2 == 1 and plan.null_pair_draws:
            a = out["sessions"][i - 1]
            X, L = np.vstack([a.X, s.X]), np.concatenate([a.L, s.L])
            g = np.concatenate([a.groups, s.groups + a.groups.max() + 1])
            for _ in range(plan.null_pair_draws):
                y0 = null_labels(len(L), rng)
                sc = mdl.cross_validate(X, L, y0, g, "ridge")
                out.setdefault("null_pairs", []).append((sc.r2, sc.auc))
        log(f"  main session {seed}: {s.n_used} of {s.n_total} hits, R2 {ridge.r2:+.3f}, AUC {ridge.auc:.3f} "
            f"({time.perf_counter() - t0:.0f} s)")
    return out


def run_grids(plan: Plan, models: list[dict[str, Any]], log: Any) -> dict[str, list[sim.Grid]]:
    out: dict[str, list[sim.Grid]] = {"speed": [], "distance": []}
    for seed, m in zip(plan.grid_seeds, models):
        out["speed"].append(sim.confound_grid(synth.MAIN, seed, "speed", plan.speeds_mps, plan.grid_contacts,
                                              m["ridge"], m["no_loudness"]))
        out["distance"].append(sim.confound_grid(synth.MAIN, seed, "distance", plan.distances_m, plan.grid_contacts,
                                                 m["ridge"], m["no_geometry"]))
        log(f"  confound grids {seed}: done")
    return out


def run_mismatch(plan: Plan, models: list[dict[str, Any]], log: Any) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {"r2": [], "auc": [], "transfer_r2": [], "transfer_auc": [], "used": [], "total": []}
    for seed in plan.mismatch_seeds:
        s = sim.session(synth.MISMATCH, seed, plan.blocks, plan.per_block)
        sc = mdl.cross_validate(s.X, s.L, s.y, s.groups, "ridge")
        out["r2"].append(sc.r2)
        out["auc"].append(sc.auc)
        out["used"].append(s.n_used)
        out["total"].append(s.n_total)
        if models:
            pred = models[0]["ridge"].predict(s.X, s.L)
            out["transfer_r2"].append(mdl.r_squared(s.y, pred))
            out["transfer_auc"].append(mdl.auc(s.y > OFF_CENTRE_M, pred))
        log(f"  mismatch session {seed}: R2 {sc.r2:+.3f}, AUC {sc.auc:.3f}")
    return out


def run_wall_swap(plan: Plan) -> dict[str, int]:
    """S6: for hits from the first main session, swap in the wall onset three ways; every one must be refused, and
    the racket onset of the same hits must be accepted (so the check is not passed by refusing everything)."""
    tried = refused = racket_ok = 0
    block = synth.draw_block(synth.MAIN, plan.main_seeds[0], 0)
    for k in range(plan.wall_swaps):
        spec = synth.draw_hit(synth.MAIN, plan.main_seeds[0], block, k)
        audio = synth.render(synth.MAIN, spec)
        try:
            _, hit = synth.paired_racket_window(audio)
        except SoundprintError:
            continue
        racket_ok += 1
        row = {"hit_id": k, "t_contact_s": hit.racket.t, "t_wall_s": hit.wall.t}
        for attempt in (lambda: win.from_hit(audio, hit, use=hit.wall), lambda: win.from_event(audio, hit.wall),
                        lambda: win.from_row(audio, row, t_s=row["t_wall_s"])):
            tried += 1
            try:
                attempt()
            except WallSoundError:
                refused += 1
    return {"tried": tried, "refused": refused, "racket_accepted": racket_ok, "hits": plan.wall_swaps}


def run_realism(plan: Plan) -> dict[str, Any]:
    """R0: the repo's slowed-audio measure (acoustic.slowed.impact_high_vs_mid_db, every strong impact, racket and
    wall) on 20 MOCK clips of the first main session joined end to end, to set beside the real recordings'."""
    from acoustic.audio import Audio
    from acoustic.slowed import impact_high_vs_mid_db

    block = synth.draw_block(synth.MAIN, plan.main_seeds[0], 0)
    x = np.concatenate([synth.render(synth.MAIN, synth.draw_hit(synth.MAIN, plan.main_seeds[0], block, k)).samples
                        for k in range(20)])
    ratio, count = impact_high_vs_mid_db(Audio(samples=x, rate=synth.RATE, source="MOCK", original_rate=synth.RATE))
    return {"ratio_db": ratio, "impacts": count}


def run_tests() -> dict[str, Any]:
    """S7: the package's tests, in this process, one thread as the caller set it."""
    import pytest

    buf = stdio.StringIO()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(buf):
        code = pytest.main([str(TESTS_DIR), "-q", "-p", "no:cacheprovider"])
    seconds = time.perf_counter() - t0
    last = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    return {"exit_code": int(code), "seconds": seconds, "last_line": last[-1] if last else ""}


def synthetic_checks(plan: Plan = PLAN, log: Any = print) -> list[Check]:
    main = run_main(plan, log)
    grids = run_grids(plan, main["models"], log)
    mism = run_mismatch(plan, main["models"], log)
    swap = run_wall_swap(plan)
    real0 = run_realism(plan)
    checks: list[Check] = []
    by_c = "favoured by construction: the MOCK model plants the features the estimator reads"
    if np.isfinite(real0["ratio_db"]) and real0["ratio_db"] > R0_REAL_DB[1]:
        by_c += "; MOCK impacts are brighter than every real clip (row R0)"
    checks.append(Check("U", "MOCK hits whose racket sound acoustic.events found and paired", f"{main['used']} of "
                        f"{main['total']}", "", "REPORT", details={"used": main["used"], "total": main["total"]}))
    r2 = np.array([s.r2 for s in main["ridge"]])
    res, mark = verdict(float(r2.mean()), S1_BAR, True)
    checks.append(Check("S1", f"held-out R2, ridge, contact distance, mean of {len(r2)} sessions [range]",
                        f"{r2.mean():+.3f} [{r2.min():+.3f}, {r2.max():+.3f}]", f">= {S1_BAR}", res,
                        _notes(mark, by_c), {"per_session": r2}))
    r2k = np.array([s.r2 for s in main["knn"]])
    checks.append(Check("S1k", "held-out R2, k-nearest-neighbours baseline, mean [range]",
                        f"{r2k.mean():+.3f} [{r2k.min():+.3f}, {r2k.max():+.3f}]", "", "REPORT",
                        details={"per_session": r2k}))
    au = np.array([s.auc for s in main["ridge"]])
    res, mark = verdict(float(au.mean()), S2_BAR, True)
    checks.append(Check("S2", "AUC clean against off-centre (over 4 cm), ridge, mean [range]",
                        f"{au.mean():.3f} [{au.min():.3f}, {au.max():.3f}]", f">= {S2_BAR}", res, _notes(mark, by_c),
                        {"per_session": au}))
    auk = np.array([s.auc for s in main["knn"]])
    checks.append(Check("S2k", "AUC, k-nearest-neighbours baseline, mean [range]",
                        f"{auk.mean():.3f} [{auk.min():.3f}, {auk.max():.3f}]", "", "REPORT"))
    aup = np.array([s.auc_pooled for s in main["ridge"]])
    checks.append(Check("S2p", "AUC ranked by raw pooled predictions (fold intercepts left in), mean",
                        f"{aup.mean():.3f}", "", "REPORT"))
    ba = np.array([s.balanced_accuracy() for s in main["ridge"]])
    off = np.mean([np.mean(s.y > OFF_CENTRE_M) for s in main["sessions"]])
    checks.append(Check("S2a", "fixed 4 cm classifier: balanced accuracy; share off-centre", f"{ba.mean():.3f}; "
                        f"{off:.1%}", "", "REPORT"))
    edges = sum(s.at_edge for s in main["ridge"])
    folds = sum(len(s.settings) for s in main["ridge"])
    kedges = sum(s.at_edge for s in main["knn"])
    alphas = sorted({a for s in main["ridge"] for a in s.settings})
    checks.append(Check("E", "settings chosen at the end of their grid: ridge penalty; k", f"{edges} of {folds}; "
                        f"{kedges} of {folds}", "", "REPORT",
                        details={"alphas_chosen": alphas, "grid": list(mdl.ALPHAS), "k_grid": list(mdl.NEIGHBOURS)}))
    for cid, kind, bar, raw_id, raw_what, vals in (
            ("S3", "speed", S3_BAR_M, "S3r", "loudness normalisation", plan.speeds_mps),
            ("S4", "distance", S4_BAR_M, "S4r", "distance normalisation", plan.distances_m)):
        gl = grids[kind]
        moves = np.concatenate([g.moves for g in gl]) if gl else np.array([])
        raw = np.concatenate([g.moves_raw for g in gl]) if gl else np.array([])
        dropped = sum(g.dropped for g in gl)
        n = sum(g.n_contacts for g in gl)
        med = float(np.median(moves)) if moves.size else float("nan")
        res, mark = verdict(med, bar, False)
        span = f"{vals[0]:g} to {vals[-1]:g} {'m/s' if kind == 'speed' else 'm'}"
        what = (f"contact fixed, ball speed {span}: median move of prediction" if kind == "speed"
                else f"contact fixed, phone moved {span}: median move of prediction")
        checks.append(Check(cid, what, f"{100 * med:.2f} cm ({moves.size} of {n} contacts)", f"<= {100 * bar:g} cm",
                            res, mark, {"moves_m": moves, "dropped": dropped}))
        rmed = float(np.median(raw)) if raw.size else float("nan")
        checks.append(Check(raw_id, f"the same without the {raw_what}", f"{100 * rmed:.2f} cm", "", "REPORT"))
    null = np.array(main["null"], dtype=float)
    ok_r2 = null[:, 0] <= S5_R2_MAX
    ok_auc = (null[:, 1] >= S5_AUC_BAND[0]) & (null[:, 1] <= S5_AUC_BAND[1])
    share = float(np.mean(ok_r2 & ok_auc))
    res, mark = verdict(share, S5_SHARE, True)
    checks.append(Check("S5", f"null world: runs with R2 <= {S5_R2_MAX} and AUC in {S5_AUC_BAND[0]} to "
                        f"{S5_AUC_BAND[1]}", f"{share:.1%} of {len(null)}", f">= {S5_SHARE:.0%}", res,
                        _notes(mark, "any pass of a 95% bar is within 10% of it" if mark else ""),
                        {"r2": null[:, 0], "auc": null[:, 1]}))
    hsd = _hanley_sd(float(np.mean(null[:, 2])), float(np.mean(null[:, 3] - null[:, 2])))
    checks.append(Check("S5a", "null: share R2 <= 0.02; share AUC in band; mean AUC; AUC sd",
                        f"{ok_r2.mean():.1%}; {ok_auc.mean():.1%}; {null[:, 1].mean():.3f}; {null[:, 1].std():.3f}",
                        "", "REPORT", details={"mean_r2": float(null[:, 0].mean())}))
    ctrl = null[:, 4]
    checks.append(Check("S5c", "control: the same null labels ranked by random scores: in band; AUC sd (theory)",
                        f"{np.mean((ctrl >= S5_AUC_BAND[0]) & (ctrl <= S5_AUC_BAND[1])):.1%}; {ctrl.std():.3f} "
                        f"({hsd:.3f})", "", "REPORT"))
    pooled = null[:, 7]
    checks.append(Check("S5p", "null ranked by raw pooled predictions: AUC in band; mean AUC; sd",
                        f"{np.mean((pooled >= S5_AUC_BAND[0]) & (pooled <= S5_AUC_BAND[1])):.1%}; "
                        f"{pooled.mean():.3f}; {pooled.std():.3f}", "", "REPORT"))
    after = null[:, 8]
    checks.append(Check("S5q", "null: the same fitted scores, labels re-permuted within blocks after fitting: in "
                        "band; sd", f"{np.mean((after >= S5_AUC_BAND[0]) & (after <= S5_AUC_BAND[1])):.1%}; "
                        f"{after.std():.3f}", "", "REPORT", AFTER))
    low, high = int(np.sum(null[:, 1] < S5_AUC_BAND[0])), int(np.sum(null[:, 1] > S5_AUC_BAND[1]))
    checks.append(Check("S5s", f"null: runs with AUC below {S5_AUC_BAND[0]}; above {S5_AUC_BAND[1]}",
                        f"{low}; {high} (of {len(null)})", "", "REPORT", AFTER))
    pairs = np.array(main.get("null_pairs", []), dtype=float).reshape(-1, 2)
    if len(pairs):
        okp = (pairs[:, 0] <= S5_R2_MAX) & (pairs[:, 1] >= S5_AUC_BAND[0]) & (pairs[:, 1] <= S5_AUC_BAND[1])
        checks.append(Check("S5b", "null with two sessions pooled (twice the hits): S5's share; AUC sd",
                            f"{okp.mean():.1%} of {len(pairs)}; {pairs[:, 1].std():.3f}", "", "REPORT"))
    checks.append(Check("S5e", "null: ridge penalty chosen at the end of its grid", f"{int(null[:, 5].sum())} of "
                        f"{int(null[:, 6].sum())} folds", "", "REPORT"))
    ok6 = swap["refused"] == swap["tried"] and swap["tried"] > 0 and swap["racket_accepted"] > 0
    checks.append(Check("S6", "wall onset swapped in (3 ways per hit): refused; racket onset accepted",
                        f"{swap['refused']} of {swap['tried']}; {swap['racket_accepted']} of {swap['hits']}",
                        "all refused", "PASS" if ok6 else "FAIL", "by construction: the code checks the label", swap))
    if plan.run_tests:
        t = run_tests()
        res, mark = verdict(t["seconds"], S7_BAR_S, False)
        if t["exit_code"] != 0:
            res, mark = "FAIL", f"tests exit {t['exit_code']}"
        checks.append(Check("S7", "package tests, one thread, in this process", f"{t['seconds']:.1f} s",
                            f"<= {S7_BAR_S:g} s", res, _notes(mark, t["last_line"]), t))
    else:
        checks.append(Check("S7", "package tests, one thread", "not timed in this run", f"<= {S7_BAR_S:g} s",
                            "NOT RUN"))
    if mism["r2"]:
        checks.append(Check("M1", "mismatch world (sound model partly wrong), retrained there: R2; AUC",
                            f"{np.mean(mism['r2']):+.3f}; {np.mean(mism['auc']):.3f}", "", "REPORT", details=mism))
        checks.append(Check("M2", "main-world model applied to the mismatch world: R2; AUC",
                            f"{np.mean(mism['transfer_r2']):+.3f}; {np.mean(mism['transfer_auc']):.3f}", "",
                            "REPORT"))
    checks.append(Check("R0", f"MOCK clips: 5-7.5 kHz vs 1-3 kHz in 8 ms after impacts (real: {R0_REAL_DB[1]:g} to "
                        f"{R0_REAL_DB[0]:g} dB)",
                        f"{real0['ratio_db']:.1f} dB ({real0['impacts']} impacts)", "", "REPORT",
                        "real range: the 14 Nov clips filmed and written at once, from acoustic/slowed.py (MEASURED)",
                        real0))
    w, mw = synth.MAIN, synth.MISMATCH
    for cid, what, value in (
            ("A1", "ASSUMED modes: string bed; frame bend; torsion (Hz)",
             f"{w.string_hz:g}; {w.frame_bend_hz:g}; {w.frame_torsion_hz:g}"),
            ("A2", "ASSUMED jitter per hit: mode amplitude; frequency",
             f"{w.amp_jitter:.0%}; {w.freq_jitter:.0%}"),
            ("A3", "ASSUMED contact spread sd u; v (cm); ball speed (m/s)",
             f"{100 * w.contact_sd_m[0]:g}; {100 * w.contact_sd_m[1]:g}; {w.speed_range_mps[0]:g} to "
             f"{w.speed_range_mps[1]:g}"),
            ("A4", "ASSUMED court: SNR (dB); RT60 low, mid, high (s); floor gain",
             f"{w.snr_db:g}; {w.rt60_s[0]:g}, {w.rt60_s[1]:g}, {w.rt60_s[2]:g}; {w.floor_gain:g}"),
            ("A5", "ASSUMED phone distance (m), block sd; hit sd; tape sd",
             f"{w.phone_distance_m:g}, {w.block_distance_sd_m:g}; {w.hit_distance_sd_m:g}; {w.tape_unc_m:g}"),
            ("A6", "ASSUMED string ring (ms), share lost at rim; frame, torsion decay (ms)",
             f"{1000 * w.string_tau_s:g}, {w.string_rim_drop:g}; {1000 * w.frame_tau_s:g}, "
             f"{1000 * w.torsion_tau_s:g}"),
            ("A7", "ASSUMED pop corner (kHz), rim dulling; speed powers; contact (ms), power",
             f"{w.pop_corner_hz / 1000:g}, {w.pop_dull:g}; {w.speed_exp_modes:g}, {w.speed_exp_pop:g}; "
             f"{1000 * w.contact_time_s:g}, {w.contact_time_exp:g}"),
            ("A8", "ASSUMED court volume (m^3); head radius (cm); air absorption at 8 kHz (dB/m)",
             f"{w.volume_m3:g}; {100 * w.head_radius_m:g}; {float(feat.air_absorption_db_per_m(8000.0)):.3f}"),
            ("A9", "ASSUMED wall above racket (dB); gap (ms); block tilt sd (dB/oct); string tension sd",
             f"3 to 9; 100 to 160; {w.block_tilt_db_per_oct:g}; {w.block_freq_jitter:.0%}"),
            ("A10", "ASSUMED mismatch: string, frame Hz; law; torsion; jitter; SNR dB; RT60 s",
             f"{mw.string_hz:g}, {mw.frame_bend_hz:g}; {mw.frame_law}; {'on' if mw.torsion else 'none'}; "
             f"{mw.amp_jitter:.0%}; {mw.snr_db:g}; {mw.rt60_s[0]:g}, {mw.rt60_s[1]:g}, {mw.rt60_s[2]:g}"),
            ("A11", "ASSUMED contact effects: frame g, floor, sq; torsion g, floor; decay x; J2 x; pop g, rim; "
             "pop ms, rim; rho cap" + ("" if _effects(w) == _effects(mw) else f" (mismatch: {_effects(mw)})"),
             _effects(w))):
        checks.append(Check(cid, what, value, "", "REPORT", details={"label": ASSUMED}))
    n_grid = len(plan.grid_seeds)
    for cid, what, value in (
            ("P1", "plan: sessions x blocks x hits; null runs (pooled); grids x contacts",
             f"{len(plan.main_seeds)} x {plan.blocks} x {plan.per_block}; "
             f"{len(plan.main_seeds) * plan.null_draws} ({len(plan.main_seeds) // 2 * plan.null_pair_draws}); "
             f"{n_grid} x {plan.grid_contacts}"),
            ("P2", "plan seeds: main; mismatch; grids (development and tests: 900000 up)",
             f"{plan.main_seeds[0]} to {plan.main_seeds[-1]}; {', '.join(map(str, plan.mismatch_seeds))}; "
             f"{plan.grid_seeds[0]} to {plan.grid_seeds[-1]}"),
            ("W1", "window: ms before, after the onset; FFT points; noise read from (ms before)",
             f"{1000 * WINDOW_BEFORE_S:g}, {1000 * WINDOW_AFTER_S:g}; {feat.NFFT}; "
             f"{1000 * NOISE_BEFORE_S[0]:g} to {1000 * NOISE_BEFORE_S[1]:g}"),
            ("W2", "bands (Hz): frame; string; high; string-mode search; mode ratio",
             f"{feat.FRAME_BAND_HZ[0]:g}-{feat.FRAME_BAND_HZ[1]:g}; {feat.STRING_BAND_HZ[0]:g}-"
             f"{feat.STRING_BAND_HZ[1]:g}; {feat.HIGH_BAND_HZ[0]:g}-{feat.HIGH_BAND_HZ[1]:g}; "
             f"{feat.STRING_SEARCH_HZ[0]:g}-{feat.STRING_SEARCH_HZ[1]:g}; {feat.MODE_RATIO:.3f}"),
            ("W3", "ridge penalties; k grid; off-centre line (cm)",
             f"{len(mdl.ALPHAS)} from {mdl.ALPHAS[0]:g} to {mdl.ALPHAS[-1]:g}; "
             f"{', '.join(map(str, mdl.NEIGHBOURS))}; {100 * OFF_CENTRE_M:g}")):
        checks.append(Check(cid, what, value, "", "REPORT"))
    return checks


# ---- the court check ------------------------------------------------------------------------------------------

def _not_run(what: str, value: str, message: str, label: str = NOT_COMPARED,
             details: dict[str, Any] | None = None) -> tuple[list[Check], int]:
    rule = (f"\nVerdict rule, fixed before any court data: AUC >= {COURT_AUC_BAR:.2f} and p < {COURT_P_BAR} from "
            f"{COURT_SHUFFLES} shuffles within blocks, with at least {COURT_MIN_HITS} hits in {COURT_MIN_BLOCKS} "
            f"blocks; added after the review of 8 Dec: at least {COURT_MIN_PER_SIDE} hits on each side of "
            f"{100 * OFF_CENTRE_M:g} cm and a finite AUC.")
    return [Check("C1", what, value, f">= {COURT_AUC_BAR:.2f}, p < {COURT_P_BAR}", "NOT RUN",
                  details={**(details or {}), "message": message + rule, "label": label})], 3


def _first(reasons: list[str], n: int = 3) -> str:
    return "; ".join(reasons[:n]) + (f"; and {len(reasons) - n} more" if len(reasons) > n else "")


def real_checks(session: str | None, labels: str = "racket", sessions_dir: Path | None = None,
                raw_dir: Path | None = None, frontier_dir: Path | None = None,
                shuffles: int = COURT_SHUFFLES) -> tuple[list[Check], int, dict[str, Any]]:
    """The court check. Exit 0 PASS, 1 FAIL (falsified), 2 input error (raised), 3 NOT RUN."""
    what = f"court: AUC clean against off-centre, labels from {labels} (PREDICTED against PREDICTED)"
    command = f"python -m soundprint.validate --real --session {session or 'NAME'} --labels {labels} --json"
    if session is None:
        checks, code = _not_run(what, "0 of 0 hits with a label", "NOT RUN: no session named. 0 hits were "
                                f"compared, so nothing passed. Once a session exists, run: {command}")
        return checks, code, {"label": NOT_COMPARED}
    session = sio.check_session_name(session)
    if not sio.session_exists(session, sessions_dir):
        checks, code = _not_run(what, "0 of 0 hits with a label", f"NOT RUN: no hit table for {session} in "
                                f"data/processed/sessions. 0 hits were compared, so nothing passed. Once it is built "
                                f"and has {labels} contact labels, run: {command}")
        return checks, code, {"label": NOT_COMPARED}
    data = sio.real_hits(session, labels, sessions_dir, raw_dir, frontier_dir)
    if data.n_labelled and not data.n_used:
        raise SoundprintError(f"none of the {data.n_labelled} labelled hits of {session} could be read: "
                              f"{_first(data.left_out)}")
    counts = (f"{data.n_used} of {data.n_rows} hits with a label and a usable racket window "
              f"({data.n_labelled} labelled)")
    if data.left_out:
        counts += f"; left out: {_first(data.left_out)}"
    label = MOCK if MOCK in (data.inputs_label, data.labels_label) else PREDICTED
    info = {"inputs_label": data.inputs_label, "labels_label": data.labels_label,
            "distance_label": data.distance_label, "n_rows": data.n_rows, "n_labelled": data.n_labelled,
            "n_used": data.n_used, "left_out": data.left_out[:50], "blocks": data.block_names, "label": label}
    n_blocks = len(set(data.groups.tolist()))
    n_off = int(np.sum(data.y > OFF_CENTRE_M))
    n_clean = data.n_used - n_off
    sides = f"{n_off} over {100 * OFF_CENTRE_M:g} cm, {n_clean} within"
    if data.n_used < COURT_MIN_HITS or n_blocks < COURT_MIN_BLOCKS:
        why = (f"need {COURT_MIN_HITS}" if data.n_used < COURT_MIN_HITS
               else f"{n_blocks} block(s), need {COURT_MIN_BLOCKS} to hold blocks out")
        scores: dict[str, Any] = {}
        if data.n_used >= 10 and n_blocks >= COURT_MIN_BLOCKS:
            sc = mdl.cross_validate(data.X, data.L, data.y, data.groups, "ridge")
            scores = {"auc": sc.auc, "r2": sc.r2, "note": "not a result: too few hits for a verdict"}
        checks, code = _not_run(what, f"no verdict: {data.n_used} of {data.n_rows} hits ({why})",
                                f"NOT RUN: {counts}; {why}. Nothing was judged, so nothing passed.", label,
                                {**info, "scores_not_a_result": scores})
        return checks, code, info
    if min(n_off, n_clean) < COURT_MIN_PER_SIDE:
        checks, code = _not_run(what, f"no verdict: {sides} (need {COURT_MIN_PER_SIDE} each)",
                                f"NOT RUN: {counts}; {sides}, so clean and off-centre hits can't be ranked. Check "
                                "that the label file gives u_m and v_m in metres. Nothing was judged.", label, info)
        return checks, code, info
    sc = mdl.cross_validate(data.X, data.L, data.y, data.groups, "ridge")
    if not np.isfinite(sc.auc):
        checks, code = _not_run(what, f"no verdict: AUC not finite ({data.n_used} of {data.n_rows} hits)",
                                f"NOT RUN: {counts}; the held-out AUC is not a number. Nothing was judged.", label,
                                info)
        return checks, code, info
    rng = np.random.default_rng(20261208)
    null = []
    for _ in range(shuffles):
        ys = mdl.shuffle_within_blocks(data.y, data.groups, rng)
        null.append(mdl.cross_validate(data.X, data.L, ys, data.groups, "ridge").auc)
    p = (1 + int(np.sum(np.array(null) >= sc.auc))) / (shuffles + 1)
    ok = sc.auc >= COURT_AUC_BAR and p < COURT_P_BAR
    checks = [Check("C1", what, f"{sc.auc:.3f}, p {p:.3f} ({data.n_used} of {data.n_rows} hits)",
                    f">= {COURT_AUC_BAR:.2f}, p < {COURT_P_BAR}", "PASS" if ok else "FAIL", label,
                    {"auc": sc.auc, "p": p, "sides": sides, **info}),
              Check("C2", "court: held-out R2 of contact distance (REPORT)", f"{sc.r2:+.3f}", "", "REPORT", label)]
    return checks, (0 if ok else 1), info


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check soundprint's pass bars (report only).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="the MOCK simulations (S1 to S7)")
    mode.add_argument("--real", action="store_true", help="the court check on a session with contact labels")
    ap.add_argument("--seed-set", type=int, default=0, help="--synthetic: 0 is pre-registered; 1 and up re-run")
    ap.add_argument("--session", default=None, help="--real: the session's folder name")
    ap.add_argument("--labels", default="racket", choices=sio.LABEL_SOURCES, help="--real: whose contact points")
    ap.add_argument("--skip-tests", action="store_true", help="--synthetic: do not run and time the tests (S7)")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help=f"write the table here (default: a new file in {sio.REPORT_DIR})")
    args = ap.parse_args(argv)
    started = time.perf_counter()
    plan: Plan | None = None
    info: dict[str, Any] = {}
    try:
        if args.synthetic:
            plan = seed_set(args.seed_set)
            if args.skip_tests:
                plan = replace(plan, run_tests=False)
            checks = synthetic_checks(plan, log=_progress)
            code = 1 if any(c.result == "FAIL" for c in checks) else 0
            head = (f"every number is MOCK; seed set {args.seed_set}"
                    + (" (pre-registered)" if args.seed_set == 0 else " (a re-run on fresh seeds)"))
        else:
            checks, code, info = real_checks(args.session, args.labels)
            head = (f"inputs {info.get('inputs_label', 'none')}, labels {info.get('labels_label', 'none')}, "
                    f"phone distance {info.get('distance_label', 'none')}")
    except SoundprintError as exc:
        print(f"soundprint validate: input error: {exc}", file=sys.stderr)
        return 2
    runtime = time.perf_counter() - started
    print(f"soundprint validate --{'synthetic' if args.synthetic else 'real'}: {head}; report only")
    print(f"{'id':<4} {'what':<70} {'value':>32}  {'bar':>11}  result")
    for c in checks:
        print(c.line())
        if args.real and c.details.get("message"):
            print(c.details["message"])
    counts = {r: sum(c.result == r for c in checks) for r in ("PASS", "FAIL", "REPORT", "NOT RUN")}
    marginal = sum("MARGINAL" in c.note for c in checks)
    print(f"{counts['PASS']} PASS ({marginal} MARGINAL), {counts['FAIL']} FAIL, {counts['REPORT']} REPORT, "
          f"{counts['NOT RUN']} NOT RUN in {runtime:.0f} s; exit {code}")
    if args.json is not None:
        label = MOCK if args.synthetic else info.get("label", NOT_COMPARED)
        report = {"label": label, "report_only": REPORT_ONLY, "mode": "synthetic" if args.synthetic else "real",
                  "exit_code": code, "runtime_s": round(runtime, 1), "plan": None if plan is None else asdict(plan),
                  "worlds": {w.name: w.planted() for w in (synth.MAIN, synth.MISMATCH)} if args.synthetic else None,
                  "checks": [{"id": c.id, "what": c.what, "value": c.value, "bar": c.bar, "result": c.result,
                              "note": c.note, "label": label, "details": c.details} for c in checks]}
        name = (f"validate-synthetic-set{args.seed_set}-{_stamp()}.json" if args.synthetic
                else f"validate-real-{args.session or 'none'}-{_stamp()}.json")
        try:
            path = sio.write_json(sio.REPORT_DIR / name if args.json == "" else Path(args.json), report)
        except SoundprintError as exc:
            print(f"soundprint validate: {exc}", file=sys.stderr)
            return 2
        print(f"wrote {path}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
