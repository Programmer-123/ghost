"""Every feasible pass bar, measured and printed one line a check, and the real-data report. Owner: aryan.

    python -m feasible.validate --synthetic [--seed-set K] [--json [PATH]]
    python -m feasible.validate --smoke                       # a few players: prints SMOKE only, never PASS or FAIL
    python -m feasible.validate --real [--session NAME ...] [--json [PATH]]

A line reads: the check's id, PASS, FAIL, REPORT, NOT RUN or SMOKE, its label, what it checks, the value and the bar.
REPORT means there is no bar. A PASS within 10% of its bar says MARGINAL: for a share that must reach a bar b, it
means the share is below b + min(0.1 b, half of 1 - b), so for a 90% bar below 95% and for a 95% bar below 97.5%;
for a number that must stay at most b, above 0.9 b. Everything --synthetic prints is MOCK; the settings nobody
measured are printed first, marked ASSUMED.

Exit codes. --synthetic: 1 when any check FAILs, else 0. --smoke: 0 (it decides nothing). --real: 1 when the
pre-registered court test (C1) FAILs; 3 (NOT RUN) when no ghost could be checked against a player envelope or the
court test could not run, because nothing was decided; else 0 (the ghost rows are REPORT, PREDICTED). --real never
exits 0 after comparing nothing. 2: bad arguments or an input that can't be read (a damaged swing file, a null
joint, a missing folder, a session.yaml that will not parse): an error, never a verdict.

Seed set 0 is the registered run; --seed-set 1 and up re-run every check on fresh seeds. devtune.py's development
seeds (from 900000) are never used here.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from feasible import envelope as envm
from feasible import io, sim
from feasible.check import excesses, joint_excess, verdict
from feasible.core import (ANTHRO, ANTHRO_SOURCE, BODY_MASS_KG, BONE_TOL, CHAIN, DEV_BASE, DEV_FILTERS_MS,
                           DEV_MARGINS, FEASIBLE, FILTER_MS, FILTER_ORDER, INFEASIBLE, JOINTS, MARGIN, MIN_SWINGS,
                           MOCK, NOISE_DEPTH_FACTOR, NOISE_M, NOISE_SOURCE, POP_ROM, POP_ROM_LEFT_OUT,
                           POP_ROM_REGISTERED, POP_ROM_SOURCE, PREDICTED, QUANTILE, RACKET, REPORT_ONLY_LINE,
                           STRETCH_SHARE, UNUSABLE, WINDOW_MS, FeasibleError, Signals, Verdict)
from feasible.signals import swing_signals, window_frames
from model.fix import SIZE_STEPS
from physics.ghost import EDITS, FIXES, apply_fix
from physics import skeleton as sk
from physics.skeleton import to_array

PASS, FAIL, REPORT, NOT_RUN, SMOKE = "PASS", "FAIL", "REPORT", "NOT RUN", "SMOKE"
NO_NUMBERS = "no numbers"
F1_SHARE, F1_BINDING, F2_SHARE, F4_ERROR, F6_MS = 0.90, 0.90, 0.95, 0.10, 50.0
F1_EXCESS = (0.25, 0.60)  # ASSUMED: the planted excess on the one joint, a share of the planted limit
F1_MODES = ("amount", "speed")
# ASSUMED: the room the coach's SIZE_STEPS (model/fix.py) are shares of, for the MOCK ghosts and for a real swing
# whose own range is unknown. One edit unit each (physics/ghost.py EDITS).
FIX_ROOM = {"elbow_bend": 10.0, "shoulder_turn": 10.0, "wrist_early": 30.0, "stance_open": 10.0, "contact_shift": 0.05}
JOINT_FIXES = tuple(f for f, (edit, _) in FIXES.items() if edit != "wrist_roll")  # the roll fixes move no joint
SEED_STEP = 100_000


@dataclass(frozen=True)
class Sizes:
    players: int = 24
    learn: int = 20
    held: int = 20
    f1: int = 10
    f1_tries: int = 30
    fixes: int = 12
    mismatch: int = 8
    mirror: int = 6
    f4: int = 24


FULL = Sizes()
SMOKE_SIZES = Sizes(players=2, learn=12, held=4, f1=2, f1_tries=10, fixes=3, mismatch=1, mirror=1, f4=2)


@dataclass(frozen=True)
class Check:
    id: str
    what: str
    value: str
    bar: str
    status: str
    label: str = MOCK
    marginal: bool = False
    numbers: dict[str, Any] = field(default_factory=dict)
    after_fix: bool = False  # PASS only because of the review's bone fix: FAIL under the registered rule

    def text(self) -> str:
        bar = f"   bar: {self.bar}" if self.bar else ""
        mark = "   MARGINAL: within 10% of the bar" if self.marginal and self.status == PASS else ""
        fix = ("   PASSES ONLY AFTER THE REVIEW'S BONE FIX (FAIL under the registered rule): not a clean pass"
               if self.after_fix and self.status == PASS else "")
        return f"{self.id:<5} {self.status:<7} [{self.label}] {self.what}: {self.value}{bar}{mark}{fix}"


def wrap(line: str, width: int = 118, indent: int = 14) -> list[str]:
    out, cur = [], ""
    for word in line.split(" "):
        if cur and len(cur) + 1 + len(word) > width:
            out.append(cur)
            cur = " " * indent + word
        else:
            cur = f"{cur} {word}" if cur else word
    return out + [cur]


MARGINAL_LINE = ("MARGINAL rule: a PASS within 10% of its bar is marked MARGINAL. For a share that must reach a bar b "
                 "it means below b + min(0.1 b, half of 1 - b): for a 90% bar below 95%, for a 95% bar below 97.5%, "
                 "and a 100% bar has no MARGINAL band. For a number that must stay at most b it means above 0.9 b")


def near_min_share(value: float, bar: float) -> bool:
    return bar <= value < bar + min(0.1 * bar, 0.5 * (1.0 - bar))


def near_max(value: float, bar: float) -> bool:
    return 0.9 * bar < value <= bar


def share(k: int, n: int) -> float:
    return k / n if n else float("nan")


def pct(x: float) -> str:
    return "undefined" if not math.isfinite(x) else f"{100 * x:.1f}%"


# ---- one MOCK player -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Tuning:
    """The settings devtune.py sweeps on development seeds; validate always uses the defaults (core.py)."""

    length_ms: float = FILTER_MS
    quantile: float = QUANTILE
    margin: float = MARGIN
    stretch: float = STRETCH_SHARE


def sig_of(P: np.ndarray, contact: int, hand: str = "R", length_ms: float = FILTER_MS) -> Signals:
    return swing_signals(P, sim.FPS, contact, hand, length_ms=length_ms)


def _max_other(ex: dict[str, float], joint: str) -> float:
    others = [v for j, v in ex.items() if j != joint]
    return max(others) if others else -np.inf


def planted_ghost(player: sim.Player, motions: dict[str, sim.Motion], planted: envm.Envelope, joint: str, mode: str,
                  target: float, contact: int, length_ms: float = FILTER_MS) -> tuple[np.ndarray | None, str]:
    """(P, "") of a ghost whose one joint is past the planted envelope by `target` (largest share over its
    quantities) and every other joint inside it; (None, why) when it can't be made."""
    def look(k: float) -> tuple[np.ndarray, dict[str, float]]:
        P, _ = sim.swing_array(sim.scaled(motions, joint, mode, k), player.body)
        return P, joint_excess(sig_of(P, contact, length_ms=length_ms), planted)

    _, ex1 = look(1.0)
    if max(ex1.values()) > 0:
        return None, "its base swing is already past the planted envelope"
    lo, hi = 1.0, 1.25
    _, ex = look(hi)
    while ex[joint] < target and hi < 8.0:
        lo, hi = hi, hi * 1.5
        _, ex = look(hi)
    if ex[joint] < target:
        return None, f"{mode} on {joint} never reaches the excess (the inside angle folds at 180 deg)"
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        _, ex = look(mid)
        if ex[joint] < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-4:
            break
    P, ex = look(hi)
    if _max_other(ex, joint) > 0:
        return None, "another joint is past the planted envelope too"
    return P, ""


def run_player(seed: int, sizes: Sizes, world: str = "planted", mirror: bool = False,
               noise: bool = True, tune: Tuning = Tuning()) -> dict[str, Any]:
    """Every record one MOCK player gives F1, F2, F3, F5, F6 and the REPORT rows."""
    rng = np.random.default_rng(seed)
    player = sim.draw_player(rng, world)
    rng_plant, rng_noise, rng_ghost = (np.random.default_rng(seed + k) for k in (1, 2, 3))
    _, contact = sim.times()

    def sg(P: np.ndarray, hand: str = "R") -> Signals:
        return sig_of(P, contact, hand, tune.length_ms)

    def learn(P_list: list[np.ndarray], hand: str = "R") -> envm.Envelope:
        return envm.learn([sg(P, hand) for P in P_list], tune.quantile, tune.margin)

    planted = envm.support([sg(sim.swing_array(sim.draw_swing(player, rng_plant), player.body)[0])
                            for _ in range(sim.PLANTED_DRAWS)])
    learn_P = [sim.swing_array(sim.draw_swing(player, rng), player.body)[0] for _ in range(sizes.learn)]
    learn_N = [sim.add_noise(P, rng_noise) for P in learn_P] if noise else []
    env_c = learn(learn_P)
    env_n = learn(learn_N) if noise else None
    out: dict[str, Any] = {"held": [], "f1": [], "f1_rejected": {}, "fixes": [], "mirror": [], "mirror_reg": [],
                           "ms": []}
    if noise:  # how much the ASSUMED noise inflates each learned limit (R5): noisy limit / clean limit
        out["inflation"] = {f"{j} {q}": (env_n.limits[(j, q)].high / env_c.limits[(j, q)].high if q != "rom" else
                                         (env_n.limits[(j, q)].high - env_n.limits[(j, q)].low)
                                         / (env_c.limits[(j, q)].high - env_c.limits[(j, q)].low))
                            for (j, q) in env_c.limits if (j, q) in env_n.limits}

    def timed(P: np.ndarray, env: envm.Envelope, base: Signals | None = None,
              hand: str = "R") -> tuple[Verdict, Verdict]:
        """(verdict under the review's bone rule, verdict under the registered bone rule); only the first is timed."""
        t0 = time.perf_counter()
        sig = sg(P, hand)
        v = verdict(sig, env, base, tune.stretch)
        out["ms"].append(1000.0 * (time.perf_counter() - t0))
        return v, (verdict(sig, env, base, tune.stretch, bone_rule="registered") if base is not None else v)

    held_P = []
    for _ in range(sizes.held):
        P = sim.swing_array(sim.draw_swing(player, rng), player.body)[0]
        held_P.append(P)
        rec = dict(zip(("clean", "clean_reg"), timed(P, env_c)))
        if noise:
            rec.update(zip(("noisy", "noisy_reg"), timed(sim.add_noise(P, rng_noise), env_n)))
        out["held"].append(rec)
    f1_P = []
    tries = 0
    while len(out["f1"]) < sizes.f1 and tries < sizes.f1_tries:
        tries += 1
        motions = sim.draw_swing(player, rng_ghost)
        joint = str(rng_ghost.choice(JOINTS))
        mode = str(rng_ghost.choice(F1_MODES))
        target = float(rng_ghost.uniform(*F1_EXCESS))
        P, why = planted_ghost(player, motions, planted, joint, mode, target, contact, tune.length_ms)
        if P is None:
            out["f1_rejected"][why] = out["f1_rejected"].get(why, 0) + 1
            continue
        f1_P.append((P, joint))
        rec = {"joint": joint, "mode": mode, "target": target, **dict(zip(("clean", "clean_reg"), timed(P, env_c)))}
        if noise:
            rec.update(zip(("noisy", "noisy_reg"), timed(sim.add_noise(P, rng_noise), env_n)))
        out["f1"].append(rec)
    out["f1_tries"] = tries
    fix_rows = []
    for _ in range(sizes.fixes):
        motions = sim.draw_swing(player, rng_ghost)
        P = sim.swing_array(motions, player.body)[0]
        fix = str(rng_ghost.choice(JOINT_FIXES))
        step = float(rng_ghost.choice(SIZE_STEPS))
        size = step * FIX_ROOM[FIXES[fix][0]]
        rec: dict[str, Any] = {"fix": fix, "size": size}
        PN = sim.add_noise(P, rng_noise) if noise else None
        try:
            G = to_array(apply_fix(sim.to_swing(P, contact, "mock"), fix, size))
            GN = to_array(apply_fix(sim.to_swing(PN, contact, "mock"), fix, size)) if noise else None
        except ValueError as exc:
            rec["made"], rec["why"] = False, str(exc)
            out["fixes"].append(rec)
            continue
        rec["made"] = True
        base = sg(P)
        rec["inside"] = max(joint_excess(sg(G), planted).values()) <= 0
        rec.update(zip(("clean", "clean_reg"), timed(G, env_c, base)))
        if noise:
            rec.update(zip(("noisy", "noisy_reg"), timed(GN, env_n, sg(PN))))
        out["fixes"].append(rec)
        fix_rows.append((P, G, fix, size))
    if mirror:
        env_m = learn([sim.mirror_array(P) for P in learn_P], "L")
        def pair(rec: dict[str, Any], vs: tuple[Verdict, Verdict] | None, why: str) -> None:
            out["mirror"].append((rec["clean"], vs[0] if vs else None, why))
            out["mirror_reg"].append((rec["clean_reg"], vs[1] if vs else None, why))
        for P, rec in zip(held_P, out["held"]):
            pair(rec, timed(sim.mirror_array(P), env_m, hand="L"), "held-out")
        for (P, _), rec in zip(f1_P, out["f1"]):
            pair(rec, timed(sim.mirror_array(P), env_m, hand="L"), "F1 ghost")
        made = [r for r in out["fixes"] if r["made"]]
        for (P, _, fix, size), rec in zip(fix_rows, made):
            M = sim.mirror_array(P)
            try:
                GM = to_array(apply_fix(sim.to_swing(M, contact, "mock", hand="L"), fix, size))
            except ValueError as exc:
                pair(rec, None, f"apply_fix {fix}: {exc}")
                continue
            pair(rec, timed(GM, env_m, sg(M, "L"), "L"), f"apply_fix {fix}")
    return out


def registered_view(run: dict[str, Any]) -> dict[str, Any]:
    """The same MOCK player's records with every verdict taken under the registered bone rule (before the review's
    fix). Records with no base swing have the same verdict under both rules."""
    def sw(r: dict[str, Any]) -> dict[str, Any]:
        r2 = dict(r)
        for key in ("clean", "noisy"):
            if key in r:
                r2[key] = r.get(key + "_reg", r[key])
        return r2
    return {**run, "held": [sw(r) for r in run["held"]], "f1": [sw(r) for r in run["f1"]],
            "fixes": [sw(r) for r in run["fixes"]], "mirror": run.get("mirror_reg", run["mirror"])}


# ---- the checks ------------------------------------------------------------------------------------------------

def f1_numbers(records: list[dict[str, Any]], key: str) -> tuple[int, int, int]:
    """(ghosts, called INFEASIBLE, of those with the right binding joint)."""
    n = len(records)
    inf = [r for r in records if r[key].verdict == INFEASIBLE]
    right = sum(r[key].binding_joint == r["joint"] for r in inf)
    return n, len(inf), right


def f2_numbers(records: list[dict[str, Any]], key: str) -> tuple[int, int, int]:
    """(swings, FEASIBLE, STRETCH)."""
    return (len(records), sum(r[key].verdict == FEASIBLE for r in records),
            sum(r[key].verdict == "STRETCH" for r in records))


def share_check(cid: str, what: str, k: int, n: int, bar: float, extra: str = "", smoke: bool = False,
                label: str = MOCK, numbers: dict[str, Any] | None = None) -> Check:
    s = share(k, n)
    value = f"{k} of {n} = {pct(s)}" + (f"; {extra}" if extra else "")
    nums = {"k": k, "n": n, "share": s, **(numbers or {})}
    if smoke:
        return Check(cid, what, value, f"at least {100 * bar:.0f}%", SMOKE, label, numbers=nums)
    if n == 0:
        return Check(cid, what, "NOT RUN: nothing to count", f"at least {100 * bar:.0f}%", FAIL, label,
                     numbers={"not_a_result": nums})
    ok = s >= bar
    return Check(cid, what, value, f"at least {100 * bar:.0f}%", PASS if ok else FAIL, label,
                 marginal=ok and near_min_share(s, bar), numbers=nums)


def gather(runs: list[dict[str, Any]], key: str) -> dict[str, list]:
    held = [r for run in runs for r in run["held"] if key in r]
    f1 = [r for run in runs for r in run["f1"] if key in r]
    fixes = [r for run in runs for r in run["fixes"] if r.get("made") and r.get("inside") and key in r]
    return {"held": held, "f1": f1, "fixes": fixes}


def bar_checks(g: dict[str, list], key: str, prefix: str, smoke: bool, label: str = MOCK) -> list[Check]:
    n1, inf, right = f1_numbers(g["f1"], key)
    nh, fh, sh = f2_numbers(g["held"], key)
    nf, ff, sf = f2_numbers(g["fixes"], key)
    wrong = {}
    for r in g["f1"]:
        if r[key].verdict == INFEASIBLE and r[key].binding_joint != r["joint"]:
            pair = f"{r['joint']} named {r[key].binding_joint}"
            wrong[pair] = wrong.get(pair, 0) + 1
    missed = {}
    for r in g["f1"]:
        if r[key].verdict != INFEASIBLE:
            k2 = f"{r['joint']} called {r[key].verdict}"
            missed[k2] = missed.get(k2, 0) + 1
    tag = {"clean": "", "noisy": " with ASSUMED joint noise"}[key]
    return [
        share_check(f"{prefix}1a", f"planted ghosts 25-60% past the planted envelope on one joint called INFEASIBLE"
                    f"{tag}", inf, n1, F1_SHARE, "missed: " + (", ".join(f"{k} {v}" for k, v in missed.items())
                                                              or "none"), smoke, label, {"missed": missed}),
        share_check(f"{prefix}1b", f"of those, the binding joint named correctly{tag}", right, inf, F1_BINDING,
                    "wrong: " + (", ".join(f"{k} {v}" for k, v in wrong.items()) or "none"), smoke, label,
                    {"wrong": wrong}),
        share_check(f"{prefix}2a", f"held-out normal swings (never used to learn) called FEASIBLE{tag}", fh, nh,
                    F2_SHARE, f"{sh} STRETCH, {nh - fh - sh} INFEASIBLE", smoke, label),
        share_check(f"{prefix}2b", f"physics.ghost.apply_fix ghosts inside the planted envelope called FEASIBLE{tag}",
                    ff, nf, F2_SHARE, f"{sf} STRETCH, {nf - ff - sf} INFEASIBLE", smoke, label),
    ]


def f4_check(seeds: list[int], smoke: bool) -> tuple[Check, list[str]]:
    errs: dict[str, list[float]] = {j: [] for j in CHAIN}
    tries = 0
    for s in seeds:
        rng = np.random.default_rng(s)
        player = sim.draw_player(rng)
        P, contact, true, used = sim.planted_chain(player, rng, BODY_MASS_KG)
        tries += used
        sig = sig_of(P, contact)
        for j in CHAIN:
            rec = float(np.max(np.abs(sig.power[j])))
            errs[j].append(abs(rec / true[j] - 1.0))
    allv = [e for v in errs.values() for e in v]
    med = float(np.median(allv)) if allv else float("nan")
    per = ", ".join(f"{j} {100 * float(np.median(v)):.1f}% (worst {100 * max(v):.1f}%)" for j, v in errs.items())
    value = (f"median {100 * med:.1f}% over {len(allv)} joint peaks of {len(seeds)} swings ({per}); "
             f"{tries} forward runs drawn for {len(seeds)} kept. PASSES PARTLY BY CONSTRUCTION: the inverse dynamics "
             "is checked against the package's own forward model, with the same masses and lengths")
    bar = "median at most 10%"
    nums = {"median": med, "per_joint": {j: v for j, v in errs.items()}, "runs": len(seeds), "forward_runs": tries}
    lines = [f"      F4 detail: {j}: " + ", ".join(f"{100 * e:.1f}%" for e in v) for j, v in errs.items()]
    if smoke:
        return Check("F4", "inverse dynamics recovers planted peak joint powers", value, bar, SMOKE,
                     numbers=nums), lines
    ok = med <= F4_ERROR
    return Check("F4", "inverse dynamics recovers planted peak joint powers", value, bar, PASS if ok else FAIL,
                 marginal=ok and near_max(med, F4_ERROR), numbers=nums), lines


def f4_wrist_row(f4: Check) -> Check:
    """REPORT, added after the review: F4's pooled median hides the joints; each joint's own median against 10%."""
    per = (f4.numbers.get("per_joint") or {}) if isinstance(f4.numbers, dict) else {}
    meds = {j: float(np.median(v)) for j, v in per.items() if len(v)}
    parts = [f"{j} {100 * m:.1f}% ({'meets' if m <= F4_ERROR else 'misses'} the bar alone)" for j, m in meds.items()]
    return Check("R8", "F4 joint by joint: each joint's own median error against F4's 10% bar (this row was added "
                 "after the review)", "; ".join(parts) or "none", "", REPORT,
                 numbers={"median_per_joint": meds, "added_after_review": True})


def assumed_lines(sizes: Sizes) -> list[str]:
    a = ANTHRO
    return [
        f"ASSUMED segment table ({ANTHRO_SOURCE}): " + "; ".join(
            f"{k} mass {v['mass']:.4f} of body mass" + (f", centre {v['com']:.4f}" if v['com'] else "")
            + f", radius of gyration {v['r']:.3f} of length"
            + (" (ASSUMED, not checked against de Leva's table)" if k == "trunk" else "") for k, v in a.items()),
        f"ASSUMED body mass {BODY_MASS_KG:g} kg (unless a session's session.yaml gives body_mass_kg); ASSUMED racket "
        f"{RACKET['mass_kg']:g} kg, {RACKET['length_m']:g} m, centre {RACKET['com_m']:g} m from the wrist, "
        "a uniform rod",
        f"ASSUMED population ranges of motion ({POP_ROM_SOURCE}), inside angles in deg: "
        + ", ".join(f"{j} {lo:g} to {hi:g}" for j, (lo, hi) in POP_ROM.items()) + "; shoulder turn has none; "
        f"{POP_ROM_LEFT_OUT[0]} left out ({POP_ROM_LEFT_OUT[1]}; registered table: wrist "
        f"{POP_ROM_REGISTERED['wrist'][0]:g} to {POP_ROM_REGISTERED['wrist'][1]:g})",
        f"ASSUMED joint noise for F3: {NOISE_M * 1000:g} mm a coordinate a frame, x{NOISE_DEPTH_FACTOR:g} along the "
        f"depth axis z ({NOISE_SOURCE})",
        f"settings fixed before results: filter and margin chosen by devtune.py on development seeds (from "
        f"{DEV_BASE}) from filters {', '.join(f'{x:g}' for x in DEV_FILTERS_MS)} ms and margins "
        f"{', '.join(f'{100 * x:g}' for x in DEV_MARGINS)}%; quantile, stretch share and minimum swings fixed before "
        f"the sweep. Filter Savitzky-Golay {FILTER_MS:g} ms asked, which is {window_frames(240.0)} frames "
        f"({1000 * window_frames(240.0) / 240:.1f} ms) at 240 fps and {window_frames(120.0)} frames "
        f"({1000 * window_frames(120.0) / 120:.1f} ms) at 120 fps, order {FILTER_ORDER}; window {WINDOW_MS[0]:g} "
        f"ms before to {WINDOW_MS[1]:g} ms after contact; limit = {QUANTILE:g} quantile of the player's swings plus "
        f"{100 * MARGIN:g}%; STRETCH up to {100 * STRETCH_SHARE:g}% past a limit; player envelope from at least "
        f"{MIN_SWINGS} swings; bones: no frame longer than the base swing's own longest plus {100 * BONE_TOL:g}% "
        f"of the bone (the review's one-sided rule; registered rule: within {100 * BONE_TOL:g}% frame by frame, "
        "printed beside any row it changes)",
        f"ASSUMED planted sizes (MOCK): {sizes.players} players x {sizes.learn} learning swings, {sizes.held} held-out "
        f"swings, up to {sizes.f1} planted ghosts ({sizes.f1_tries} tries), {sizes.fixes} apply_fix ghosts each; "
        f"planted excess {100 * F1_EXCESS[0]:g} to {100 * F1_EXCESS[1]:g}% on one joint by a larger amount or a "
        f"shorter move; planted envelope = extremes of {sim.PLANTED_DRAWS} noise-free swings; swing spread "
        f"{sim.SWING_SPREAD}; apply_fix sizes = SIZE_STEPS {tuple(SIZE_STEPS)} x room {FIX_ROOM}",
        f"ASSUMED mismatch world (REPORT, registered before results): effort = {sim.MISMATCH_EFFORT[0]:g} + "
        f"{sim.MISMATCH_EFFORT[1]:g} x Beta({sim.MISMATCH_EFFORT[2]:g}, {sim.MISMATCH_EFFORT[3]:g}), so the player "
        f"reaches their capacity only in rare efforts; {sizes.mismatch} players",
    ]


def build_checks(runs: list[dict[str, Any]], mm: list[dict[str, Any]], f4: Check, smoke: bool) -> list[Check]:
    """Every synthetic row from the players' records (one bone rule's view of them), in print order."""
    checks: list[Check] = []

    def add(c: Check) -> None:
        checks.append(c)

    clean, noisy = gather(runs, "clean"), gather(runs, "noisy")
    for c in bar_checks(clean, "clean", "F", smoke):
        add(c)
    noisy_checks = bar_checks(noisy, "noisy", "F3.", smoke)
    for c, c0 in zip(noisy_checks, checks[-4:]):
        moved = c.numbers.get("share", float("nan")) - c0.numbers.get("share", float("nan"))
        add(Check(c.id, c.what, f"{c.value}; moved {100 * moved:+.1f} points from {c0.id}", c.bar, c.status,
                  c.label, c.marginal, {**c.numbers, "moved_points": 100 * moved}))
    add(f4)
    pairs = [p for run in runs for p in run["mirror"]]
    same = sum(b is not None and a.verdict == b.verdict and a.binding_joint == b.binding_joint for a, b, _ in pairs)
    diffs = [f"{why}: {a.verdict} {a.binding_joint} vs {b.verdict if b else 'not made'} {b.binding_joint if b else ''}"
             for a, b, why in pairs if b is None or a.verdict != b.verdict or a.binding_joint != b.binding_joint]
    c5 = share_check("F5", "left-handed mirror (x negated, left and right swapped, apply_fix run left-handed) "
                     "gives the same verdict and binding joint", same, len(pairs), 1.0,
                     "differences: " + ("; ".join(diffs[:5]) or "none"), smoke, numbers={"differences": diffs})
    add(c5)
    ms = [m for run in runs for m in run["ms"]]
    p95 = float(np.percentile(ms, 95)) if ms else float("nan")
    value = (f"95th percentile {p95:.1f} ms, median {float(np.median(ms)):.1f} ms over {len(ms)} ghost checks "
             "(signals, inverse dynamics and verdict; apply_fix itself not timed), one thread")
    add(Check("F6", "time to check one ghost", value, "95th percentile under 50 ms",
              SMOKE if smoke else (PASS if p95 < F6_MS else FAIL), marginal=near_max(p95, F6_MS), numbers={"p95": p95}))
    tries = sum(run["f1_tries"] for run in runs)
    made = sum(len(run["f1"]) for run in runs)
    rej: dict[str, int] = {}
    for run in runs:
        for why, n in run["f1_rejected"].items():
            rej[why] = rej.get(why, 0) + n
    add(Check("R1", "planted ghosts made with exactly one joint past the planted envelope", f"{made} of {tries} tries;"
              " not made: " + ("; ".join(f"{w} ({n})" for w, n in rej.items()) or "none"), "", REPORT,
              numbers={"made": made, "tries": tries, "rejected": rej}))
    fx = [r for run in runs for r in run["fixes"]]
    notmade = [r for r in fx if not r["made"]]
    outside = [r for r in fx if r["made"] and not r["inside"]]
    out_v = {}
    for r in outside:
        out_v[r["clean"].verdict] = out_v.get(r["clean"].verdict, 0) + 1
    add(Check("R2", "apply_fix ghosts left out of F2b", f"{len(outside)} of {len(fx)} past the planted envelope "
              f"(verdicts {out_v or 'none'}), {len(notmade)} not made by apply_fix (it refused the size)", "", REPORT,
              numbers={"outside": len(outside), "not_made": len(notmade), "of": len(fx), "verdicts": out_v}))
    kept = [r["clean"].order_kept for r in clean["fixes"] if r["clean"].order_kept is not None]
    add(Check("R3", "apply_fix ghosts that keep the base swing's order of peak speeds (shoulder turn, shoulder, elbow,"
              " wrist); REPORT only, the evidence for the order in squash is weaker than for the limits",
              f"{sum(kept)} of {len(kept)} = {pct(share(sum(kept), len(kept)))}", "", REPORT))
    binds: dict[str, dict[str, int]] = {"held-out swings": {}, "apply_fix ghosts": {}}
    for name, recs in (("held-out swings", clean["held"]), ("apply_fix ghosts", clean["fixes"])):
        for r in recs:
            if r["clean"].verdict != FEASIBLE:
                key = f"{r['clean'].binding_joint} {r['clean'].binding_quantity} ({r['clean'].verdict})"
                binds[name][key] = binds[name].get(key, 0) + 1
    add(Check("R6", "what bound the F2a swings and F2b ghosts that were not FEASIBLE, noise-free (this row was added "
              "after seed set 0's results were seen)", "; ".join(f"{n}: " + (", ".join(f"{k} {c}" for k, c in
                                                                                  sorted(d.items())) or "none")
                                                                for n, d in binds.items()), "", REPORT,
              numbers={"binding": binds, "added_after_results": True}))
    noisy = gather(runs, "noisy")
    if noisy["held"] or noisy["fixes"]:
        nb: dict[str, dict[str, int]] = {"held-out swings": {}, "apply_fix ghosts": {}}
        for name, recs in (("held-out swings", noisy["held"]), ("apply_fix ghosts", noisy["fixes"])):
            for r in recs:
                if r["noisy"].verdict != FEASIBLE:
                    q = "bones" if r["noisy"].binding_joint == "bones" else str(r["noisy"].binding_quantity)
                    nb[name][q] = nb[name].get(q, 0) + 1
        add(Check("R10", "what bound the F3.2a swings and F3.2b ghosts that were not FEASIBLE, with the ASSUMED noise, "
                  "by quantity (this row was added after the review)",
                  "; ".join(f"{n} ({len(noisy['held'] if n.startswith('held') else noisy['fixes'])}): "
                            + (", ".join(f"{k} {c}" for k, c in sorted(d.items())) or "none") for n, d in nb.items()),
                  "", REPORT, numbers={"binding": nb, "added_after_review": True}))
    infl: dict[str, list[float]] = {}
    for run in runs:
        for key, r in run.get("inflation", {}).items():
            infl.setdefault(key, []).append(r)
    med = {k: float(np.median(x)) for k, x in infl.items()}
    add(Check("R5", "how much the ASSUMED joint noise inflates each learned limit (noisy over noise-free; for a range, "
              "its width), median over players; a planted 25% excess hides inside an inflation above 1.25 / 1.15",
              ", ".join(f"{k} x{r:.2f}" for k, r in med.items()) or "none", "", REPORT, numbers={"median": med}))
    gm = gather(mm, "clean")
    for c in bar_checks(gm, "clean", "R4.", smoke=True):
        add(Check(c.id, "mismatch world: " + c.what, c.value, c.bar, REPORT, c.label, numbers=c.numbers))
    return checks


def short(c: Check) -> str:
    n = c.numbers
    if "k" in n and "n" in n:
        return f"{n['k']} of {n['n']} = {pct(share(n['k'], n['n']))} ({c.status})"
    return f"{c.value} ({c.status})"


def merge_registered(new: list[Check], reg: list[Check]) -> list[Check]:
    """Each row as computed with the review's bone rule; where the registered rule gives another value, that value is
    printed beside it, and a row that passes only because of the fix is marked so (never a clean pass)."""
    out = []
    for c, c0 in zip(new, reg):
        if c.id != c0.id:
            raise RuntimeError(f"rows out of step: {c.id} vs {c0.id}")
        if c.value == c0.value and c.status == c0.status:
            out.append(c)
            continue
        flipped = c0.status == FAIL and c.status == PASS
        out.append(Check(c.id, c.what, f"{c.value}; registered bone rule, before the review's fix: {short(c0)}", c.bar,
                         c.status, c.label, c.marginal, {**c.numbers, "registered_bone_rule": c0.numbers,
                                                          "registered_status": c0.status}, after_fix=flipped))
    return out


def synthetic_checks(k: int, sizes: Sizes, smoke: bool, say=print) -> tuple[list[Check], dict[str, Any]]:
    base = SEED_STEP * (k + 1)
    runs = []
    for i in range(sizes.players):
        runs.append(run_player(base + 10 * i, sizes, mirror=i < sizes.mirror))
    f4, f4_lines = f4_check([base + 50_000 + i for i in range(sizes.f4)], smoke)
    mm = [run_player(base + 70_000 + 10 * i, sizes, world="mismatch", noise=False) for i in range(sizes.mismatch)]
    new = build_checks(runs, mm, f4, smoke)
    reg = build_checks([registered_view(r) for r in runs], [registered_view(r) for r in mm], f4, smoke)
    checks = merge_registered(new, reg)
    checks.insert([c.id for c in checks].index("F4") + 1, f4_wrist_row(f4))
    for c in checks:
        for ln in wrap(c.text()):
            say(ln)
        if c.id == "F4":
            for ln in f4_lines:
                say(ln)
    return checks, {"seed_base": base, "players": sizes.players}




def summary(checks: list[Check]) -> str:
    kinds = (PASS, FAIL, REPORT, NOT_RUN, SMOKE)
    count = {k: sum(c.status == k and not (k == PASS and c.after_fix) for c in checks) for k in kinds}
    words = ", ".join(f"{n} {k}" for k, n in count.items() if n or k in (PASS, FAIL))
    failed = [c.id for c in checks if c.status == FAIL]
    fixed = [c.id for c in checks if c.status == PASS and c.after_fix]
    marginal = [c.id for c in checks if c.marginal and c.status == PASS]
    return words + (f"; FAILED: {', '.join(failed)}" if failed else "") + (
        f"; PASS ONLY AFTER THE REVIEW'S BONE FIX (not counted as PASS): {', '.join(fixed)}" if fixed else "") + (
        f"; MARGINAL: {', '.join(marginal)}" if marginal else "")


def as_report(checks: list[Check], mode: str, label: str | None, seconds: float, code: int,
              extra: dict[str, Any]) -> dict[str, Any]:
    return {"command": f"python -m feasible.validate --{mode}", "mode": mode, "label": label, "report_only": True,
            "seconds": round(seconds, 1), "exit_code": code, "summary": summary(checks),
            "checks": [{"id": c.id, "what": c.what, "value": c.value, "bar": c.bar, "status": c.status,
                        "label": c.label, "marginal": c.marginal, "numbers": c.numbers} for c in checks], **extra}


def synthetic_main(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    if args.seed_set < 0:
        raise FeasibleError("--seed-set must be 0 or more")
    json_path = io.check_json_path(args.json or io.default_report("smoke" if args.smoke else "synthetic")) \
        if args.json is not None else None
    sizes = SMOKE_SIZES if args.smoke else FULL
    head = ("feasible.validate --smoke: a few MOCK players; prints SMOKE only, never PASS or FAIL" if args.smoke else
            f"feasible.validate --synthetic: every number is MOCK; seed set {args.seed_set}"
            + (" (registered)" if args.seed_set == 0 else " (fresh seeds)"))
    for ln in wrap(head + ". " + REPORT_ONLY_LINE, indent=0):
        print(ln)
    for line in assumed_lines(sizes) + ([] if args.smoke else [MARGINAL_LINE]):
        for ln in wrap(line):
            print(ln)
    print("id    status  [label] what: value   bar")
    checks, extra = synthetic_checks(args.seed_set, sizes, args.smoke, say=lambda s: print(s, flush=True))
    code = 0 if args.smoke else (1 if any(c.status == FAIL or c.after_fix for c in checks) else 0)
    seconds = time.perf_counter() - t0
    print(f"{summary(checks)} in {seconds:.0f} s; exit {code}")
    if json_path is not None:
        mode = "smoke" if args.smoke else "synthetic"
        rep = as_report(checks, mode, MOCK, seconds, code, {"seed_set": args.seed_set, **extra})
        print(f"table written to {io.write_json(json_path, rep)}")
    return code


# ---- real data ---------------------------------------------------------------------------------------------------

def proposed_sizes(swing: dict[str, Any]) -> list[tuple[str, float, str]]:
    """[(fix, size, where the size comes from)]: the fault library's fix at its own amount (coach/faults.py), then
    every fix that moves a joint at SIZE_STEPS of the ASSUMED room (the learned model's sizes need the player's own
    range, which a lone swing file does not have)."""
    from coach.faults import detect_faults  # local: only --real needs the coach's fault library

    out = []
    try:
        for f in detect_faults(swing):
            if f["fix"] in JOINT_FIXES and f["ghost_ready"] and f["fix_amount"]:
                out.append((f["fix"], float(f["fix_amount"]), f"coach/faults.py {f['id']} amount"))
    except (ValueError, KeyError, TypeError):
        pass  # a swing the fault library can't measure proposes nothing from it
    for fix in JOINT_FIXES:
        room = FIX_ROOM[FIXES[fix][0]]
        for s in SIZE_STEPS:
            out.append((fix, s * room, f"SIZE_STEPS {s:g} x ASSUMED room {room:g} {EDITS[FIXES[fix][0]]['unit']}"))
    return out


@dataclass
class RealGhost:
    source: str
    swing_id: str
    fix: str
    size: float
    size_from: str
    verdict: Verdict | None
    envelope: str
    why: str = ""
    is_base: bool = False  # the unedited swing itself: shown beside its ghosts, never counted as a ghost
    bone: tuple[str, float, float] | None = None  # bones verdict: (bone, change %, the base's own spread of it %)
    registered: Verdict | None = None  # the verdict under the rules as registered, before the review's fixes


def bone_note(ghost: Any, base: Any, hand: str) -> tuple[str, float, float]:
    """(bone, growth %, spread %): the bone that grew most past the base swing's own longest for it (the review's
    one-sided rule, check.bone_change), as a share of the base's median, and how far that same bone already moves
    inside the base swing (largest minus smallest, over the median). Only `.bones` of each is read."""
    g, b = np.asarray(ghost.bones, dtype=float), np.asarray(base.bones, dtype=float)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(b, axis=0)
        rel = (g - np.nanmax(b, axis=0)) / med
        worst = np.where(np.isfinite(rel), rel, -np.inf).max(axis=0)
        spread = (np.nanmax(b, axis=0) - np.nanmin(b, axis=0)) / med
    k = int(np.argmax(worst))
    names = {v: n for n, v in sorted(vars(sk).items(), reverse=True)
             if n.isupper() and isinstance(v, int) and not isinstance(v, bool)}
    a, c = (list(sk.BONES) + list(sk.racket_bones(hand)))[k]
    return f"{names.get(a, a)}-{names.get(c, c)}", 100.0 * float(worst[k]), 100.0 * float(spread[k])


REAL_DECIDE = ("rom",)  # on real data only the ranges of motion decide; speed, acceleration and power are REPORT


def real_verdict(sig: Signals, env: envm.Envelope, base: Signals | None, skip: frozenset) -> Verdict:
    return verdict(sig, env, base, skip=skip, decide=REAL_DECIDE, unusable_when_empty=True)


def check_swing_ghosts(sid: str, swing: dict[str, Any], env: envm.Envelope, mass: float, source: str,
                       extra_ghosts: list[tuple[str, dict[str, Any]]] = ()) -> list[RealGhost]:
    """The swing itself and each of its ghosts. A ghost is judged only on checks its own swing passes: every limit
    the base swing breaks is dropped from its ghosts (and printed). Only ranges of motion decide (REAL_DECIDE)."""
    P, fps, contact, hand = io.even_run(swing)
    base = swing_signals(P, fps, contact, hand, mass)
    reg_env = envm.population(registered=True) if env.source == envm.POPULATION else env
    skip = frozenset((e.joint, e.quantity) for e in excesses(base, env) if e.share > 0)
    out = [RealGhost(source, sid, "none (the swing itself)", 0.0, "no edit",
                     verdict(base, env, base, decide=REAL_DECIDE), env.source, is_base=True,
                     registered=verdict(base, reg_env, base, bone_rule="registered"))]
    for fix, size, where in proposed_sizes(swing):
        try:
            g = apply_fix(swing, fix, size, hand=hand)
            G, gfps, gcontact, _ = io.even_run(g)
            gsig = swing_signals(G, gfps, gcontact, hand, mass)
            v = real_verdict(gsig, env, base, skip)
            note = bone_note(gsig, base, hand) if v.bones_ok is False else None
            out.append(RealGhost(source, sid, fix, size, where, v, env.source, bone=note,
                                 registered=verdict(gsig, reg_env, base, bone_rule="registered")))
        except ValueError as exc:
            out.append(RealGhost(source, sid, fix, size, where, None, env.source, f"not made: {exc}"))
    for name, g in extra_ghosts:
        try:
            G, gfps, gcontact, _ = io.even_run(g)
            gsig = swing_signals(G, gfps, gcontact, hand, mass)
            out.append(RealGhost(source, sid, name, float("nan"), "ghostgen", real_verdict(gsig, env, None, skip),
                                 env.source, registered=verdict(gsig, reg_env, None)))
        except ValueError as exc:
            out.append(RealGhost(source, sid, name, float("nan"), "ghostgen", None, env.source, f"not checked: {exc}"))
    return out


def ghostgen_ghosts(session: str, sessions_dir: Path | None, hit_ids: list[str]) -> tuple[dict[str, list], str]:
    """The ghostgen v2 ghost (hand 5 cm further in front, ASSUMED change) of each hit, or ({}, why not)."""
    try:
        from ghostgen import body, edit
        from ghostgen.fit import fit_session
        model, sess = fit_session(session, sessions_dir)
        out: dict[str, list] = {}
        for hid in hit_ids:
            if hid in sess["swings"]:
                swing, t_hit = sess["swings"][hid]
                ghost = edit.make_ghost(model, body.prepare(swing, t_hit, model.basis, model.hand), swing,
                                        {"hand_vs_front_foot_m": 0.05})
                out[hid] = [("ghostgen hand_vs_front_foot_m +0.05", ghost.swing)]
        return out, ""
    except ValueError as exc:
        return {}, f"ghostgen could not make its ghost: {exc}"


COURT_WHAT = ("court test (pre-registered, report only; re-registered on Tue 8 Dec 2026 after the review, before any "
              "session was read: ranges of motion only decide): the envelope from the first half of the session's "
              "usable swings (every hit with a swing file) in time order calls the second half FEASIBLE")
COURT_BAR = "at least 95% (the share F2a asks of held-out normal swings)"


LIMB_BONES = ("L_SH-L_EL", "L_EL-L_WR", "R_SH-R_EL", "R_EL-R_WR", "L_HIP-L_KNEE", "L_KNEE-L_ANKLE", "R_HIP-R_KNEE",
              "R_KNEE-R_ANKLE")


def jitter_row(committed: list[tuple[str, dict[str, Any]]]) -> Check:
    """REPORT, added after the review: frame-to-frame jitter of each hinge angle (RMS of the angle minus a 7-frame
    cubic Savitzky-Golay fit, inside the window) and how much the limb bones change inside the window, on the
    committed real swings, beside clean and noisy MOCK swings resampled to 120 fps under the ASSUMED noise."""
    from scipy.signal import savgol_filter

    from feasible.signals import fill_gaps, joint_angles, window
    pairs = list(sk.BONES)
    names = {v: n for n, v in sorted(vars(sk).items(), reverse=True)
             if n.isupper() and isinstance(v, int) and not isinstance(v, bool)}
    limb_idx = [i for i, (a, b) in enumerate(pairs) if f"{names.get(a)}-{names.get(b)}" in LIMB_BONES]

    def measure(P: np.ndarray, fps: float, c: int, hand: str) -> tuple[dict[str, float], float]:
        a = joint_angles(P, hand, c)
        w = window(len(P), fps, c)
        jit = {}
        for j in JOINTS:
            x = fill_gaps(a[j])
            if x is not None and len(x) >= 7:
                r = x - savgol_filter(x, 7, 3)
                jit[j] = float(np.sqrt(np.mean(r[w] ** 2)))
        b = sk.bone_lengths(P, hand)[w][:, limb_idx]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            spread = float(np.nanmax((np.nanmax(b, axis=0) - np.nanmin(b, axis=0)) / np.nanmedian(b, axis=0)))
        return jit, spread

    parts, nums = [], {}
    for rel, swing in committed:
        P, fps, c, hand = io.even_run(swing)
        jit, spread = measure(P, fps, c, hand)
        nums[rel] = {"jitter_deg": jit, "limb_bone_spread": spread}
        parts.append(f"REAL {rel.split('/')[-1]} ({fps:.0f} fps): " + ", ".join(f"{j} {v:.2f}" for j, v in jit.items())
                     + f" deg; limb bones change up to {100 * spread:.1f}%")
    rng = np.random.default_rng(31)
    player = sim.draw_player(rng)
    _, contact = sim.times()
    for label, noisy in (("MOCK clean, 120 fps", False), (f"MOCK with the ASSUMED noise, 120 fps", True)):
        jits, spreads = [], []
        for _ in range(10):
            P = sim.swing_array(sim.draw_swing(player, rng), player.body)[0]
            if noisy:
                P = sim.add_noise(P, rng)
            jit, spread = measure(P[::2], 120.0, contact // 2, "R")
            jits.append(jit)
            spreads.append(spread)
        med = {j: float(np.median([x[j] for x in jits if j in x])) for j in JOINTS}
        nums[label] = {"jitter_deg": med, "limb_bone_spread": float(np.median(spreads))}
        parts.append(f"{label} (median of 10 swings): " + ", ".join(f"{j} {v:.2f}" for j, v in med.items())
                     + f" deg; limb bones change up to {100 * float(np.median(spreads)):.1f}%")
    return Check("R9", "frame-to-frame jitter of each hinge angle (RMS of the angle minus a 7-frame cubic fit, inside "
                 "the window) and limb-bone change inside the window, real swings beside the ASSUMED noise model "
                 "(this row was added after the review; two swings that may already be smoothed)", "; ".join(parts),
                 "", REPORT, "MEASURED / MOCK", numbers={**nums, "added_after_review": True})


def court_check(session: str, sigs: list[Signals]) -> Check:
    """The pre-registered court test on one session's usable swings, in the hit table's time order."""
    half = len(sigs) // 2
    env = envm.learn(sigs[:half])
    vs = [verdict(s, env, decide=REAL_DECIDE) for s in sigs[half:]]
    k = sum(x.verdict == FEASIBLE for x in vs)
    binds: dict[str, int] = {}
    for x in vs:
        if x.verdict != FEASIBLE:
            key = f"{x.binding_joint} {x.binding_quantity}"
            binds[key] = binds.get(key, 0) + 1
    s = k / len(vs)
    value = (f"{session}: {k} of {len(vs)} later swings FEASIBLE = {pct(s)} against the envelope from the first "
             f"{half}; not FEASIBLE, by binding check: {binds or 'none'}")
    return Check("C1", COURT_WHAT, value, COURT_BAR, PASS if s >= F2_SHARE else FAIL, PREDICTED,
                 marginal=s >= F2_SHARE and near_min_share(s, F2_SHARE),
                 numbers={"session": session, "k": k, "n": len(vs), "share": s, "learned_from": half,
                          "binding": binds})


def real_main(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    json_path = io.check_json_path(args.json or io.default_report("real")) if args.json is not None else None
    sessions_dir = Path(args.sessions_dir) if args.sessions_dir else None
    for ln in wrap("feasible.validate --real: every verdict on a real swing is PREDICTED; masses, inertias and the "
                   "population ranges are ASSUMED. " + REPORT_ONLY_LINE, indent=0):
        print(ln)
    for ln in wrap(MARGINAL_LINE):
        print(ln)
    checks: list[Check] = []
    ghosts: list[RealGhost] = []
    lines: list[str] = []
    names = sorted(args.session) if args.session else io.data_sessions(sessions_dir)  # oldest first (date first)
    for name in names:  # every named session is checked before anything is read, so a bad name stops at once
        io.session_folder(name, sessions_dir)
    committed, notes = io.committed_swings()
    pop = envm.population()
    for rel, swing in committed:
        sid = str(swing.get("id"))
        lines.append(f"committed swing {rel} ({sid}): 1 swing of an unnamed player, fewer than {MIN_SWINGS}, so only "
                     "the ASSUMED population ranges of motion are checked (REPORT)")
        ghosts += check_swing_ghosts(sid, swing, pop, BODY_MASS_KG, rel)
    lines += notes
    envelopes = []
    court: Check | None = None
    for name in names:
        hits, rows = io.session_swings(name, sessions_dir)
        mass = io.session_mass(name)
        mass_word = f"{mass:g} kg from session.yaml" if mass else f"{BODY_MASS_KG:g} kg (ASSUMED)"
        sigs, bases = [], []
        for hid, swing in hits:
            try:
                P, fps, contact, hand = io.even_run(swing)
                sigs.append(swing_signals(P, fps, contact, hand, mass or BODY_MASS_KG))
                bases.append((hid, swing))
            except ValueError as exc:
                lines.append(f"{name} {hid}: left out ({exc})")
        env = envm.learn(sigs) if len(sigs) >= MIN_SWINGS else pop
        if court is None and len(sigs) >= 2 * MIN_SWINGS:
            court = court_check(name, sigs)
        envelopes.append({"session": name, "rows": rows, "swing_files": len(hits), "used": len(sigs),
                          "source": env.source, "mass": mass_word})
        if env.source == envm.PLAYER:
            lines.append(f"{name}: player envelope (PREDICTED) built from {len(sigs)} swings ({len(hits)} swing "
                         f"files, {rows} rows); body mass {mass_word}")
            for (j, q), lim in sorted(env.limits.items()):
                rng_ = f"{lim.low:.1f} to {lim.high:.1f}" if q == "rom" else f"{lim.high:.1f}"
                lines.append(f"   {j} {q}: {rng_} {'deg' if q == 'rom' else ''} from {lim.n} swings (PREDICTED"
                             + ("; masses and inertias ASSUMED)" if q == "power" else ")"))
        else:
            lines.append(f"{name}: {len(sigs)} usable swings, fewer than {MIN_SWINGS}: only the ASSUMED population "
                         "ranges of motion are checked (REPORT)")
        last = bases[-5:]  # the session's last five swings carry the ghosts: the coach's fix is for the last block
        gg, why = ghostgen_ghosts(name, sessions_dir, [h for h, _ in last]) if last else ({}, "no swings")
        if why:
            lines.append(f"{name}: {why} (the ghostgen ghost is NOT RUN for this session)")
        for hid, swing in last:
            ghosts += check_swing_ghosts(hid, swing, env, mass or BODY_MASS_KG, name, gg.get(hid, []))
    bases = [g for g in ghosts if g.is_base]
    ghosts = [g for g in ghosts if not g.is_base]
    made = [g for g in ghosts if g.verdict is not None]
    vs_player = [g for g in made if g.envelope == envm.PLAYER and g.verdict.verdict != UNUSABLE]
    m = len(ghosts)
    count = f"{len(vs_player)} of {m} ghosts checked against a player envelope"
    def ex_text(es: tuple) -> str:
        return ", ".join(f"{e.joint} {e.quantity} {100 * e.share:+.1f}%" for e in es) or "none"

    def report_text(v: Verdict) -> str:
        top = sorted((e for e in v.report_checks if e.share > 0), key=lambda e: -e.share)[:3]
        return f"; REPORT, not deciding: speed, acceleration and power past a limit: {ex_text(tuple(top))}" \
            if v.report_checks else ""

    for g in bases:
        v = g.verdict
        broke = tuple(e for e in v.checks + v.report_checks if e.share > 0)
        bind = f"{v.binding_joint} {v.binding_quantity} {v.excess_pct:+.1f}%" if v.binding_joint else "-"
        lines.append(f"   {g.source} {g.swing_id}, the swing itself before any fix: {v.verdict} [PREDICTED], binding "
                     f"{bind}, {v.n_checks} range checks "
                     f"({'ASSUMED population ranges only' if v.population_only else 'player envelope'}). Its ghosts "
                     f"are judged only on checks it passes itself; dropped from its ghosts: {ex_text(broke)} (since "
                     "the review saw the real output)")
    for g in ghosts:
        if g.verdict is None:
            lines.append(f"   {g.source} {g.swing_id} {g.fix} {g.size:.3g} ({g.size_from}): {g.why}")
            continue
        v = g.verdict
        where = "population ranges only (ASSUMED), REPORT" if v.population_only else "player envelope"
        bind = (f"{v.binding_joint} {v.binding_quantity} {v.excess_pct:+.1f}%" + (" of the bone" if
                v.binding_joint == "bones" else "")) if v.binding_joint else "-"
        bones = "-" if v.bones_ok is None else (
            f"kept (longest {100 * v.bone_change:+.1f}% of the bone past the base's own longest, "
            f"{100 * BONE_TOL:g}% allowed)" if v.bones_ok else "changed")
        lines.append(f"   {g.source} {g.swing_id} {g.fix} {g.size:.3g} ({g.size_from}): {v.verdict} [PREDICTED], "
                     f"binding {bind}; {v.n_checks} range checks, {len(v.dropped)} dropped; {where}; bones {bones}"
                     f"{report_text(v)}")
    jitter = jitter_row(committed)
    pop_all = [g for g in made if g.envelope == envm.POPULATION]
    pop_rows = [g for g in pop_all if g.verdict.verdict != UNUSABLE]
    unusable = len(pop_all) - len(pop_rows)
    tally: dict[str, int] = {}
    for g in pop_rows:
        tally[g.verdict.verdict] = tally.get(g.verdict.verdict, 0) + 1
    tally_reg: dict[str, int] = {}
    for g in pop_all:
        if g.registered is not None:
            tally_reg[g.registered.verdict] = tally_reg.get(g.registered.verdict, 0) + 1
    checks.append(Check("P1", "ghosts checked against the ASSUMED population ranges of motion only (REPORT rows; "
                        "changed after the review saw the real output: the wrist is out of the population table, "
                        "limits a ghost's own swing breaks are dropped, a ghost left with no check is UNUSABLE, and "
                        "the bone rule is the review's one-sided one)",
                        f"{len(pop_rows)} of {m} ghosts; verdicts {tally or 'none'}; {unusable} UNUSABLE, left out; "
                        f"under the rules as registered, before the review: {len(pop_all)} ghosts, verdicts "
                        f"{tally_reg or 'none'}", "", REPORT, PREDICTED if pop_rows else NO_NUMBERS,
                        numbers={"n": len(pop_rows), "verdicts": tally, "unusable": unusable,
                                 "registered_verdicts": tally_reg, "changed_after_review": True}))
    if vs_player:
        tv: dict[str, int] = {}
        for g in vs_player:
            tv[g.verdict.verdict] = tv.get(g.verdict.verdict, 0) + 1
        checks.append(Check("P2", "ghosts checked against the player's own envelope", f"{count}; verdicts {tv}", "",
                            REPORT, PREDICTED, numbers={"n": len(vs_player), "of": m, "verdicts": tv}))
    else:
        found = ", ".join(names) if names else "none"
        checks.append(Check("P2", "ghosts checked against the player's own envelope",
                            f"NOT RUN: {count}. No player has {MIN_SWINGS} usable swings (data sessions found: "
                            f"{found}). Nothing was compared", "", NOT_RUN, NO_NUMBERS,
                            numbers={"not_a_result": {"n": 0, "of": m}}))
    stretched = [g for g in made if g.bone is not None]
    if stretched:
        per: dict[str, list] = {}
        for g in stretched:
            row = per.setdefault(g.bone[0], [0, 0.0, 0.0, {}])
            row[0] += 1
            row[1], row[2] = max(row[1], g.bone[1]), max(row[2], g.bone[2])
            row[3][g.fix] = row[3].get(g.fix, 0) + 1
        text = "; ".join(f"{b} {n} ghosts, change up to {c:.1f}%, that bone's own spread inside the base swing up to "
                         f"{sp:.1f}%, fixes {fx}" for b, (n, c, sp, fx) in sorted(per.items()))
        checks.append(Check("R7", "ghosts called INFEASIBLE on bones, by the bone that changed most (this row was "
                            "added after the real results were seen)", f"{len(stretched)} of {m} ghosts: {text}", "",
                            REPORT, PREDICTED, numbers={"added_after_results": True, "bones": {
                                b: {"ghosts": n, "max_change_pct": c, "max_base_spread_pct": sp, "fixes": fx}
                                for b, (n, c, sp, fx) in per.items()}}))
    checks.append(jitter)
    if court is None:
        found = ", ".join(str(e["session"]) + " " + str(e["used"]) for e in envelopes) or "none"
        court = Check("C1", COURT_WHAT, f"NOT RUN: no data session has {2 * MIN_SWINGS} usable swings (found: "
                      f"{found}); nothing was compared", COURT_BAR, NOT_RUN, NO_NUMBERS)
    checks.append(court)  # before the rows are printed, so C1 is printed with them
    for ln in lines:
        for w in wrap(ln, indent=6):
            print(w)
    for c in checks:
        for ln in wrap(c.text()):
            print(ln)
    code = 1 if court.status == FAIL else (3 if not vs_player or court.status == NOT_RUN else 0)
    seconds = time.perf_counter() - t0
    print(f"{summary(checks)}; {count} in {seconds:.0f} s; exit {code}")
    if json_path is not None:
        rows = [{"source": g.source, "swing": g.swing_id, "fix": g.fix, "size": g.size, "size_from": g.size_from,
                 "envelope": g.envelope, "why": g.why,
                 "verdict": None if g.verdict is None else {
                     "verdict": g.verdict.verdict, "binding_joint": g.verdict.binding_joint,
                     "binding_quantity": g.verdict.binding_quantity, "excess_pct": g.verdict.excess_pct,
                     "bones_ok": g.verdict.bones_ok, "bone_change": g.verdict.bone_change,
                     "order_kept": g.verdict.order_kept, "n_checks": g.verdict.n_checks,
                     "dropped": [[e.joint, e.quantity, e.share] for e in g.verdict.dropped],
                     "report_checks": [[e.joint, e.quantity, e.share] for e in g.verdict.report_checks],
                     "label": PREDICTED},
                 "registered_verdict": None if g.registered is None else {
                     "verdict": g.registered.verdict, "binding_joint": g.registered.binding_joint,
                     "binding_quantity": g.registered.binding_quantity, "excess_pct": g.registered.excess_pct},
                 "bone": None if g.bone is None else {"bone": g.bone[0], "change_pct": g.bone[1],
                                                       "base_spread_pct": g.bone[2]}}
                for g in ghosts]
        rep = as_report(checks, "real", PREDICTED if made else None, seconds, code,
                        {"count": count, "ghosts": rows, "sessions": envelopes, "lines": lines})
        print(f"table written to {io.write_json(json_path, rep)}")
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m feasible.validate", description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="every check with a known answer (MOCK)")
    mode.add_argument("--smoke", action="store_true", help="a few MOCK players; prints SMOKE only")
    mode.add_argument("--real", action="store_true", help="the committed swings and any built data session")
    ap.add_argument("--seed-set", type=int, default=0, help="--synthetic: 0 is the registered run, 1 and up fresh")
    ap.add_argument("--session", action="append", help="--real: a data session to read (default: every one)")
    ap.add_argument("--sessions-dir", help=argparse.SUPPRESS)
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help="also write the table as JSON (default folder data/processed/frontier/feasible/)")
    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    try:
        return real_main(args) if args.real else synthetic_main(args)
    except ValueError as exc:  # FeasibleError, SwingInputError, WriteRefused, and the repo's own ValueErrors
        print(f"feasible.validate: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


__all__ = ["Check", "F1_EXCESS", "FIX_ROOM", "FULL", "JOINT_FIXES", "SMOKE_SIZES", "Sizes", "Tuning", "as_report",
           "bar_checks", "bone_note", "gather", "main", "planted_ghost", "proposed_sizes", "run_player", "summary",
           "synthetic_checks"]

if __name__ == "__main__":
    raise SystemExit(main())
