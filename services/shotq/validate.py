"""Checks with a known answer on MOCK sessions (--synthetic), and a look at a real session (--real). Owner: aryan.

    python -m shotq.validate --synthetic [--seed 0] [--json <new file>]
    python -m shotq.validate --real --session <folder> --hits <hits.parquet> [--bounces <bounces.json>] \\
        [--bounce-calibration <calibration.json>] [--wall-calibration <wall-calibration.json>] [--wall-predicted] \\
        [--json <new file>]

One line per check: id, what it checks, the value, the bar, PASS / FAIL / REPORT. Exit 1 if any check FAILs.
The bars below were written before the first run and are not to be loosened.

After review (13 Dec): "separates" is decided by a within-block permutation test (shotq.contrast), C2b gained a bar
(<= 0.05, added after review, not pre-registered), and L3c became REPORT (it scales the stated uncertainty and the
noise together, so more "uncertain" labels are close to guaranteed: it is not evidence).

L3 was mis-specified: it asks the share of "uncertain" labels to rise with the real noise while the stated
uncertainty stays fixed, but the rule only ever sees the stated uncertainty, and the outcomes' spread (tens of
centimetres) dwarfs the noise (a few centimetres), so the share barely moves. It FAILs and stays as written. L3c
(the share rises with the stated uncertainty) and L5 were added after the first run to show what L3 meant to
check; they are labelled as such.

L6 (added 14 Dec 2026, after L3 failed on every seed; not pre-registered with the rule). The rule cannot know that the
real noise is larger than the stated, so the fix is a calibration measured independently (bounce.courttest's
calibration.json, --bounce-calibration). L6 makes the real bounce noise larger than the stated (the wall stays as
stated), derives a calibration from a held-out simulated court test the way courttest does (mock.courttest:
CAL_MARKS marked bounces and CAL_FLOOR_POINTS held-out floor points, scale = max(1, median(abs(err) / sd) / 0.6745)
per axis), applies it, and checks that (L6a) it removes at least BAR_L6A_RECOVERED of the excess wrong good/bad
share at twice the stated noise, measured from L1's level (the same sessions at the stated noise, uncalibrated), and
(L6b) the share called uncertain rises with the real noise at x1, x2, x3. Its bars and settings were written and
committed before its first run. A scale is floored at 1 (a calibration only widens), so below x1 no rise is claimed;
x0.5 is reported. It checks shotq's side of the calibration on MOCK data with a known answer; it is not evidence that
a court calibration is right.

L7 (added 15 Dec 2026 with --wall-calibration; not pre-registered with the rule; its bars and settings were written
and committed before its first run). L6 for the front-wall point, on the wall rule: the real per-shot wall noise is
made larger than make's (the bounce and the shared map error stay as they are), a wall calibration is derived from a
held-out simulated wall court test the way mapclick.walltest does (mock.wall_courttest: WALL_CAL_MARKS clicked
impacts, wall_unc_m read as 2.5 sd, scale = max(1, median(abs(err) / sd) / 0.6745) per axis), and applied. (L7a) it
removes at least BAR_L7A_RECOVERED of the excess wrong good/bad share at twice the noise, measured from x1
uncalibrated; (L7b) the share called uncertain, calibrated, rises with the real noise at x1, x2, x3; (L7f) no
component's uncertainty is ever narrower with the calibration than without. L7c, L7d and L7e are REPORT. MOCK data
with a known answer: it checks shotq's side of a wall calibration, not that a court calibration is right.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from shotq import calibration as cb
from shotq import contrast as ct
from shotq import io
from shotq import mock
from shotq import outcomes as oc
from shotq import reel as rl
from shotq import rule as ru
from shotq import wallcal as wc

# ---- pre-registered bars (13 Dec 2026, before the first run) -------------------------------------------------
BAR_L1_WRONG = 0.05  # labels called good or bad that the noise-free truth calls the other way, at most
BAR_L2_FLIP = 0.02  # shots measured twice, certain both times, with opposite labels, at most
BAR_C1_POWER = 0.80  # planted d = 1.0 on 150 shots: "separates" with the right sign, share of seeds, at least
BAR_C2_NULL = 0.05  # no planted link: false "separates" per measure, share of seeds, at most
BAR_R1_RIGHT = 0.95  # reel's best all truly good and worst all truly bad, share of seeds, at least
BAR_R2_OVERLAP = 3.0  # reel's best 5 (worst 5) shared with the true best 5 (worst 5), mean over seeds, at least
BAR_C2B_FAMILY = 0.05  # added after review (13 Dec): any measure falsely "separates", share of seeds, at most
LABEL_SEEDS, POWER_SEEDS, NULL_SEEDS, CONF_SEEDS, REEL_SEEDS = 50, 200, 200, 100, 100
N_SHOTS, N_BLOCKS, PLANT, PLANT_D = 150, 5, "shoulder_turn_deg", 1.0

# ---- L6: added 14 Dec 2026 after L3 failed on every seed (module doc). Not pre-registered with the rule; these bars
# and settings were written and committed before L6's first run and are not to be loosened. ----------------------
CAL_LEVELS = (0.5, 1.0, 2.0, 3.0)  # real bounce noise over the stated (bounce only; the wall stays as stated)
CAL_NOISE = 2.0  # L6a: the real bounce noise is twice the stated
CAL_RISING = (1.0, 2.0, 3.0)  # L6b's levels: a scale is floored at 1.0, so below x1 no rise is claimed
BAR_L6A_RECOVERED = 0.75  # L6a: share of the excess wrong good/bad share (x2 uncalibrated over x1) removed, at least
CAL_MARKS, CAL_FLOOR_POINTS = 20, 4  # the simulated court test: marked bounces (Metric A), held-out floor points (B)
CAL_SESSION_BASE, CAL_TEST_BASE = 50_000, 60_000  # sessions and court tests that no other check uses

# ---- L7: added 15 Dec 2026 with --wall-calibration (module doc). Not pre-registered with the rule; these bars and
# settings were written and committed before L7's first run and are not to be loosened. --------------------------
WALL_CAL_LEVELS = (0.5, 1.0, 2.0, 3.0)  # real per-shot wall noise over make's (the wall only, on the wall rule)
WALL_CAL_NOISE = 2.0  # L7a: the real wall noise is twice make's
WALL_CAL_RISING = (1.0, 2.0, 3.0)  # L7b's levels: a scale is floored at 1.0, so below x1 no rise is claimed
BAR_L7A_RECOVERED = 0.75  # L7a: share of the excess wrong good/bad share (x2 uncalibrated over x1) removed, at least
WALL_CAL_MARKS = 20  # the simulated wall court test: clicked impacts
WALL_SESSION_BASE, WALL_TEST_BASE = 70_000, 80_000  # sessions and court tests that no other check uses


def label_mock(m: dict[str, Any], rule: str = "full",
               calibration: cb.Calibration | None = None,
               wall_calibration: wc.WallCalibration | None = None) -> tuple[list[ru.ShotLabel], list[oc.HitInfo],
                                                                            list[ru.Outcome]]:
    outs, infos, _ = oc.build(m["session"], m["rows"], m["bounces"], {}, True, False, ct.MEASURES,
                              calibration=calibration, wall_calibration=wall_calibration)
    return [ru.label_shot(o, m["target"], rule, True) for o in outs], infos, outs


def _row(cid: str, what: str, value: Any, bar: str, verdict: str) -> dict[str, Any]:
    return {"id": cid, "what": what, "value": value, "bar": bar, "verdict": verdict, "label": "MOCK"}


def check_labels(seed0: int, n_seeds: int) -> list[dict[str, Any]]:
    wrong = called = flips = both = 0
    unsure_by_scale: dict[float, float] = {}
    wrong_by_scale: dict[float, float] = {}
    mock_only = True
    for scale in (0.5, 1.0, 2.0):
        u = c = w = 0
        for s in range(seed0, seed0 + n_seeds):
            m = mock.make(s, N_SHOTS, N_BLOCKS, noise_scale=scale)
            labs, _, _ = label_mock(m)
            mock_only &= all(lb.data_label == "MOCK" for lb in labs)
            for lb, t in zip(labs, m["truth"]):
                if lb.label == ru.UNLABELLED:
                    continue
                u += lb.label == ru.UNCERTAIN
                if lb.label in (ru.GOOD, ru.BAD):
                    c += 1
                    w += lb.label != t["true_label"]
            if scale == 1.0:
                m2 = mock.make(s, N_SHOTS, N_BLOCKS, noise_scale=scale, noise_seed=1)
                labs2, _, _ = label_mock(m2)
                for a, b in zip(labs, labs2):
                    if a.label in (ru.GOOD, ru.BAD) and b.label in (ru.GOOD, ru.BAD):
                        both += 1
                        flips += a.label != b.label
        unsure_by_scale[scale] = u / max(u + c, 1)
        wrong_by_scale[scale] = w / max(c, 1)
        if scale == 1.0:
            wrong, called = w, c
    # L3c and L5 were added after the first run showed L3 mis-specified (module doc): not pre-registered.
    unsure_scaled = []
    flips2 = both2 = 0
    for scale in (0.5, 1.0, 2.0):
        u = c = 0
        for s in range(seed0, seed0 + n_seeds):
            labs, _, _ = label_mock(mock.make(s, N_SHOTS, N_BLOCKS, unc_scale=scale))
            u += sum(lb.label == ru.UNCERTAIN for lb in labs)
            c += sum(lb.label in (ru.GOOD, ru.BAD, ru.UNCERTAIN) for lb in labs)
            if scale == 2.0:
                a2, _, _ = label_mock(mock.make(s, N_SHOTS, N_BLOCKS, noise_scale=2.0))
                b2, _, _ = label_mock(mock.make(s, N_SHOTS, N_BLOCKS, noise_scale=2.0, noise_seed=1))
                for a, b in zip(a2, b2):
                    if a.label in (ru.GOOD, ru.BAD) and b.label in (ru.GOOD, ru.BAD):
                        both2 += 1
                        flips2 += a.label != b.label
        unsure_scaled.append(u / max(c, 1))
    rising_c = unsure_scaled[0] < unsure_scaled[1] < unsure_scaled[2]
    l1 = wrong / max(called, 1)
    l2 = flips / max(both, 1)
    rising = unsure_by_scale[0.5] < unsure_by_scale[1.0] < unsure_by_scale[2.0]
    return [
        _row("L1", f"good/bad labels the noise-free truth calls the other way ({called} called, {n_seeds} seeds, "
             "noise at the stated uncertainty)", round(l1, 4), f"<= {BAR_L1_WRONG}",
             "PASS" if l1 <= BAR_L1_WRONG else "FAIL"),
        _row("L2", f"one truth measured twice: certain both times but opposite labels ({both} pairs)", round(l2, 4),
             f"<= {BAR_L2_FLIP}", "PASS" if l2 <= BAR_L2_FLIP else "FAIL"),
        _row("L3", "share of labelled shots called uncertain rises with the noise (x0.5, x1, x2)",
             [round(unsure_by_scale[k], 3) for k in (0.5, 1.0, 2.0)], "strictly rising",
             "PASS" if rising else "FAIL"),
        _row("L3b", "wrong good/bad share when the real noise is twice the stated uncertainty (understated)",
             round(wrong_by_scale[2.0], 4), "none", "REPORT"),
        _row("L3c", "share called uncertain when the stated uncertainty (and the noise with it) is x0.5, x1, x2 "
             f"(added after the first run; near-tautological, so REPORT only; rising: {rising_c})",
             [round(x, 3) for x in unsure_scaled], "none", "REPORT"),
        _row("L5", f"one truth measured twice with noise twice the stated uncertainty: opposite certain labels "
             f"({both2} pairs)", round(flips2 / max(both2, 1), 4), "none", "REPORT"),
        _row("L4", "every label from a MOCK session is MOCK", mock_only, "True", "PASS" if mock_only else "FAIL"),
    ]


def mock_calibration(seed: int, level: float) -> cb.Calibration:
    """A MOCK calibration from a simulated court test held out from the session it calibrates (mock.courttest)."""
    t = mock.courttest(seed, level, CAL_MARKS, CAL_FLOOR_POINTS)
    return cb.Calibration(mock.SESSION, "MOCK", t["image_scale"], t["map_scale"], t["n_scored"],
                          "MOCK: shotq.validate's simulated court test (as bounce.courttest would, by its contract)")


def _tally(labs: list[ru.ShotLabel], truth: list[dict[str, Any]], key: str = "true_label") -> tuple[int, int, int]:
    """(called uncertain, called good or bad, called good or bad the wrong way) among the labelled shots."""
    u = c = w = 0
    for lb, t in zip(labs, truth):
        if lb.label == ru.UNCERTAIN:
            u += 1
        elif lb.label in (ru.GOOD, ru.BAD):
            c += 1
            w += lb.label != t[key]
    return u, c, w


def check_calibration(seed0: int, n_seeds: int) -> list[dict[str, Any]]:
    """L6 (module doc): the same sessions at each real bounce noise level, labelled without and with a calibration
    derived from a held-out simulated court test at that level."""
    tally = {(lv, on): [0, 0, 0] for lv in CAL_LEVELS for on in (False, True)}
    scales: dict[float, list[list[float]]] = {lv: [] for lv in CAL_LEVELS}
    for lv in CAL_LEVELS:
        for s in range(seed0, seed0 + n_seeds):
            m = mock.make(CAL_SESSION_BASE + s, N_SHOTS, N_BLOCKS, bounce_noise_scale=lv)
            cal = mock_calibration(CAL_TEST_BASE + s, lv)
            scales[lv].append([*cal.image_scale, *(cal.map_scale or (np.nan, np.nan))])
            for on in (False, True):
                labs, _, _ = label_mock(m, calibration=cal if on else None)
                for i, v in enumerate(_tally(labs, m["truth"])):
                    tally[(lv, on)][i] += v

    def unsure(lv: float, on: bool) -> float:
        u, c, _ = tally[(lv, on)]
        return u / max(u + c, 1)

    def wrong(lv: float, on: bool) -> float:
        _, c, w = tally[(lv, on)]
        return w / max(c, 1)

    ref, before, after = wrong(1.0, False), wrong(CAL_NOISE, False), wrong(CAL_NOISE, True)
    counts = ", ".join(f"{tally[k][2]} / {tally[k][1]}" for k in ((1.0, False), (CAL_NOISE, False), (CAL_NOISE, True)))
    recovered = (before - after) / (before - ref) if before > ref else float("nan")
    ok_a = math.isfinite(recovered) and recovered >= BAR_L6A_RECOVERED
    rise = [unsure(lv, True) for lv in CAL_RISING]
    ok_b = all(a < b for a, b in zip(rise, rise[1:]))
    med = [[round(float(np.nanmedian([r[j] for r in scales[lv]])), 2) for j in range(4)] for lv in CAL_LEVELS]
    lv_txt = ", ".join(f"x{lv:g}" for lv in CAL_LEVELS)
    tag = "added 14 Dec after L3 failed; not pre-registered; bar set before its first run"
    return [
        _row("L6a", f"real bounce noise x{CAL_NOISE:g} the stated, calibrated from a held-out simulated court test "
             f"({CAL_MARKS} marked bounces, {CAL_FLOOR_POINTS} floor points): wrong good/bad share at x1 uncalibrated "
             f"(L1's level), x{CAL_NOISE:g} uncalibrated, x{CAL_NOISE:g} calibrated, and the share of the excess "
             f"removed ({n_seeds} seeds; wrong / called: {counts}; {tag})",
             [round(ref, 5), round(before, 5), round(after, 5), round(recovered, 3)],
             f"excess removed >= {BAR_L6A_RECOVERED}", "PASS" if ok_a else "FAIL"),
        _row("L6b", "share called uncertain, calibrated, rises with the real bounce noise ("
             + ", ".join(f"x{lv:g}" for lv in CAL_RISING) + f"; {tag})", [round(x, 3) for x in rise],
             "strictly rising", "PASS" if ok_b else "FAIL"),
        _row("L6c", f"share called uncertain at real bounce noise {lv_txt}: uncalibrated (L3's problem), calibrated",
             [[round(unsure(lv, False), 3) for lv in CAL_LEVELS], [round(unsure(lv, True), 3) for lv in CAL_LEVELS]],
             "none", "REPORT"),
        _row("L6d", f"wrong good/bad share at real bounce noise {lv_txt}: uncalibrated, calibrated",
             [[round(wrong(lv, False), 5) for lv in CAL_LEVELS], [round(wrong(lv, True), 5) for lv in CAL_LEVELS]],
             "none", "REPORT"),
        _row("L6e", f"median derived scales [image across, image along, map across, map along] at {lv_txt}", med,
             "none", "REPORT"),
    ]


MOCK_MAP_HASH = {"of": "wall_px", "spot": "A", "sha256": "0" * 64}  # MOCK: a simulated test has no pilot_eye.yaml


def mock_wall_calibration(seed: int, level: float) -> wc.WallCalibration:
    """A MOCK wall calibration from a simulated wall court test held out from the session (mock.wall_courttest)."""
    t = mock.wall_courttest(seed, level, WALL_CAL_MARKS)
    return wc.WallCalibration(mock.SESSION, "MOCK", t["image_scale"], t["n_scored"], t["spot"], dict(MOCK_MAP_HASH),
                              "MOCK: shotq.validate's simulated wall court test (as mapclick.walltest would, by its "
                              "contract)")


def check_wall_calibration(seed0: int, n_seeds: int) -> list[dict[str, Any]]:
    """L7 (module doc): the same sessions at each real wall noise level, labelled by the wall rule without and with a
    wall calibration derived from a held-out simulated wall court test at that level."""
    tally = {(lv, on): [0, 0, 0] for lv in WALL_CAL_LEVELS for on in (False, True)}
    scales: dict[float, list[list[float]]] = {lv: [] for lv in WALL_CAL_LEVELS}
    narrower = compared = 0
    for lv in WALL_CAL_LEVELS:
        for s in range(seed0, seed0 + n_seeds):
            m = mock.make(WALL_SESSION_BASE + s, N_SHOTS, N_BLOCKS, wall_noise_scale=lv)
            cal = mock_wall_calibration(WALL_TEST_BASE + s, lv)
            scales[lv].append(list(cal.image_scale))
            labs_by: dict[bool, list[ru.ShotLabel]] = {}
            for on in (False, True):
                labs, _, _ = label_mock(m, "wall", wall_calibration=cal if on else None)
                labs_by[on] = labs
                for i, v in enumerate(_tally(labs, m["truth"], "true_label_wall")):
                    tally[(lv, on)][i] += v
            for a, b in zip(labs_by[False], labs_by[True]):
                ua = {c.name: c.unc_m for c in a.components}
                for c in b.components:
                    if c.name in ua:
                        compared += 1
                        narrower += c.unc_m < ua[c.name]

    def unsure(lv: float, on: bool) -> float:
        u, c, _ = tally[(lv, on)]
        return u / max(u + c, 1)

    def wrong(lv: float, on: bool) -> float:
        _, c, w = tally[(lv, on)]
        return w / max(c, 1)

    ref, before, after = wrong(1.0, False), wrong(WALL_CAL_NOISE, False), wrong(WALL_CAL_NOISE, True)
    keys = ((1.0, False), (WALL_CAL_NOISE, False), (WALL_CAL_NOISE, True))
    counts = ", ".join(f"{tally[k][2]} / {tally[k][1]}" for k in keys)
    recovered = (before - after) / (before - ref) if before > ref else float("nan")
    ok_a = math.isfinite(recovered) and recovered >= BAR_L7A_RECOVERED
    rise = [unsure(lv, True) for lv in WALL_CAL_RISING]
    ok_b = all(a < b for a, b in zip(rise, rise[1:]))
    med = [[round(float(np.median([r[j] for r in scales[lv]])), 2) for j in range(2)] for lv in WALL_CAL_LEVELS]
    lv_txt = ", ".join(f"x{lv:g}" for lv in WALL_CAL_LEVELS)
    tag = "added 15 Dec with --wall-calibration; not pre-registered; bar set before its first run"
    return [
        _row("L7a", f"wall rule, real wall noise x{WALL_CAL_NOISE:g} make's, calibrated from a held-out simulated "
             f"wall court test ({WALL_CAL_MARKS} clicked impacts): wrong good/bad share at x1 uncalibrated, "
             f"x{WALL_CAL_NOISE:g} uncalibrated, x{WALL_CAL_NOISE:g} calibrated, and the share of the excess removed "
             f"({n_seeds} seeds; wrong / called: {counts}; {tag})",
             [round(ref, 5), round(before, 5), round(after, 5), round(recovered, 3)],
             f"excess removed >= {BAR_L7A_RECOVERED}", "PASS" if ok_a else "FAIL"),
        _row("L7b", "wall rule: share called uncertain, calibrated, rises with the real wall noise ("
             + ", ".join(f"x{lv:g}" for lv in WALL_CAL_RISING) + f"; {tag})", [round(x, 3) for x in rise],
             "strictly rising", "PASS" if ok_b else "FAIL"),
        _row("L7c", f"wall rule: share called uncertain at real wall noise {lv_txt}: uncalibrated, calibrated",
             [[round(unsure(lv, False), 3) for lv in WALL_CAL_LEVELS],
              [round(unsure(lv, True), 3) for lv in WALL_CAL_LEVELS]], "none", "REPORT"),
        _row("L7d", f"wall rule: wrong good/bad share at real wall noise {lv_txt}: uncalibrated, calibrated",
             [[round(wrong(lv, False), 5) for lv in WALL_CAL_LEVELS],
              [round(wrong(lv, True), 5) for lv in WALL_CAL_LEVELS]], "none", "REPORT"),
        _row("L7e", f"median derived wall scales [across, up] at {lv_txt} (above 1 at x1 is expected: make's wall "
             "noise is wall_unc_m / 2 while the contract reads wall_unc_m as 2.5 sd, and each click adds its own "
             f"{mock.WALL_MARK_SD_M:g} m; wording fixed after the first run, no bar)", med, "none", "REPORT"),
        _row("L7f", f"wall calibration never narrows: components narrower with it than without ({compared} compared; "
             f"{tag})", narrower, "0", "PASS" if narrower == 0 and compared > 0 else "FAIL"),
    ]


def _contrast(m: dict[str, Any], seed: int, n_boot: int) -> dict[str, Any]:
    labs, infos, _ = label_mock(m)
    return ct.contrast(ct.build_input(labs, infos), seed=seed, n_boot=n_boot)


def check_contrast(seed0: int, power_seeds: int, null_seeds: int, conf_seeds: int, n_boot: int) -> list[dict[str, Any]]:
    hit = 0
    ng, nb, dd = [], [], []
    for s in range(seed0, seed0 + power_seeds):
        rep = _contrast(mock.make(10_000 + s, N_SHOTS, N_BLOCKS, plant=PLANT, d=PLANT_D), s, n_boot)
        row = next(r for r in rep["measures"] if r["measure"] == PLANT)
        hit += row["verdict"] == ct.SEPARATES and row["d"] > 0
        ng.append(rep["n_good"])
        nb.append(rep["n_bad"])
        dd.append(row.get("detectable_d", np.nan))
    power = hit / power_seeds
    false = {m: 0 for m in ct.MEASURES}
    any_false = 0
    for s in range(seed0, seed0 + null_seeds):
        rep = _contrast(mock.make(20_000 + s, N_SHOTS, N_BLOCKS), s, n_boot)
        seps = [r["measure"] for r in rep["measures"] if r["verdict"] == ct.SEPARATES]
        for m in seps:
            false[m] += 1
        any_false += bool(seps)
    worst = max(false.values()) / null_seeds
    conf_sep = conf_warn = 0
    for s in range(seed0, seed0 + conf_seeds):
        rep = _contrast(mock.make(30_000 + s, N_SHOTS, N_BLOCKS, confound=True), s, n_boot)
        conf_sep += any(r["verdict"] == ct.SEPARATES for r in rep["measures"])
        conf_warn += bool(rep["confounders"]["warnings"])
    return [
        _row("C1", f"planted d = {PLANT_D} on {PLANT}, {N_SHOTS} shots in {N_BLOCKS} blocks: 'separates' with the "
             f"right sign ({power_seeds} seeds)", round(power, 3), f">= {BAR_C1_POWER}",
             "PASS" if power >= BAR_C1_POWER else "FAIL"),
        _row("C1b", "median good / bad shots labelled, and median detectable d (Bonferroni, 80% power)",
             [float(np.median(ng)), float(np.median(nb)), round(float(np.nanmedian(dd)), 3)], "none", "REPORT"),
        _row("C2", f"no planted link: false 'separates', worst measure ({null_seeds} seeds)", round(worst, 3),
             f"<= {BAR_C2_NULL}", "PASS" if worst <= BAR_C2_NULL else "FAIL"),
        _row("C2b", "no planted link: any measure falsely 'separates' (family-wise; bar added after review, not "
             "pre-registered)", round(any_false / null_seeds, 3), f"<= {BAR_C2B_FAMILY}",
             "PASS" if any_false / null_seeds <= BAR_C2B_FAMILY else "FAIL"),
        _row("C3", f"warming ball and tiring body, no direct link ({conf_seeds} seeds): share with any 'separates', "
             "share with a confounder warning", [round(conf_sep / conf_seeds, 3), round(conf_warn / conf_seeds, 3)],
             "none", "REPORT"),
    ]


def check_reel_picks(seed0: int, n_seeds: int) -> list[dict[str, Any]]:
    right = 0
    ov_best, ov_worst = [], []
    for s in range(seed0, seed0 + n_seeds):
        m = mock.make(40_000 + s, N_SHOTS, N_BLOCKS)
        labs, infos, _ = label_mock(m)
        picks = rl.pick(labs, {i.hit_id: i.order for i in infos})
        truth = {t["hit_id"]: t for t in m["truth"]}
        best = [p.label.hit_id for p in picks if p.kind == "best"]
        worst = [p.label.hit_id for p in picks if p.kind == "worst"]
        ok = all(truth[h]["true_label"] == ru.GOOD for h in best) and \
            all(truth[h]["true_label"] == ru.BAD for h in worst)
        right += ok and len(best) == rl.K and len(worst) == rl.K
        seen = [t for t in m["truth"] if t["bounce_found"] and t["true_score"] is not None]
        tb = {t["hit_id"] for t in sorted(seen, key=lambda t: -t["true_score"])[:rl.K]}
        tw = {t["hit_id"] for t in sorted(seen, key=lambda t: t["true_score"])[:rl.K]}
        ov_best.append(len(tb & set(best)))
        ov_worst.append(len(tw & set(worst)))
    r1 = right / n_seeds
    mb, mw = float(np.mean(ov_best)), float(np.mean(ov_worst))
    return [
        _row("R1", f"reel's 5 best all truly good and 5 worst all truly bad ({n_seeds} seeds)", round(r1, 3),
             f">= {BAR_R1_RIGHT}", "PASS" if r1 >= BAR_R1_RIGHT else "FAIL"),
        _row("R2a", "reel's best 5 shared with the true best 5 (of shots with a bounce), mean", round(mb, 2),
             f">= {BAR_R2_OVERLAP}", "PASS" if mb >= BAR_R2_OVERLAP else "FAIL"),
        _row("R2b", "reel's worst 5 shared with the true worst 5, mean", round(mw, 2), f">= {BAR_R2_OVERLAP}",
             "PASS" if mw >= BAR_R2_OVERLAP else "FAIL"),
    ]


def check_cuts(tmp: Path) -> list[dict[str, Any]]:
    """A MOCK clip whose frames carry their numbers: each cut starts and ends on its planned frame."""
    from shotq import run as rn

    folder = tmp / "session"
    (folder / "phone").mkdir(parents=True)
    fps, n_frames = 60.0, 60 * 14
    mock.write_clip(folder / "phone" / "MOCK.mp4", n_frames, fps)
    m = mock.make(7, 12, 2, t0=0.8, spacing=1.0)
    import yaml

    (folder / "session.yaml").write_text(yaml.safe_dump(m["session"]), encoding="utf-8")
    import pandas as pd

    pd.DataFrame(m["rows"]).to_parquet(tmp / "hits.parquet")
    (tmp / "bounces.json").write_text(json.dumps(m["bounces"]), encoding="utf-8")
    out = tmp / "out"
    ctx = rn.load(folder, tmp / "hits.parquet", tmp / "bounces.json")
    out.mkdir()
    code = rn.cmd_reel(ctx, out)
    rep = json.loads((out / "reel.json").read_text())
    exact = total = 0
    for c in rep["cuts"]:
        if not c.get("file"):
            continue
        frames = list(io.read_video(out / c["file"]))
        first, last, count = c["frames"]
        scale = rl.OUT_W / 320.0
        got = [mock.number_at(frames[0], 180, scale), mock.number_at(frames[-1], 180, scale)]
        total += 1
        exact += got == [first, last] and len(frames) == count
    n_reel = sum(1 for _ in io.read_video(out / "reel.mp4")) if (out / "reel.mp4").exists() else 0
    expect = 2 * int(rl.TITLE_S * rl.OUT_FPS) + sum(c["frames"][2] for c in rep["cuts"] if c.get("file"))
    ok = code == 0 and total > 0 and exact == total and n_reel == expect
    return [_row("V1", "MOCK clip: every cut starts and ends on its planned frame, and the reel holds the title "
                 "cards and every cut's frames", [exact, total, n_reel, expect], "all cuts exact, reel frames = plan",
                 "PASS" if ok else "FAIL")]


def synthetic(seed: int = 0, quick: bool = False, n_boot: int = ct.BOOT) -> list[dict[str, Any]]:
    import tempfile

    k = 0.1 if quick else 1.0
    base = seed * 1000  # --seed 1 uses sessions none of which --seed 0 used
    rows = check_labels(base, max(3, int(LABEL_SEEDS * k)))
    rows += check_calibration(base, max(3, int(LABEL_SEEDS * k)))
    rows += check_wall_calibration(base, max(3, int(LABEL_SEEDS * k)))
    rows += check_contrast(base, max(10, int(POWER_SEEDS * k)), max(10, int(NULL_SEEDS * k)),
                           max(5, int(CONF_SEEDS * k)), n_boot)
    rows += check_reel_picks(base, max(10, int(REEL_SEEDS * k)))
    with tempfile.TemporaryDirectory() as d:
        rows += check_cuts(Path(d))
    return rows


def real(session: Path, hits: Path, bounces: Path | None, wall_predicted: bool,
         wall_hand_clicked: bool = False, bounce_calibration: Path | None = None,
         wall_calibration: Path | None = None) -> list[dict[str, Any]]:
    from shotq import run as rn

    ctx = rn.load(session, hits, bounces, wall_predicted, None, wall_hand_clicked, bounce_calibration,
                  wall_calibration)
    lab = rn.label_report(ctx)
    con = rn.contrast_report(ctx)
    label = lab["label"]
    rows = [{"id": "Q1", "what": "drives labelled good / bad / uncertain / unlabelled", "value": lab["counts"],
             "bar": "none", "verdict": "REPORT", "label": label},
            {"id": "Q2", "what": "why unlabelled", "value": lab["unlabelled_why"], "bar": "none", "verdict": "REPORT",
             "label": label},
            {"id": "Q3", "what": "contrast status, good, bad, measures with enough data",
             "value": [con["status"], con["n_good"], con["n_bad"], con["measures_tested"]], "bar": "none",
             "verdict": "REPORT", "label": con["outcome_label"]}]
    cal = ctx.note.get("bounce_calibration")
    rows.append({"id": "Q4", "what": "bounce calibration used (added 14 Dec): file, its label, image_scale, map_scale, "
                 "n_scored", "value": None if cal is None else [cal["source"], cal["label"], cal["image_scale"],
                                                                cal["map_scale"], cal["n_scored"]],
                 "bar": "none", "verdict": "REPORT", "label": label})
    wcal = ctx.note.get("wall_calibration")
    rows.append({"id": "Q5", "what": "wall calibration used (added 15 Dec): file, its label, spot, image_scale, "
                 "n_scored", "value": None if wcal is None else [wcal["source"], wcal["label"], wcal["spot"],
                                                                 wcal["image_scale"], wcal["n_scored"]],
                 "bar": "none", "verdict": "REPORT", "label": label})
    return rows


def show(rows: list[dict[str, Any]]) -> None:
    for r in rows:
        print(f"{r['id']:<5} {r['verdict']:<6} value {json.dumps(r['value'])}  bar {r['bar']}  [{r['label']}]  "
              f"{r['what']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m shotq.validate")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--synthetic", action="store_true")
    g.add_argument("--real", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--session")
    ap.add_argument("--hits")
    ap.add_argument("--bounces")
    ap.add_argument("--bounce-calibration", help="bounce.courttest's calibration.json for this session")
    ap.add_argument("--wall-calibration", help="mapclick.walltest's wall-calibration.json for this session")
    ap.add_argument("--wall-predicted", action="store_true")
    ap.add_argument("--wall-hand-clicked", action="store_true")
    ap.add_argument("--json", help="a new file for the table (never over an existing one)")
    a = ap.parse_args(argv)
    t = time.time()
    try:
        if a.synthetic:
            rows = synthetic(a.seed)
        else:
            if not a.session or not a.hits:
                print("--real needs --session and --hits", file=sys.stderr)
                return 2
            rows = real(Path(a.session), Path(a.hits), Path(a.bounces) if a.bounces else None, a.wall_predicted,
                        a.wall_hand_clicked, Path(a.bounce_calibration) if a.bounce_calibration else None,
                        Path(a.wall_calibration) if a.wall_calibration else None)
    except io.ShotqIOError as exc:
        print(f"shotq.validate: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:  # run.NotEnoughData (after review: an empty table gave a traceback)
        print(f"shotq.validate: not enough data: {exc}", file=sys.stderr)
        return 3
    show(rows)
    print(f"({time.time() - t:.1f} s, report only)")
    if a.json:
        p = Path(a.json)
        out = io.check_out(p.parent)
        io.write_json(io.new_file(out, p.name), {"report_only": True, "seed": a.seed, "checks": rows})
    return 1 if any(r["verdict"] == "FAIL" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
