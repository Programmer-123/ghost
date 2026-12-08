"""Every pass bar of the gradphys package, measured and printed one line a check. Owner: aryan.

    python -m gradphys.validate --synthetic [--seed-set K] [--json [PATH]]     every check with a known answer (MOCK)
    python -m gradphys.validate --real [--swing PATH ...] [--session NAME ...] [--json [PATH]]
    python -m gradphys.validate --synthetic --smoke                             a quick run that prints SMOKE only

A line reads: the check's id, PASS, FAIL, REPORT, NOT RUN or SMOKE, its label, what it checks, the value
measured, and the bar. REPORT has no bar. A PASS within 10% of its bar says MARGINAL. A NOT RUN line prints no
effect size; what it has stays in the JSON under "not_a_result".

Exit codes. --synthetic: 1 when any check FAILs, else 0. --real: 2 for an input that can't be read (a damaged
file, a missing folder, a session that is not a data session); 1 when any check FAILs; 3 when the agreement
with the learned model compared no swing (NOT RUN), because nothing was compared; else 0. --real never exits 0
after comparing nothing. --smoke always prints SMOKE, never PASS or FAIL, and exits 0 unless it crashes.

Seed set 0 is the registered run (BASE_SEED, fixed before any check was run); --seed-set 1 and up draw every
made-up swing again from fresh seeds. The tests use their own small seeds, never these.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from gradphys import chain, io, real, sens, sim
from gradphys.errors import GradPhysError, InputFileError, SwingStateError, WriteRefused
from mechanics.labels import fit_width

PASS, FAIL, REPORT, NOT_RUN, SMOKE = "PASS", "FAIL", "REPORT", "NOT RUN", "SMOKE"
MOCK, PREDICTED, ASSUMED = "MOCK", "PREDICTED", "ASSUMED"
FITTED = "FITTED from MEASURED hits"
BASE_SEED = 20261208  # seed set 0, fixed before any check was run
SIZES = {"g1": 100, "g2": 100, "g2_draws": 2000, "g2_wide": 30, "g3": 200, "g5": 20, "g6": 30, "a2": 190}
SMOKE_SIZES = {"g1": 5, "g2": 4, "g2_draws": 300, "g2_wide": 3, "g3": 10, "g5": 3, "g6": 5, "a2": 60}
G1_BAR, G2_BAR, G3_BAR, G4_BAR, G5_BAR, G6_BAR = 1e-6, 0.10, 0.95, 1e-9, 1e-9, 0.2
NEAR_LINEAR = 0.10  # G2: a swing is "near linear" when a one-sd step's curvature term is under 10% of the sd
WIDE = 3.0  # G2f: the input sd times this, a planted case where the map is far from linear
# G4's worked example, typed by hand from one run and printed in docs/frontier/GRADPHYS.md: the nominal
# main-world swing's wall height per radian and per degree of face.open. Checked against the code to 1e-9.
WORKED = {"m_per_rad": 4.172933312934717, "cm_per_deg": 7.283142577686558}


def seed(seed_set: int, idx: int) -> int:
    return int(np.random.SeedSequence([BASE_SEED, int(seed_set), int(idx)]).generate_state(1)[0])


@dataclass(frozen=True)
class Check:
    """One line of the table."""

    id: str
    what: str
    value: str
    bar: str
    status: str
    label: str = MOCK
    numbers: dict[str, Any] = field(default_factory=dict)
    lines: tuple[str, ...] = ()
    marginal: bool = False
    note: str = ""

    def line(self) -> list[str]:
        bar = f"   bar: {self.bar}" if self.bar else ""
        mark = "   MARGINAL: within 10% of the bar" if self.marginal and self.status == PASS else ""
        note = f"   ({self.note})" if self.note else ""
        label = f"[{self.label}] " if self.label else ""
        out = fit_width([f"{self.id:<4} {self.status:<7} {label}{self.what}: {self.value}{bar}{mark}{note}"],
                        indent=13)
        return out + fit_width([f"     {x}" for x in self.lines], indent=8)

    def as_json(self) -> dict[str, Any]:
        d = {"id": self.id, "status": self.status, "label": self.label, "what": self.what, "bar": self.bar,
             "marginal": self.marginal, "note": self.note, "lines": list(self.lines)}
        if self.status == NOT_RUN:
            d["not_a_result"] = {"value": self.value, **self.numbers}
        else:
            d["value"] = self.value
            d["numbers"] = self.numbers
        return d


def _verdict(ok: bool, smoke: bool) -> str:
    return SMOKE if smoke else (PASS if ok else FAIL)


def _cov(sd: np.ndarray) -> np.ndarray:
    return np.diag(np.asarray(sd, float) ** 2)


# ---- G1: complex step against central differences ------------------------------------------------------------------

def check_g1(seed_set: int, n: int, smoke: bool) -> list[Check]:
    world, x0 = sim.main_world()
    X = sim.population(world, x0, n, seed(seed_set, 1))
    errs, entry, entry10, fd_self, shrunk, straddled, pairs = [], [], [], [], 0, 0, 0
    for x in X:
        _, J = sens.jacobian(world, x)
        Jf, info = sens.jacobian_fd(world, x)
        Jf10, _ = sens.jacobian_fd(world, x, rel=10 * sens.FD_REL)
        sd = sim.assumed_sd(world, x)
        errs.append(sens.relative_error(J, Jf, sd))
        b = np.abs(Jf * sd)
        big = b >= 0.01 * np.nanmax(b, axis=1, keepdims=True)
        den = np.where(big, np.abs(Jf), 1.0)
        entry.append(float(np.nanmax(np.where(big, np.abs(J - Jf) / den, 0.0))))
        fd_self.append(float(np.nanmax(np.where(big, np.abs(Jf10 - Jf) / den, 0.0))))
        den10 = np.where(big, np.abs(Jf10), 1.0)
        entry10.append(float(np.nanmax(np.where(big, np.abs(J - Jf10) / den10, 0.0))))
        shrunk += int(info["shrunk"])
        straddled += len(info["straddled"])
        pairs += len(x)
    errs = np.array(errs)
    worst = float(errs.max())
    g1 = Check("G1", f"complex-step Jacobian against central differences, {n} made-up swings x 3 outputs x "
               f"{world.n_inputs} inputs (worst error against the row's largest one-sd effect)",
               f"{worst:.1e} (median {np.median(errs):.1e}); {pairs - straddled} of {pairs} difference pairs on one "
               f"flight step, {shrunk} needed a smaller step", f"<= {G1_BAR:g}", _verdict(worst <= G1_BAR, smoke),
               numbers={"worst": worst, "median": float(np.median(errs)), "straddled": straddled, "pairs": pairs,
                        "shrunk": shrunk, "n": n}, marginal=0.9 * G1_BAR < worst <= G1_BAR)
    g1e = Check("G1e", "the same, entry by entry, for every entry at least 1% of its row's largest one-sd effect "
                "(worst relative error)", f"{max(entry):.1e}", "", SMOKE if smoke else REPORT,
                numbers={"worst_entry": max(entry)})
    g1n = Check("G1n", "the central difference against itself at a 10 times larger step, the same entries (worst "
                "relative difference): how noisy the check itself is", f"{max(fd_self):.1e}", "",
                SMOKE if smoke else REPORT, numbers={"worst_fd_vs_fd": max(fd_self)},
                note="added after the results were seen, to explain G1e")
    g1s = Check("G1s", "entry by entry, the same entries as G1e (worst relative error), with the central difference at "
                f"the registered step ({sens.FD_REL:g} of each input, as G1e) and at a step of {10 * sens.FD_REL:g}",
                f"{max(entry):.1e} at {sens.FD_REL:g}; {max(entry10):.1e} at {10 * sens.FD_REL:g}", "",
                SMOKE if smoke else REPORT, numbers={"at_registered_step": max(entry), "at_1e-5": max(entry10)},
                note="added after the review: the entry-level gap is the central difference's error, not the "
                "complex step's")
    return [g1, g1e, g1n, g1s]


# ---- G2: the delta method against Monte Carlo ----------------------------------------------------------------------

def curvature(world: chain.World, x: np.ndarray, J: np.ndarray, cov_x: np.ndarray) -> np.ndarray:
    """(2,) for wall height and side: |f(x + u) + f(x - u) - 2 f(x)| / (2 sd), with u the input step that moves the
    output by one delta-method sd (cov_x J_o^T / sd_o). Small means the map is near linear over the noise."""
    out = []
    f0 = chain.outputs(world, x[None])[0]
    for o in (0, 1):
        sd = float(np.sqrt(J[o] @ cov_x @ J[o]))
        u = cov_x @ J[o] / sd
        fp = chain.outputs(world, np.vstack([x + u, x - u]))
        out.append(abs(fp[0, o] + fp[1, o] - 2.0 * f0[o]) / (2.0 * sd))
    return np.array(out)


def g2_rows(world: chain.World, X: np.ndarray, draws: int, seed0: int, scale: float = 1.0) -> list[dict[str, Any]]:
    rows = []
    for i, x in enumerate(X):
        cov = _cov(scale * sim.assumed_sd(world, x))
        _, J = sens.jacobian(world, x)
        d = sens.delta_sd(J, cov)[:2]
        mc, missed = sens.monte_carlo_sd(world, x, cov, draws, seed0 + i)
        err = np.abs(d / mc[:2] - 1.0)
        kappa = float(curvature(world, x, J, cov).max())
        rows.append({"delta": d, "mc": mc[:2], "err": float(err.max()), "kappa": kappa, "missed": missed,
                     "flag": bool(err.max() > sens.DISAGREE)})
    return rows


def check_g2(seed_set: int, n: int, draws: int, n_wide: int, smoke: bool) -> list[Check]:
    world, x0 = sim.main_world()
    X = sim.population(world, x0, n, seed(seed_set, 2))
    rows = g2_rows(world, X, draws, seed(seed_set, 3))
    err = np.array([r["err"] for r in rows])
    kappa = np.array([r["kappa"] for r in rows])
    near = kappa < NEAR_LINEAR
    missed = int(sum(r["missed"] for r in rows))
    med = float(np.median(err[near])) if near.any() else float("nan")
    ok = bool(near.any()) and med <= G2_BAR
    sd_h = np.median([r["delta"][0] for r in rows])
    sd_s = np.median([r["delta"][1] for r in rows])
    g2 = Check("G2", f"delta-method wall-point sd against Monte Carlo ({draws} draws), ASSUMED camera-only input sd, "
               "median over the near-linear swings of the worse of height and side",
               f"{100 * med:.1f}% over {int(near.sum())} of {n} swings near linear (curvature under "
               f"{100 * NEAR_LINEAR:.0f}% of one sd)", f"<= {100 * G2_BAR:.0f}%",
               _verdict(ok, smoke), numbers={"median_err": med, "near": int(near.sum()), "n": n, "draws": draws,
                                             "missed_draws": missed, "median_sd_height_m": float(sd_h),
                                             "median_sd_side_m": float(sd_s)},
               marginal=0.9 * G2_BAR < med <= G2_BAR,
               lines=(f"median delta-method sd over the swings: wall height {100 * sd_h:.1f} cm, wall side "
                      f"{100 * sd_s:.1f} cm; {missed} of {n * draws} draws never reached the wall",))
    g2a = Check("G2a", "the same median over every swing, near linear or not", f"{100 * np.median(err):.1f}% over {n} "
                f"swings; worst {100 * err.max():.1f}%", "", SMOKE if smoke else REPORT,
                numbers={"median_all": float(np.median(err)), "worst": float(err.max())})
    Xw = X[:n_wide]
    wide = g2_rows(world, Xw, draws, seed(seed_set, 4), scale=WIDE)
    rule_ok = all(r["flag"] == (r["err"] > sens.DISAGREE) for r in rows + wide)
    n_flag, n_wide_flag = sum(r["flag"] for r in rows), sum(r["flag"] for r in wide)
    g2f = Check("G2f", f"swings whose two sds differ by more than {100 * sens.DISAGREE:.0f}% are flagged, and only "
                f"those; and the flag fires on a planted far-from-linear case (input sd x {WIDE:g})",
                f"flagged {n_flag} of {n} (ASSUMED sd) and {n_wide_flag} of {len(wide)} (sd x {WIDE:g}); rule held on "
                f"{'every' if rule_ok else 'NOT every'} swing", "rule holds on every swing and at least 1 flag in the "
                f"planted case", _verdict(rule_ok and n_wide_flag >= 1, smoke),
                numbers={"flagged": n_flag, "flagged_wide": n_wide_flag, "n_wide": len(wide),
                         "wide_median_err": float(np.median([r["err"] for r in wide]))},
                note="the first half passes by construction: the flag is the rule",
                lines=(f"in the planted case the median disagreement is "
                       f"{100 * np.median([r['err'] for r in wide]):.1f}%",))
    return [g2, g2a, g2f]


# ---- G3: planted worlds --------------------------------------------------------------------------------------------

def first_share(world: chain.World, X: np.ndarray, want: str) -> tuple[float, dict[str, int]]:
    counts: dict[str, int] = {}
    for x in X:
        _, J = sens.jacobian(world, x)
        top = sens.ranked(world, J, 0)[0][0]
        counts[top] = counts.get(top, 0) + 1
    return counts.get(want, 0) / len(X), counts


def check_g3(seed_set: int, n: int, smoke: bool) -> list[Check]:
    fw, fx = sim.face_world()
    share_f, cf = first_share(fw, sim.population(fw, fx, n, seed(seed_set, 5)), "face.open")
    ew, ex = sim.elbow_world()
    frozen = ("pelvis", "trunk", "shoulder_swing")
    share_e, ce = first_share(ew, sim.population(ew, ex, n, seed(seed_set, 6), frozen), "angle.elbow")
    pw, px = sim.elbow_world(pair=True)
    Xp = sim.population(pw, px, n, seed(seed_set, 7), frozen + ("shoulder_raise",))
    share_p, cp = first_share(pw, Xp, "angle.elbow")
    ratios = []
    for x in Xp:
        _, J = sens.jacobian(pw, x)
        ratios.append(J[0, pw.index("angle.shoulder_raise")] / J[0, pw.index("angle.elbow")])
    by = ("favoured by construction: every other input reaches the wall height only by second-order paths; "
          "MARGINAL from 95% to 97.5%, since a strict 10% band would cover every pass")

    def counts(c: dict[str, int]) -> str:
        return ", ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1]))

    return [
        Check("G3a", f"planted face world (gimbal face, k = 1): face.open ranks first for wall height (cm per deg), "
              f"{n} swings", f"{100 * share_f:.1f}%", f">= {100 * G3_BAR:.0f}%", _verdict(share_f >= G3_BAR, smoke),
              numbers={"share": share_f, "first": cf}, note=by, marginal=G3_BAR <= share_f < min(1.1 * G3_BAR, 0.975),
              lines=(f"first: {counts(cf)}",)),
        Check("G3b", f"planted elbow world (flat arm, only the elbow turns, e = k = 0): angle.elbow ranks first, {n} "
              "swings", f"{100 * share_e:.1f}%", f">= {100 * G3_BAR:.0f}%", _verdict(share_e >= G3_BAR, smoke),
              numbers={"share": share_e, "first": ce}, note=by, marginal=G3_BAR <= share_e < min(1.1 * G3_BAR, 0.975),
              lines=(f"first: {counts(ce)}",)),
        Check("G3r", f"two hinges that tilt the lever the same way (elbow and a shoulder raise on one axis), {n} "
              "swings: how often each ranks first, and shoulder raise / elbow cm per deg",
              f"elbow first {100 * share_p:.1f}%; ratio median {np.median(ratios):.3f} (10th to 90th percentile "
              f"{np.percentile(ratios, 10):.3f} to {np.percentile(ratios, 90):.3f})", "", SMOKE if smoke else REPORT,
              numbers={"share_elbow": share_p, "first": cp, "ratio_median": float(np.median(ratios))},
              lines=(f"first: {counts(cp)}",)),
    ]


# ---- G4: units -----------------------------------------------------------------------------------------------------

G4_STEP_DEG, G4_STEP_RAD = 1e-4, 1e-5  # the independent central difference's steps (added after the review)


def wall_height_by_repo(world: chain.World, x: np.ndarray):
    """face.open (deg) -> wall height (m) through the repo's own impact rule and flight (racket.ball.strike and
    launch_of, physics.ball.launch_direction, coach.rules_fix.fly_to_front_wall). The package's forward
    kinematics only give the racket at contact (string centre, its velocity, the grip's normal). Nothing here
    uses the complex-step copies."""
    from coach.rules_fix import fly_to_front_wall
    from physics.ball import launch_direction
    from racket.ball import Impact, launch_of, strike

    rk = chain.racket(world, np.asarray(x, float)[None], aim=False)
    head, vh, n0 = rk.head[0].real, rk.v_head[0].real, rk.normal[0].real
    el0, az0 = np.degrees(np.arcsin(n0[1])), np.degrees(np.arctan2(n0[0], -n0[2]))
    v_in = np.asarray(world.v_in, float)

    def height(face_open_deg: float) -> float:
        n = launch_direction(el0 + face_open_deg, az0 + world.side_sign * float(x[-1]))
        lo = launch_of(strike(v_in, vh, n, Impact(e=world.e, k=world.k)))
        return float(fly_to_front_wall(head, float(lo[0]), float(lo[1]), float(lo[2]))[1])

    return height


def worked_example() -> dict[str, float]:
    """The nominal main-world swing's wall height per degree and per radian of face.open, by central differences
    through the repo's own functions (changed after the review, so that G4 is independent of the complex-step
    code), and the package's complex-step value per degree."""
    world, x = sim.main_world()
    k = world.index("face.open")
    _, J = sens.jacobian(world, x)
    cs_cm_per_deg = float(sens.in_units(J)[0, k])
    f = wall_height_by_repo(world, x)
    a = float(x[k])
    fd_cm_per_deg = 100.0 * (f(a + G4_STEP_DEG) - f(a - G4_STEP_DEG)) / (2.0 * G4_STEP_DEG)
    r = np.radians(a)
    fd_m_per_rad = (f(np.degrees(r + G4_STEP_RAD)) - f(np.degrees(r - G4_STEP_RAD))) / (2.0 * G4_STEP_RAD)
    return {"m_per_rad": fd_m_per_rad, "cm_per_deg": fd_cm_per_deg, "cs_cm_per_deg": cs_cm_per_deg,
            "round_trip": fd_m_per_rad * 100.0 * np.pi / 180.0}


def check_g4(smoke: bool) -> list[Check]:
    w = worked_example()
    rel = lambda a, b: abs(a - b) / abs(b)  # noqa: E731
    parts = {"repo_fd_against_complex_step": rel(w["cm_per_deg"], w["cs_cm_per_deg"]),
             "round_trip": rel(w["round_trip"], w["cm_per_deg"]),
             "typed_m_per_rad": rel(w["m_per_rad"], WORKED["m_per_rad"]),
             "typed_cm_per_deg": rel(w["cs_cm_per_deg"], WORKED["cm_per_deg"])}
    worst = max(parts.values())
    return [Check("G4", "units on the nominal swing: wall height per degree and per radian of face.open by central "
                  f"differences through the repo's strike and flight (steps {G4_STEP_DEG:g} deg, {G4_STEP_RAD:g} rad), "
                  "against the package's complex step and the worked example typed into the doc",
                  f"repo {w['cm_per_deg']:.10f} cm per deg, {w['m_per_rad']:.10f} m per rad (x 100 x pi / 180 = "
                  f"{w['round_trip']:.10f} cm per deg); complex step {w['cs_cm_per_deg']:.10f} cm per deg; typed "
                  f"{WORKED['m_per_rad']:.10f} m per rad, {WORKED['cm_per_deg']:.10f} cm per deg; worst relative "
                  f"difference {worst:.1e}", f"<= {G4_BAR:g}", _verdict(worst <= G4_BAR, smoke),
                  numbers={**w, **parts}, marginal=0.9 * G4_BAR < worst <= G4_BAR,
                  note="computed independently since the review; before it, both sides used the complex step")]


# ---- G5 and G6 -----------------------------------------------------------------------------------------------------

def check_g5(seed_set: int, n: int, smoke: bool) -> list[Check]:
    world, x0 = sim.main_world()
    left = chain.mirrored(world)
    X = np.vstack([x0[None], sim.population(world, x0, n, seed(seed_set, 8))])
    worst, worst_out = 0.0, 0.0
    for x in X:
        o_r, Jr = sens.jacobian(world, x)
        o_l, Jl = sens.jacobian(left, x)
        worst = max(worst, sens.mirror_difference(Jr, Jl, sim.assumed_sd(world, x)))
        worst_out = max(worst_out, abs(o_r[0] - o_l[0]), abs(o_r[1] - (6.40 - o_l[1])), abs(o_r[2] - o_l[2]))
    return [Check("G5", f"a left-hander's mirrored world gives the same sensitivities with the side row's sign "
                  f"flipped, {len(X)} swings (worst, against the row's largest one-sd effect)",
                  f"{worst:.1e}; wall points mirror to {worst_out:.1e} m", f"<= {G5_BAR:g}",
                  _verdict(worst <= G5_BAR, smoke), numbers={"worst": worst, "outputs_m": worst_out})]


def check_g6(seed_set: int, n: int, smoke: bool) -> list[Check]:
    world, x0 = sim.main_world()
    X = sim.population(world, x0, n, seed(seed_set, 9))
    sens.swing_sens(world, x0, _cov(sim.assumed_sd(world, x0)))  # warm-up, not timed
    times = []
    for x in X:
        t = time.perf_counter()
        sens.swing_sens(world, x, _cov(sim.assumed_sd(world, x)))
        times.append(time.perf_counter() - t)
    worst = max(times)
    return [Check("G6", f"time for one swing's sensitivities and delta-method sd on one thread, {n} swings (worst)",
                  f"{worst:.3f} s (median {np.median(times):.3f} s)", f"< {G6_BAR:g} s",
                  _verdict(worst < G6_BAR, smoke), numbers={"worst_s": worst, "median_s": float(np.median(times))},
                  marginal=0.9 * G6_BAR <= worst < G6_BAR, note="wall-clock time on a shared machine")]


# ---- reports with no bar -------------------------------------------------------------------------------------------

def sens_lines(world: chain.World, out: np.ndarray, J: np.ndarray, sd_d: np.ndarray, side_sign: float = 1.0,
               assumed: frozenset[str] = frozenset(), real_swing: bool = False, sd_note: str = "") -> list[str]:
    """The printed sensitivities. On a real swing (added after the review) every input that rests wholly on
    ASSUMED state is tagged, the peak-time line says the ASSUMED bell width sets it, and sd_note follows the sd."""
    def tag(k: str) -> str:
        return f"{k} (ASSUMED state)" if k in assumed else k

    U = sens.in_units(J)
    top_h = sens.ranked(world, J, 0)[:3]
    top_s = sens.ranked(world, J, 1)[:3]
    top_t = sens.ranked(world, J, 0, kind="peak")[:2]
    top_v = sens.ranked(world, J, 2)[:2]
    return [
        f"wall point {100 * out[0]:.1f} cm high, ball {out[2]:.2f} m/s; delta-method sd: height "
        f"{100 * sd_d[0]:.1f} cm, side {100 * sd_d[1]:.1f} cm, speed {sd_d[2]:.2f} m/s" + sd_note,
        "wall height, cm per deg: " + ", ".join(f"{tag(k)} {v:+.2f}" for k, v in top_h),
        "wall side (+ = towards the right wall), cm per deg: "
        + ", ".join(f"{tag(k)} {side_sign * v:+.2f}" for k, v in top_s),
        "wall height, cm per ms of peak time" + (" (set by the ASSUMED bell width, not a finding about the swing; "
                                                 "added after the review)" if real_swing else "") + ": "
        + ", ".join(f"{k} {v:+.3f}" for k, v in top_t),
        "ball speed, m/s per deg: " + ", ".join(f"{tag(k)} {v:+.3f}" for k, v in top_v),
        f"{tag('face.open')}: {U[0, world.index('face.open')]:+.2f} cm per deg of wall height",
    ]


SPREAD_DRAWS = 100  # redraws of one swing for the ranking's error bar (added after the first full run)


def spread_line(r: dict[str, Any]) -> str:
    """The ranking's error bar for wall height as one printed line."""
    top = sorted(r["first_share"].items(), key=lambda kv: -kv[1])[:3]
    bits = [f"{k} first in {100 * v:.0f}% ({r['median'][k]:+.2f} +- {r['sd'][k]:.2f} cm per deg)" for k, v in top]
    return (f"wall height ranking under the input sd, {r['used']} of {r['draws']} redraws (added after the first "
            "full run): " + "; ".join(bits))


def check_a1(seed_set: int, smoke: bool) -> list[Check]:
    world, x = sim.main_world()
    cov = _cov(sim.assumed_sd(world, x))
    s = sens.swing_sens(world, x, cov)
    spread = sens.rank_spread(world, x, cov, SPREAD_DRAWS, seed(seed_set, 200))
    return [Check("A1", "the nominal made-up swing's top sensitivities, in physical units", "see below", "",
                  SMOKE if smoke else REPORT,
                  lines=tuple(sens_lines(world, s.outputs, s.J, s.sd_delta) + [spread_line(spread)]),
                  numbers={"outputs": s.outputs, "sd_delta": s.sd_delta, "ranking_spread": spread,
                           "per_unit": dict(zip(world.names(), sens.in_units(s.J).T.tolist()))})]


def mock_session(seed_set: int, n: int) -> dict[str, Any]:
    """A made-up session flown by the main world: three hit-table columns, measured-looking wall points with 3 cm
    of noise. elbow_deg is angle.elbow, shoulder_turn_deg the trunk turned the way it turns, forearm_roll_deg the
    face closing at the repo's ASSUMED 0.3 deg of face per deg of roll. MOCK."""
    world, x0 = sim.main_world()
    rng = np.random.default_rng(seed(seed_set, 10))
    X = sim.population(world, x0, n, seed(seed_set, 11))
    out = chain.outputs(world, X)
    keep = np.all(np.isfinite(out), axis=1)
    X, out = X[keep], out[keep]
    k_t = world.index("angle.trunk")
    sense = np.sign(X[:, world.J + k_t])
    F = np.stack([X[:, world.index("angle.elbow")], sense * X[:, k_t],
                  130.0 - X[:, world.index("face.open")] / real.FIX_FACE_PER_ROLL], axis=1)
    Y = np.stack([out[:, 0] + rng.normal(0, 0.03, len(out)), (6.40 - out[:, 1]) + rng.normal(0, 0.03, len(out))],
                 axis=1)
    return {"world": world, "X": X, "F": F, "Y": Y, "features": ("elbow_deg", "shoulder_turn_deg", "forearm_roll_deg")}


def fit_learned(F: np.ndarray, Y: np.ndarray):
    """The repo's learned model (model.learners.GP, one per outcome) fitted on F, as a predict function."""
    from model.learners import GP

    fits = [GP().fit(F, Y[:, o]) for o in range(Y.shape[1])]

    def predict(Z: np.ndarray) -> np.ndarray:
        return np.stack([f.latent(Z)[0] for f in fits], axis=1)

    return predict


def compare_swings(items: list[tuple[chain.World, np.ndarray, np.ndarray]], features: tuple[str, ...], predict,
                   columns: tuple[str, ...] = tuple(real.FIX_SIZE)) -> tuple[dict[str, Any], int]:
    """(agreement per fix column, swings compared) over (world, x, that hit's features) items."""
    per_fix: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {c: [] for c in columns}
    compared = 0
    for world, x, f in items:
        _, J = sens.jacobian(world, x)
        any_pair = False
        for column in columns:
            size = real.FIX_SIZE[column]
            learned = real.learned_fix_change(predict, f, features, column, size)
            if learned is None:
                continue
            per_fix[column].append((real.physics_fix_change(world, x, column, size, J), learned))
            any_pair = True
        compared += int(any_pair)
    return {c: real.agreement(p) for c, p in per_fix.items() if p}, compared


# Since the review (and before any court data): the hit table's shoulder_turn_deg is not compared on a real session.
NOT_COMPARED = {"shoulder_turn_deg": (
    "NOT COMPARED: the hit table's shoulder_turn_deg is the shoulder line's coil from the top of the backswing to "
    "contact (physics/metrics.py), not the trunk-on-pelvis angle at contact this package moves; the ASSUMED mapping "
    "takes its sense from the trunk rate, so it flips on a backhand, and it runs opposite to coach/rules_fix.py's "
    "AIM_MODELS (changed after the review, before any court data)")}
BY_CONSTRUCTION = {"shoulder_turn_deg": (
    "held by construction: the MOCK session defines shoulder_turn_deg exactly as physics maps it, and it is NOT "
    "COMPARED on a real session (added after the review)")}


def agreement_lines(result: dict[str, Any], notes: dict[str, str] | None = None) -> list[str]:
    notes = notes or {}
    lines = []
    for column, res in result.items():
        bits = []
        for o, name in (("wall_y_m", "height"), ("wall_x_m", "side")):
            r = res[o]
            ratio = "-" if r["median_ratio"] is None else f"{r['median_ratio']:+.2f}"
            bits.append(f"{name}: signs agree {r['sign_agree']} of {r['of']}, ratio physics / learned median {ratio}")
        lines.append(f"{column} +{real.FIX_SIZE[column]:g}: " + "; ".join(bits)
                     + (f" ({notes[column]})" if column in notes else ""))
    return lines


def check_a2(seed_set: int, n: int, smoke: bool) -> list[Check]:
    s = mock_session(seed_set, n)
    predict = fit_learned(s["F"], s["Y"])
    items = [(s["world"], x, f) for x, f in zip(s["X"], s["F"])]
    result, compared = compare_swings(items, s["features"], predict)
    return [Check("A2", "agreement check on a made-up session flown by the main world: physics' change against the "
                  "repo's GP fitted on the same hits (MOCK; neither is called right)",
                  f"{compared} of {len(s['X'])} swings compared", "", SMOKE if smoke else REPORT,
                  lines=tuple(agreement_lines(result, BY_CONSTRUCTION) + [court_reading({"mock": result})
                                                         + " (MOCK; this line was added after the first full run)"]),
                  numbers={"compared": compared, "result": result})]


def synthetic(seed_set: int, smoke: bool) -> list[Check]:
    n = SMOKE_SIZES if smoke else SIZES
    chain.reach_reset()
    checks: list[Check] = []
    checks += check_g1(seed_set, n["g1"], smoke)
    checks += check_g2(seed_set, n["g2"], n["g2_draws"], n["g2_wide"], smoke)
    checks += check_g3(seed_set, n["g3"], smoke)
    checks += check_g4(smoke)
    checks += check_g5(seed_set, n["g5"], smoke)
    checks += check_g6(seed_set, n["g6"], smoke)
    checks += check_a1(seed_set, smoke)
    checks += check_a2(seed_set, n["a2"], smoke)
    r = dict(chain.REACH)
    checks.append(Check("A3", "how close this run's derivatives came to the two refusals, and how many real-valued "
                        "flights (Monte Carlo draws, difference steps) passed either limit, where nothing changed",
                        f"largest |peak / width| {r['peak_widths']:.1f} (refused above {chain.MAX_PEAK_WIDTHS:g}); "
                        f"largest face-normal z before the face angles {r['normal_z']:+.3f} (refused at 0 or above); "
                        f"real-valued flights past the peak limit {r['past_peak_limit']}, past the face limit "
                        f"{r['past_normal_limit']}", "", SMOKE if smoke else REPORT, numbers=r,
                        note="added after the review, with the refusals"))
    return checks


# ---- real data -----------------------------------------------------------------------------------------------------

def real_swing_check(path: str, use_fusion: bool = True) -> tuple[Check, dict[str, Any]]:
    """One committed swing file: its PREDICTED top sensitivities, or REPORT with why it could not run."""
    given = Path(path)
    swing = io.read_swing(given if given.is_absolute() or given.exists() else io.REPO / path)
    from mechanics.chain import chain_input
    from mechanics.errors import MechanicsError

    try:
        inp = chain_input(swing)
    except MechanicsError as exc:
        raise SwingStateError(str(exc)) from exc
    fsd, why = fusion_for(swing, inp, use_fusion)
    st = real.swing_state(swing, fusion_sd=fsd)
    s = sens.swing_sens(st.world, st.x, _cov(st.sd))
    side_sign = -1.0 if st.hand == "L" else 1.0
    wide = (" FAR TAIL: this sd and ranking may be dominated by the ASSUMED bell width, R6 compares (added after the "
            "review)") if st.tails else ""
    lines = sens_lines(st.world, s.outputs, s.J, s.sd_delta, side_sign, assumed=frozenset(st.assumed),
                       real_swing=True, sd_note=(";" + wide) if wide else "")
    spread = sens.rank_spread(st.world, st.x, _cov(st.sd), SPREAD_DRAWS, seed(0, 300))
    lines.append(spread_line(spread) + ((";" + wide) if wide else ""))
    lines += [f"input sd: {why}; " + ", ".join(f"{k} {st.sd[st.world.index(k)]:.2f} deg ({v})"
                                               for k, v in st.sd_source.items() if k in ("angle.elbow", "angle.trunk"))
              + "; every input sd is treated as independent of the others",
              f"ASSUMED sd elsewhere: {sim.ASSUMED_SD['angle']:g} deg on a seen hinge, "
              f"{sim.ASSUMED_SD['hidden_angle']:g} deg on a hidden one, "
              f"{100 * sim.ASSUMED_SD['rate_share']:.0f}% of each rate and width, "
              f"{sim.ASSUMED_SD['peak_ms']:g} ms on each peak, {sim.ASSUMED_SD['face']:g} deg on the face",
              f"hand {st.hand}; contact from {st.contact_from}; launch: {st.launch_from}; inverse kinematics put the "
              f"joints back to {st.ik_error_m:.1e} m" + (f"; peaks at the edge of the search: "
                                                        f"{', '.join(st.peaks_at_edge)}" if st.peaks_at_edge else "")]
    if st.tails:
        lines.append("contact on the far tail of the rate bell (bell height / rate at contact, added after the first "
                     "full run): " + ", ".join(f"{k} {v:.3g}" for k, v in st.tails))
    lines += [f"ASSUMED: {n}" for n in st.notes]  # printed since the review
    label = MOCK if st.mock else PREDICTED
    return (Check("R1", f"{path}: top sensitivities", "see below", "", REPORT, label=label, lines=tuple(lines),
                  numbers={"outputs": s.outputs, "sd_delta": s.sd_delta, "hand": st.hand,
                           "per_unit": dict(zip(st.world.names(), (sens.in_units(s.J) * np.array(
                               [[1.0], [side_sign], [1.0]])).T.tolist())),
                           "units": "cm (wall height, wall side as court x) or m/s (ball speed) per each input's unit",
                           "sd": dict(zip(st.world.names(), st.sd.tolist())), "sd_source": st.sd_source,
                           "ranking_spread": spread, "bell_tails": dict(st.tails), "notes": list(st.notes),
                           "assumed_state_inputs": sorted(st.assumed), "width_dominated": bool(st.tails),
                           "peak_time_rows": "set by the ASSUMED bell width, not a finding about the swing"}),
            {"state": st, "J": s.J, "spread": spread})


def fusion_for(swing: dict[str, Any], inp: Any, use: bool) -> tuple[dict[str, float] | None, str]:
    if not use:
        return None, "fusion not asked for; the ASSUMED camera-only sd is used"
    return real.fusion_sd(swing, inp.t_contact, inp.hand)


def real_checks(paths: list[str], sessions: list[str], use_fusion: bool = True) -> list[Check]:
    checks: list[Check] = []
    states = []
    ran = 0
    for path in paths:
        try:
            c, extra = real_swing_check(path, use_fusion)
        except SwingStateError as exc:
            checks.append(Check("R1", f"{path}: top sensitivities", f"could not run ({exc})", "", REPORT, label=""))
            continue
        checks.append(c)
        states.append({**extra, "path": path})
        ran += 1
    if not ran:
        for cid, what in (("R2", "inverse kinematics on the real swings"), ("R3", "each real swing mirrored"),
                          ("R5", "delta method against Monte Carlo on each real swing")):
            checks.append(Check(cid, what, f"0 of {len(paths)} swings ran", "", NOT_RUN, label=""))
        checks.append(agreement_check(sessions))
        return checks
    worst_ik = max(e["state"].ik_error_m for e in states)
    checks.append(Check("R2", "inverse kinematics on the real swings: forward kinematics puts the shoulder, elbow "
                        "and wrist back where the file has them (worst)",
                        f"{worst_ik:.1e} m over {ran} of {len(paths)} swings", "<= 1e-9 m",
                        PASS if worst_ik <= 1e-9 else FAIL, label=PREDICTED))
    worst_m = 0.0
    for e in states:
        st = e["state"]
        _, Jl = sens.jacobian(chain.mirrored(st.world), st.x)
        worst_m = max(worst_m, sens.mirror_difference(e["J"], Jl, st.sd))
    checks.append(Check("R3", "each real swing mirrored gives the same sensitivities, side flipped (worst)",
                        f"{worst_m:.1e} over {ran} of {len(paths)} swings", f"<= {G5_BAR:g}",
                        PASS if worst_m <= G5_BAR else FAIL, label=PREDICTED))
    mc_lines, flagged = [], 0
    for i, e in enumerate(states):
        st = e["state"]
        cov = _cov(st.sd)
        d = sens.delta_sd(e["J"], cov)
        mc, missed = sens.monte_carlo_sd(st.world, st.x, cov, SIZES["g2_draws"], seed(0, 100 + i))
        err = float(np.max(np.abs(d[:2] / mc[:2] - 1.0)))
        flagged += int(err > sens.DISAGREE)
        mc_lines.append(f"{e['path']}: height {100 * d[0]:.1f} against {100 * mc[0]:.1f} cm, side {100 * d[1]:.1f} "
                        f"against {100 * mc[1]:.1f} cm; differ by {100 * err:.1f}%"
                        + ("  FLAGGED" if err > sens.DISAGREE else "") + f"; {missed} draws missed the wall")
    checks.append(Check("R5", f"delta-method sd against Monte Carlo ({SIZES['g2_draws']} draws) on each real swing, "
                        f"flagged when they differ by more than {100 * sens.DISAGREE:.0f}%",
                        f"{flagged} of {ran} swings flagged", "", REPORT, label=PREDICTED, lines=tuple(mc_lines)))
    checks.append(tail_check(states, ran))
    checks.append(agreement_check(sessions))
    return checks


def tail_check(states: list[dict[str, Any]], ran: int) -> Check:
    """R6 (added after the review): on each swing whose contact sits on a far bell tail, the delta-method height
    sd and the ranking with the peak and width sds (both ASSUMED) set to zero, against the full input sd."""
    lines, numbers = [], {}
    for e in states:
        st = e["state"]
        if not st.tails:
            continue
        J9 = st.world.J
        sd0 = st.sd.copy()
        sd0[2 * J9:4 * J9] = 0.0
        full = sens.delta_sd(e["J"], _cov(st.sd))[0]
        none = sens.delta_sd(e["J"], _cov(sd0))[0]
        sp0 = sens.rank_spread(st.world, st.x, _cov(sd0), SPREAD_DRAWS, seed(0, 300))
        top = max(e["spread"]["first_share"].items(), key=lambda kv: kv[1])[0]
        lines.append(f"{e['path']}: height sd {100 * full:.1f} cm, {100 * none:.1f} cm with no peak or width sd; "
                     f"{top} first in {100 * e['spread']['first_share'][top]:.0f}% of redraws, "
                     f"{100 * sp0['first_share'][top]:.0f}% with none")
        numbers[e["path"]] = {"height_sd_m": full, "height_sd_no_bell_sd_m": none,
                              "first_share": e["spread"]["first_share"][top],
                              "first_share_no_bell_sd": sp0["first_share"][top], "input": top}
    return Check("R6", "swings whose contact sits on a far rate-bell tail: the delta-method height sd and the "
                 "ranking with the ASSUMED peak and width sds set to zero, against the full input sd",
                 f"{len(lines)} of {ran} swings on a far tail", "", REPORT, label=PREDICTED, lines=tuple(lines),
                 numbers=numbers, note="added after the review: where the two differ a lot, that swing's sd and "
                 "ranking are dominated by the ASSUMED bell width")


def agreement_check(sessions: list[str]) -> Check:
    """R4: physics against the learned model on the built sessions' hits. NOT RUN when no swing is compared."""
    from coach.rules_fix import contact_point
    from model.data import FEATURES

    items, total, learned_from = [], 0, []
    predicts: dict[str, Any] = {}
    dropped = {"no finite features": 0, "no usable swing file": 0, "swing could not be made a state": 0}
    assumed_launch = 0
    for name in sessions:
        table, rows = io.load_session(name)
        total += len(rows)
        model = io.stored_model(str(table.player)) if table.player else None
        if model is not None and all(c in model.gps for c in real.WALL_OUTCOMES):
            feats = tuple(model.features)

            def predict(Z: np.ndarray, m=model) -> np.ndarray:
                return np.stack([m.gps[o].latent(Z)[0] for o in real.WALL_OUTCOMES], axis=1)

            learned_from.append(f"{name}: the stored model of {table.player} (PREDICTED)")
        elif len(rows) >= 30:
            feats = tuple(FEATURES)
            F = np.array([[float(r[c]) for c in feats] for r in rows])
            Y = np.array([[float(r[o]) for o in real.WALL_OUTCOMES] for r in rows])
            predict = fit_learned(F, Y)
            learned_from.append(f"{name}: the repo's GP fitted here on its {len(rows)} clean drives ({FITTED})")
        else:
            learned_from.append(f"{name}: no stored model and only {len(rows)} clean drives, too few to fit one")
            continue
        predicts[name] = (predict, feats)
        for r in rows:
            f = np.array([_number(r.get(c)) for c in feats])
            if not np.all(np.isfinite(f)):
                dropped["no finite features"] += 1
                continue
            swing = io.hit_swing(name, str(r.get("hit_id")))
            if swing is None:
                dropped["no usable swing file"] += 1
                continue
            el, az = _number(r.get("launch_elev_deg")), _number(r.get("launch_dir_deg"))
            launch = (el, az) if np.isfinite(el) and np.isfinite(az) else None
            assumed_launch += int(launch is None)
            try:
                st = real.swing_state(swing, launch=launch, contact=tuple(contact_point(table, r)))
            except SwingStateError:
                dropped["swing could not be made a state"] += 1
                continue
            items.append((st.world, st.x, f, name))
    drop = ", ".join(f"{k} {v}" for k, v in dropped.items())
    drop_line = (f"hits dropped: {sum(dropped.values())} ({drop}); measured launch missing or not finite, so the "
                 f"ASSUMED drive used: {assumed_launch}")
    if not items:
        why = "no data session is built yet" if not sessions else "no hit had both a swing file and a learned model"
        return Check("R4", "agreement with the learned model's fix effects (sign and ratio; neither is called right)",
                     f"0 of {total} swings compared: {why}", "", NOT_RUN, label="",
                     lines=tuple(learned_from + ([drop_line] if total else [])),
                     numbers={"compared": 0, "of": total, "dropped": dropped})
    result: dict[str, Any] = {}
    compared = 0
    for name, (predict, feats) in predicts.items():
        mine = [(w, x, f) for w, x, f, s in items if s == name]
        res, n = compare_swings(mine, feats, predict, tuple(c for c in real.FIX_SIZE if c not in NOT_COMPARED))
        result[name] = res
        compared += n
    lines = list(learned_from) + [drop_line]
    for name, res in result.items():
        lines += [f"{name}: {line}" for line in agreement_lines(res)]
        lines += [f"{name}: {c} +{real.FIX_SIZE[c]:g}: {why}" for c, why in NOT_COMPARED.items()]
    lines.append(court_reading(result))
    status = REPORT if compared else NOT_RUN
    return Check("R4", "agreement with the learned model's fix effects (sign and ratio; neither is called right)",
                 f"{compared} of {total} swings compared; {sum(dropped.values())} dropped", "", status,
                 label=PREDICTED if compared else "", lines=tuple(lines),
                 numbers={"compared": compared, "of": total, "result": result, "dropped": dropped,
                          "assumed_launch": assumed_launch, "not_compared": list(NOT_COMPARED)})


def _number(v: Any) -> float:
    """A hit-table cell as a float, NaN when it is missing or not a number."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


COURT_COLUMN, COURT_OUTCOME, COURT_SHARE, COURT_MIN = "forearm_roll_deg", "wall_y_m", 0.70, 30


def court_reading(result: dict[str, Any]) -> str:
    """The reading registered in docs/frontier/GRADPHYS.md section 4, before any court data existed: the share of
    swings where physics and the learned model give the face fix's change in wall height the same sign, pooled
    over the sessions. Report only: it never changes the exit code, and it says nothing about which is right."""
    agree = sum(r[COURT_COLUMN][COURT_OUTCOME]["sign_agree"] for r in result.values() if COURT_COLUMN in r)
    of = sum(r[COURT_COLUMN][COURT_OUTCOME]["of"] for r in result.values() if COURT_COLUMN in r)
    if of < COURT_MIN:
        return (f"registered reading NOT RUN: {of} of the {COURT_MIN} swings it needs compared on the face fix's "
                "wall height")
    share = agree / of
    word = "AGREE" if share >= COURT_SHARE else "DISAGREE"
    return (f"registered reading (report only): the face fix's wall-height change has the same sign in {agree} of "
            f"{of} swings ({100 * share:.0f}%), bar {100 * COURT_SHARE:.0f}%: {word}. Neither is called right.")


# ---- the command ---------------------------------------------------------------------------------------------------

def summary(checks: list[Check], seconds: float) -> str:
    counts = {s: sum(c.status == s for c in checks) for s in (PASS, FAIL, REPORT, NOT_RUN, SMOKE)}
    marg = sum(c.marginal and c.status == PASS for c in checks)
    return (f"{counts[PASS]} PASS ({marg} MARGINAL), {counts[FAIL]} FAIL, {counts[REPORT]} REPORT, "
            f"{counts[NOT_RUN]} NOT RUN, {counts[SMOKE]} SMOKE in {seconds:.0f} s")


def exit_code(checks: list[Check], mode: str) -> int:
    if any(c.status == FAIL for c in checks):
        return 1
    if mode == "real" and any(c.id == "R4" and c.status == NOT_RUN for c in checks):
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gradphys.validate", description=(
        "Every pass bar of gradphys (how much each joint moves the wall point). Report only."))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="every check with a known answer (MOCK)")
    mode.add_argument("--real", action="store_true", help="the committed swings and any built data session")
    parser.add_argument("--seed-set", type=int, default=0, help="0 is the registered run; 1 and up draw again")
    parser.add_argument("--smoke", action="store_true", help="a quick run that prints SMOKE, never PASS or FAIL")
    parser.add_argument("--swing", nargs="*", help="swing files for --real (default: the committed ones)")
    parser.add_argument("--session", nargs="*", help="data sessions for --real (default: every built data session)")
    parser.add_argument("--no-fusion", action="store_true", help="--real: use the ASSUMED sd, do not run fusion")
    parser.add_argument("--json", nargs="?", const="", help="also write the table as JSON (default: a new file under "
                        "data/processed/frontier/gradphys/)")
    args = parser.parse_args(argv)
    if args.seed_set < 0:
        print("gradphys.validate: --seed-set must be 0 or more", file=sys.stderr)
        return 2
    start = time.perf_counter()
    name = "synthetic" if args.synthetic else "real"
    out_path = None
    if args.json is not None:  # checked before the run (since the review), so a refusal never follows a long run
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = Path(args.json) if args.json else io.default_json(
            f"{name}-set{args.seed_set}" if args.synthetic else name, stamp)
        try:
            full = io.check_path(out_path)
            if full.exists() or Path(out_path).is_symlink():
                raise WriteRefused(f"{full} already exists: this package never replaces a file, give a new path")
        except GradPhysError as exc:
            print(f"gradphys.validate: {exc}", file=sys.stderr)
            return 2
    try:
        if args.synthetic:
            head = (f"gradphys validate --synthetic, seed set {args.seed_set}" + (", SMOKE (fewer draws, no verdict)"
                                                                                 if args.smoke else "") +
                    ". Every number is MOCK. report_only: true")
            checks = synthetic(args.seed_set, args.smoke)
        else:
            paths = list(args.swing) if args.swing else list(io.COMMITTED_SWINGS)
            sessions = list(args.session) if args.session is not None else io.session_names()
            io.check_session_names(sessions)  # a trial or misspelt session stops the run before any work
            head = (f"gradphys validate --real: {len(paths)} swing files, {len(sessions)} data sessions. Physics on a "
                    "real swing is PREDICTED. report_only: true")
            checks = real_checks(paths, sessions, use_fusion=not args.no_fusion)
    except (InputFileError, GradPhysError) as exc:
        print(f"gradphys.validate: {exc}", file=sys.stderr)
        return 2
    seconds = time.perf_counter() - start
    lines = [head, ""]
    for c in checks:
        lines += c.line()
    code = exit_code(checks, name)
    written, refused = None, None
    if out_path is not None:  # written before the summary line, so the line always names the true exit code
        payload = {"report_only": True, "mode": name, "seed_set": args.seed_set if args.synthetic else None,
                   "smoke": bool(args.smoke), "label": MOCK if args.synthetic else PREDICTED,
                   "checks": [c.as_json() for c in checks], "summary": summary(checks, seconds), "exit": code}
        try:
            written = io.write_json(out_path, payload)
        except GradPhysError as exc:
            refused, code = exc, 2
    lines += ["", f"summary: {summary(checks, seconds)}; exit {code}"]
    print("\n".join(lines))
    if written is not None:
        print(f"report written to {written}")
    if refused is not None:
        print(f"gradphys.validate: {refused}", file=sys.stderr)
    return code


__all__ = ["BASE_SEED", "Check", "WORKED", "check_g1", "check_g2", "check_g3", "check_g4", "check_g5", "check_g6",
           "curvature", "exit_code", "main", "real_checks", "seed", "synthetic", "worked_example"]

if __name__ == "__main__":
    raise SystemExit(main())
