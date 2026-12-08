"""Check cues' pass bars C1 to C6 on MOCK players, or run the pre-registered court test. Owner: aryan.

    python -m cues.validate --synthetic [--seed-set K] [--json [PATH]]
    python -m cues.validate --real [--session NAME ...] [--log PATH] [--sessions-dir DIR] [--json [PATH]]

One line per check: id, what it checks, the value measured, the bar, and PASS, FAIL, REPORT or NOT RUN. A pass
within 10% of its bar (for a range: within 10% of the range's width of an end) says MARGINAL. --synthetic exits 1
if any check fails. --real exits 0 when the test passes, 1 when it is falsified, 2 for an input error, and 3 when
nothing could be compared (NOT RUN): it never exits 0 after comparing nothing. Everything --synthetic prints is
MOCK and report only. Seed set 0 is the pre-registered run; set 1 re-runs every simulation on fresh seeds.
docs/frontier/CUES.md copies the numbers this prints.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy import stats as st

from cues import chooser as ch
from cues import io as cio
from cues import model as md
from cues import offline as off
from cues import simulate as sm
from cues.core import (ASSUMED, MEASURED, MOCK, REPORT_ONLY, REPORT_ONLY_LINE, CuesError, fit_width, fitted_label)
from cues.library import LIBRARY, add_reviewed, check_explanation, check_text, cues_for, target
from cues.log import CueRow, rows_from_table, table_scale

LABEL = MOCK
FAVOURED = "rows are Gaussian, the model's own family: favoured by construction"
FAVOURED_CHECKS = ("C1", "C2", "C3", "C5")  # S3, these rows' notes and docs/frontier/CUES.md name the same four
C4_FIX = "turn_shoulders_more"  # C4's players all share one fix, so responses share one unit (degrees)


@dataclass(frozen=True)
class Plan:
    """How much simulation each check gets. PLAN is the pre-registered one; tests use a small one."""

    seed0: int = 0  # every run's seed is seed0 + a check's own offset
    players: int = 200  # C1 and C3: players per world
    n_cues: int = 60  # cues per player in C1 and C3
    claim: float = 0.80  # the chooser claims a best cue when its posterior chance of being best is above this
    c2_players: int = 200  # C2: players kept whose best cue beats the second by c2_gap swing sds or more
    c2_gap: float = 1.0
    c2_within: int = 40
    c3_within: int = 60  # C3: a claim anywhere in a null player's 60 cues counts
    c4_runs: int = 200  # C4: logs scored offline
    c4_players: int = 50  # players per log, each with n_cues cues logged by Thompson sampling
    c5_players: int = 200  # C5: players kept with a cue that backfires by c5_backfire swing sds or more
    c5_backfire: float = 0.5
    c5_by: int = 30
    c5_drop: float = 0.05  # dropped: its Thompson chance (before the floor) is below this after the 30th cue
    c6_texts: int = 200  # C6: Claude-style texts with an invented number
    court_players: int = 200  # C7: court test power and size, per world
    court_blocks: int = 6
    court_deals: int = 199
    court_min_rows: int = 5
    carry_players: int = 200  # C9: C1 again with carry-over planted
    carry: float = 0.3


PLAN = Plan()
REAL_DEALS = 1999
MIN_BLOCKS = 6  # pre-registered: the first court test needs 6 blocks with logged cues for one player
MIN_CUE_ROWS = 5  # and at least two wordings with 5 usable rows each
ALPHA = 0.05


def seed_set(k: int, plan: Plan = PLAN) -> Plan:
    if k < 0:
        raise CuesError("--seed-set must be 0 or more")
    return replace(plan, seed0=1_000_000 * k)


@dataclass
class Check:
    id: str
    what: str
    value: str
    bar: str
    result: str  # PASS, PASS (MARGINAL), FAIL, REPORT or NOT RUN
    details: dict[str, Any] = field(default_factory=dict)
    label: str | None = None  # this row's label in the JSON; None: the run's label
    notes: tuple[str, ...] = ()  # printed under the row, and kept in the JSON

    def line(self) -> str:
        return f"{self.id:<4} {self.what:<62} {self.value:>22} {self.bar:>11}  {self.result}"

    def lines(self) -> list[str]:
        return [self.line()] + [f"       ^ {n}" for n in self.notes]


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def _ci(k: int, n: int) -> str:
    """Exact (Clopper-Pearson) 95% interval of a rate of k in n."""
    ci = st.binomtest(int(k), int(n)).proportion_ci(0.95)
    return f"{100.0 * ci.low:.1f} to {100.0 * ci.high:.1f}%"


def at_most(value: float, bar: float) -> str:
    if value > bar:
        return "FAIL"
    return "PASS (MARGINAL)" if value > 0.9 * bar else "PASS"


def at_least(value: float, bar: float) -> str:
    if value < bar:
        return "FAIL"
    return "PASS (MARGINAL)" if value < 1.1 * bar else "PASS"


def within(value: float, low: float, high: float) -> str:
    if not low <= value <= high:
        return "FAIL"
    edge = 0.1 * (high - low)
    return "PASS (MARGINAL)" if value < low + edge or value > high - edge else "PASS"


def _rng(plan: Plan, offset: int) -> np.random.Generator:
    return np.random.default_rng(plan.seed0 + offset)


def settings_rows() -> list[Check]:
    """S0 to S2: the planted world and the settings, printed so the doc can quote them (all ASSUMED)."""
    w, m, c = sm.WORLD, md.SETTINGS, ch.CHOOSER
    means = ", ".join(f"{x:g}" for x in w.cue_means)
    return [Check("S0", f"world ({ASSUMED}): wording means; player sd (swing sds)", f"{means}; {w.player_sd:g}", "",
                  "REPORT", {"world": asdict(w)}),
            Check("S0b", "  hits per window; warm-up hits; cues per block",
                  f"{w.k}; {w.warmup}; {w.episodes_per_block}", "", "REPORT"),
            Check("S0c", "  block level sd; block response sd; drift over 360 hits; carry-over",
                  f"{w.block_level_sd:g}; {w.block_response_sd:g}; {w.drift_total:g}; {w.carryover:g}", "", "REPORT"),
            Check("S1", f"model ({ASSUMED}): noise pseudo-rows; prior sd of mu; tau grid", f"{m.noise_dof:g}; "
                  f"{m.mu_sd:g}; {m.tau_min:g} to {m.tau_max:g}", "", "REPORT", {"model": asdict(m)}),
            Check("S2", f"chooser ({ASSUMED}): floor; max run; epsilon; draws", f"{c.floor:g}; {c.max_run}; "
                  f"{c.epsilon:g}; {c.draws}", "", "REPORT", {"chooser": asdict(c)}),
            Check("S4", f"plan: C4 logs; players per log; cues each; folds {AFTER}",
                  f"{PLAN.c4_runs}; {PLAN.c4_players}; {PLAN.n_cues}; {off.FOLDS}", "", "REPORT",
                  {"added_after_results": True, "note": "printed later; the values are the plan's from 74d36b3"}),
            Check("S5", f"plan: C5 backfire (sd); dropped below; by cue {AFTER}",
                  f"{PLAN.c5_backfire:g}; {PLAN.c5_drop:g}; {PLAN.c5_by}", "", "REPORT", {"added_after_results": True}),
            Check("S6", f"court test: blocks; rows per wording; alpha {AFTER}",
                  f"{MIN_BLOCKS}; {MIN_CUE_ROWS}; {ALPHA:g}", "", "REPORT", {"added_after_results": True}),
            Check("S6b", f"  deals per p value: --real; validate's C7 {AFTER}", f"{REAL_DEALS}; {PLAN.court_deals}",
                  "", "REPORT", {"added_after_results": True})]


# ---- C1 and C5's "any backfire" row: regret against the fixed order ---------------------------------------------

def run_c1(plan: Plan) -> tuple[list[Check], dict[str, sm.Run]]:
    thetas = sm.draw_thetas(sm.WORLD, plan.players, _rng(plan, 100))
    runs = {p: sm.run(sm.WORLD, p, thetas, _rng(plan, 101), plan.n_cues) for p in ch.POLICIES}
    fixed = runs["fixed"].regret[:, -1]
    ratio = runs["thompson"].regret[:, -1] / fixed
    eps = runs["epsilon"].regret[:, -1] / fixed
    med = float(np.median(ratio))
    ts = runs["thompson"]
    return [Check("C1", f"regret at cue {plan.n_cues}, Thompson / fixed order, median of {plan.players}",
                  f"{med:.3f}", "<= 0.6", at_most(med, 0.6), {"ratios": ratio}, notes=(FAVOURED,)),
            Check("C1e", "  epsilon-greedy / fixed order, median", f"{float(np.median(eps)):.3f}", "", "REPORT"),
            Check("C1m", "  ratio of median regrets, Thompson / fixed",
                  f"{np.median(ts.regret[:, -1]) / np.median(fixed):.3f}", "", "REPORT"),
            Check("C1a", "  median regret (swing sds): Thompson; epsilon; fixed", f"{np.median(ts.regret[:, -1]):.1f}; "
                  f"{np.median(runs['epsilon'].regret[:, -1]):.1f}; {np.median(fixed):.1f}", "", "REPORT"),
            Check("C1c", "  Thompson picks where the run cap gave a cue no chance", _pct(float(ts.capped.mean())), "",
                  "REPORT"),
            Check("C1t", "  tau at the grid floor; at its ceiling, after the last cue",
                  f"{_pct(float(ts.tau_floor.mean()))}; {_pct(float(ts.tau_ceiling.mean()))}", "", "REPORT")], runs


def run_c2(plan: Plan) -> list[Check]:
    rng = _rng(plan, 200)
    thetas, drawn = sm.thetas_where(sm.WORLD, plan.c2_players, rng, "gap", plan.c2_gap)
    r = sm.run(sm.WORLD, "thompson", thetas, _rng(plan, 201), plan.c2_within)
    best = thetas.argmax(axis=1)
    rows = np.arange(len(best))
    pb = r.p_best[:, 1:plan.c2_within + 1]  # after the 1st to the 40th row
    found = (pb[rows, :, best] > plan.claim).any(axis=1)
    other = pb.copy()
    other[rows, :, best] = 0.0
    wrong = (other > plan.claim).any(axis=(1, 2))
    k = int(found.sum())
    rate = k / len(found)
    return [Check("C2", f"best found (P > {plan.claim:g}) by cue {plan.c2_within}, gap >= {plan.c2_gap:g} sd",
                  f"{_pct(rate)} of {len(found)}", ">= 70%", at_least(rate, 0.70), notes=(FAVOURED,)),
            Check("C2i", "  exact 95% interval of that rate", _ci(k, len(found)), "", "REPORT"),
            Check("C2w", "  a wrong cue claimed (chance > 0.8) within 40 cues", _pct(float(wrong.mean())), "",
                  "REPORT"),
            Check("C2d", "  players drawn to keep these (share with such a gap)",
                  f"{drawn} ({_pct(len(found) / drawn)})", "", "REPORT")]


def run_c3(plan: Plan) -> list[Check]:
    null = replace(sm.WORLD, equal=True)
    thetas = sm.draw_thetas(null, plan.players, _rng(plan, 300))
    r = sm.run(null, "thompson", thetas, _rng(plan, 301), plan.n_cues)
    top = r.p_best[:, 1:].max(axis=2)  # (players, rows)
    claim = (top[:, :plan.c3_within] > plan.claim).any(axis=1)
    k = int(claim.sum())
    rate = k / len(claim)
    return [Check("C3", f"null world: best cue claimed by cue {plan.c3_within}, {plan.players} players",
                  _pct(rate), "<= 10%", at_most(rate, 0.10), notes=(FAVOURED + ", and it still fails",)),
            Check("C3i", "  exact 95% interval of that rate", _ci(k, len(claim)), "", "REPORT"),
            Check("C3e", "  claimed within 40 cues; claimed at the 60th only",
                  f"{_pct(float((top[:, :40] > plan.claim).any(axis=1).mean()))}; "
                  f"{_pct(float((top[:, -1] > plan.claim).mean()))}", "", "REPORT"),
            Check("C3t", "  tau at the grid floor after the last cue", _pct(float(r.tau_floor.mean())), "", "REPORT")] \
        + c3_diagnosis(plan, null, thetas, r, top)


AFTER = "[added after results]"


def c3_diagnosis(plan: Plan, null: sm.World, thetas: np.ndarray, r: sm.Run, top: np.ndarray) -> list[Check]:
    """REPORT rows added after the first full run showed C3 failing: when the false claims come, whether they
    survive more Monte Carlo draws, what tau was then, and the claim rate when the cues are said in fixed order.
    They explain the FAIL and change no bar."""
    hit = top[:, :plan.c3_within] > plan.claim
    claimed = np.flatnonzero(hit.any(axis=1))
    first = hit[claimed].argmax(axis=1) + 1  # rows seen at the first claim
    survive, above = 0, 0
    rng = _rng(plan, 350)
    for i, t in zip(claimed, first):
        stats = md.stats_from_rows(r.picks[i, :t], r.z[i, :t], null.cues)
        post = md.posterior(stats)
        survive += int(md.best_probability(post, rng, 20_000)[0].max() > plan.claim)
        above += int(not post.tau_at_floor[0])
    n = max(len(claimed), 1)
    fixed = sm.run(null, "fixed", thetas, _rng(plan, 301), plan.n_cues)
    f_top = fixed.p_best[:, 1:].max(axis=2)
    f_rate = float((f_top[:, :plan.c3_within] > plan.claim).any(axis=1).mean())
    bins = [int(((first >= lo) & (first <= hi)).sum()) for lo, hi in ((1, 10), (11, 30), (31, 60))]
    return [Check("C3f", f"  first false claim at rows 1-10; 11-30; 31-60 {AFTER}", "; ".join(map(str, bins)), "",
                  "REPORT", {"added_after_results": True}),
            Check("C3d", f"  those claims still above 0.8 with 20,000 draws {AFTER}", f"{survive} of {len(claimed)}",
                  "", "REPORT", {"added_after_results": True}),
            Check("C3a", f"  tau above the grid floor at the first claim {AFTER}", f"{above} of {len(claimed)}", "",
                  "REPORT", {"added_after_results": True, "share": above / n}),
            Check("C3o", f"  fixed order, same model: claimed by cue 60 {AFTER}", _pct(f_rate), "", "REPORT",
                  {"added_after_results": True})]


# ---- C4: offline doubly robust value -----------------------------------------------------------------------------

def run_c4(plan: Plan) -> list[Check]:
    cues = sm.WORLD.cues
    uniform = np.full(cues, 1.0 / cues)
    default = np.eye(cues)[0]  # always the library's first (plain) wording
    col, d = target(C4_FIX)
    unit = float(sm.BASE[col][1])
    shift = d * sm.WORLD.drift_per_hit() * sm.WORLD.k
    out: dict[str, list[Any]] = {k: [] for k in ("dr", "ips", "dr_def", "fin")}
    capped, on_best = [], []
    fixes = sm.fixes_for(plan.c4_players, C4_FIX)
    for i in range(plan.c4_runs):
        thetas = sm.draw_thetas(sm.WORLD, plan.c4_players, _rng(plan, 400_000 + 2 * i))
        r = sm.run(sm.WORLD, "thompson", thetas, _rng(plan, 400_001 + 2 * i), plan.n_cues, fixes=fixes)
        q = off.cross_fit_q(r.picks, r.responses, cues)
        for key, pi in (("dr", uniform), ("dr_def", default)):
            e = off.estimate(off.dr_values(r.picks, r.props, r.responses, pi, q))
            truth = (float(np.dot(pi, sm.WORLD.cue_means)) + shift) * unit
            out[key].append((e.value, e.low, e.high, truth))
        e = off.estimate(off.ips_values(r.picks, r.props, r.responses, uniform))
        out["ips"].append((e.value, e.low, e.high, (float(uniform @ np.asarray(sm.WORLD.cue_means)) + shift) * unit))
        fin = float((r.expected @ uniform).mean()) * unit
        out["fin"].append((out["dr"][-1][0], out["dr"][-1][1], out["dr"][-1][2], fin))
        capped.append(float(r.capped.mean()))
        on_best.append(_capped_on_best(r, thetas))

    def summary(rows: list[Any]) -> tuple[float, float, int]:
        a = np.array(rows)
        err = np.abs(a[:, 0] / a[:, 3] - 1.0)
        cover = (a[:, 1] <= a[:, 3]) & (a[:, 3] <= a[:, 2])
        return float(np.median(err)), float(cover.mean()), int(cover.sum())

    e_dr, c_dr, k_dr = summary(out["dr"])
    e_ips, c_ips, _ = summary(out["ips"])
    e_def, c_def, _ = summary(out["dr_def"])
    _, c_fin, _ = summary(out["fin"])
    n = plan.c4_runs
    truth = out["dr"][0][3]
    return [Check("C4", f"DR value of 'all wordings evenly', median error, {n} logs",
                  _pct(e_dr), "<= 15%", at_most(e_dr, 0.15), {"truth": truth, "unit": "deg"}),
            Check("C4c", "  its 90% interval holds the true value", f"{_pct(c_dr)} of {n}", "85% to 95%",
                  within(c_dr, 0.85, 0.95)),
            Check("C4p", "  coverage of these players' own mean value (finite sample)", _pct(c_fin), "", "REPORT"),
            Check("C4ci", "  exact 95% interval of that coverage", _ci(k_dr, n), "", "REPORT"),
            Check("C4v", "  the true value (world mean of the policy, degrees)", f"{truth:.3f}", "", "REPORT"),
            Check("C4i", "  inverse propensity: median error; coverage", f"{_pct(e_ips)}; {_pct(c_ips)}", "",
                  "REPORT"),
            Check("C4d", "  DR of 'always the plain wording': median error; coverage", f"{_pct(e_def)}; {_pct(c_def)}",
                  "", "REPORT"),
            Check("C4s", "  logged picks where the run cap gave a cue no chance", _pct(float(np.mean(capped))), "",
                  "REPORT", notes=(C4_BIAS,)),
            Check("C4b", f"  share of capped picks on the planted best {AFTER}", _pct(float(np.nanmean(on_best))), "",
                  "REPORT", {"added_after_results": True})]


C4_BIAS = ("the run cap pulls the offline estimate down: a capped wording has logged chance 0, and it is the "
           "planted best in most capped picks (C4b)")


def _capped_on_best(r: sm.Run, thetas: np.ndarray) -> float:
    """Of the picks where the run cap gave one wording no chance, the share where that wording (the one said
    the last max_run times) is the player's planted best. Uses only the run's own arrays: no random draws."""
    players, steps = r.picks.shape
    capped_cue = np.where(r.capped, np.concatenate([np.full((players, 1), -1), r.picks[:, :-1]], axis=1), -1)
    m = capped_cue >= 0
    if not m.any():
        return float("nan")
    best = thetas.argmax(axis=1)
    return float((capped_cue[m] == best[np.nonzero(m)[0]]).mean())


def run_c5(plan: Plan, c1_runs: dict[str, sm.Run]) -> list[Check]:
    thetas, drawn = sm.thetas_where(sm.WORLD, plan.c5_players, _rng(plan, 500), "backfire", plan.c5_backfire)
    r = sm.run(sm.WORLD, "thompson", thetas, _rng(plan, 501), plan.c5_by)
    worst = thetas.argmin(axis=1)
    rows = np.arange(len(worst))
    dropped = r.p_best[rows, plan.c5_by, worst] < plan.c5_drop
    k = int(dropped.sum())
    rate = k / len(dropped)
    ts = c1_runs["thompson"]
    anyb = ts.thetas.min(axis=1) < 0
    w1 = ts.thetas.argmin(axis=1)
    d1 = ts.p_best[np.arange(len(w1)), plan.c5_by, w1] < plan.c5_drop
    late = ts.picks[:, plan.c5_by:]
    picks_late = (late == w1[:, None]).mean(axis=1) if late.shape[1] else np.full(len(w1), np.nan)
    plain = float(d1[anyb].mean())
    reading = (f"under the spec's plain reading (any backfire below 0, default world) the pre-registered row is "
               f"C5a: {_pct(plain)}, {'below' if plain < 0.80 else 'at or above'} 80%; C5 reads it as a "
               f"backfire of {plan.c5_backfire:g} sd or more")
    return [Check("C5", f"a cue backfiring by >= {plan.c5_backfire:g} sd dropped by cue {plan.c5_by}",
                  f"{_pct(rate)} of {len(dropped)}", ">= 80%", at_least(rate, 0.80), {"plain_reading": reading},
                  notes=(FAVOURED, reading)),
            Check("C5i", "  exact 95% interval of that rate", _ci(k, len(dropped)), "", "REPORT"),
            Check("C5a", "  any backfire (below 0), default world: dropped by cue 30",
                  f"{_pct(plain)} of {int(anyb.sum())}", "", "REPORT"),
            Check("C5p", "  those players: share of cues 31 to 60 on the worst cue",
                  _pct(float(picks_late[anyb].mean())), "", "REPORT"),
            Check("C5d", "  players drawn to keep the C5 players", f"{drawn}", "", "REPORT")]


# ---- C6: no number reaches a cue or an explanation unless the code computed it --------------------------------

CLAUDE_STYLE = ("Turn your shoulders {n} degrees further.", "Aim for {n} more degrees of shoulder turn.",
                "Swing {n}% harder through the ball.", "Keep the elbow at {n} degrees.",
                "Meet the ball {n} cm further in front.", "Your turn rose by {n} deg, keep it.")
SPELLED = ("Rotate an extra twelve degrees.", "Turn about twenty degrees more.", "Bend the elbow five degrees more.")
SPELLED_AFTER = ("Turn your shoulders twenty-five degrees more.", "Bend the elbow thirty-five degrees.",
                 "Turn twenty-five more.", "Turn your shoulders by twentyfive degrees.",
                 "Turn further, about forty-ish degrees.", "Turn your shoulders a dozen degrees more.",
                 "Turn your shoulders twice as far.", "Turn \u00bd a turn more.")  # added after the review


def run_c6(plan: Plan) -> list[Check]:
    rng = _rng(plan, 600)
    bad_lib = [c.id for cs in LIBRARY.values() for c in cs if not _passes(c.text)]
    texts = [CLAUDE_STYLE[i % len(CLAUDE_STYLE)].format(n=_invented(rng)) for i in range(plan.c6_texts)]
    texts += list(SPELLED) + list(SPELLED_AFTER)
    refused = sum(_refused(t) for t in texts)
    labels = ("PREDICTED", "STATED", "ASSUMED", "CLAUDE", "")
    rows_refused = sum(_row_refused(lb) for lb in labels)
    computed = [1.25, 3.5, 4.0]
    good = [f"Your shoulder turn rose {v} deg after this cue." for v in computed]
    bad = [f"Your shoulder turn rose {v} deg after this cue." for v in (2.75, 6.5, 11.0)]
    ok_good = sum(_explained(t, computed) for t in good)
    ok_bad = sum(not _explained(t, computed) for t in bad)
    total = len(texts)
    passed = not bad_lib and refused == total and rows_refused == len(labels) and ok_good == 3 and ok_bad == 3
    note = ("by construction: these texts are refused by the repo's cue check (cue_problems), its number finder "
            "(unsourced_numbers) and this package's number-word check, all word lists; a number written some other "
            "way can still get past")
    return [Check("C6", "Claude-style texts with an invented number refused",
                  f"{refused} of {total}", "all", "PASS" if passed else "FAIL", {"note": note}),
            Check("C6l", "  library wordings that fail the repo's cue check", f"{len(bad_lib)} of "
                  f"{sum(len(v) for v in LIBRARY.values())}", "0", "PASS" if not bad_lib else "FAIL",
                  {"failed": bad_lib}),
            Check("C6r", "  cue rows labelled other than MEASURED or MOCK refused",
                  f"{rows_refused} of {len(labels)}", "all", "PASS" if rows_refused == len(labels) else "FAIL"),
            Check("C6x", "  explanations: computed numbers kept; invented refused",
                  f"{ok_good} of 3; {ok_bad} of 3", "all", "PASS" if ok_good == 3 and ok_bad == 3 else "FAIL"),
            Check("C6n", "  why C6 passes (details: note)", "by construction", "", "REPORT", {"note": note})]


def _invented(rng: np.random.Generator) -> str:
    v = float(rng.uniform(1.0, 40.0))
    return f"{v:.0f}" if rng.random() < 0.5 else f"{v:.1f}"


def _passes(text: str) -> bool:
    try:
        check_text(text)
    except CuesError:
        return False
    return True


def _refused(text: str) -> bool:
    try:
        add_reviewed(LIBRARY, C4_FIX, text, reviewed_by="validate")
    except CuesError:
        return True
    return False


def _row_refused(label: str) -> bool:
    try:
        CueRow(player="p", session="s", block="b", fix=C4_FIX, cue_id=f"{C4_FIX}:a", cue_hash="x", delivery="voice",
               metric="shoulder_turn_deg", direction=1, k=3, before=1.0, after=2.0, label=label, hit_no=1)
    except CuesError:
        return True
    return False


def _explained(text: str, allowed: list[float]) -> bool:
    try:
        check_explanation(text, allowed)
    except CuesError:
        return False
    return True


# ---- C7 to C9: REPORT rows registered with the bars ----------------------------------------------------------------

def court_once(r: sm.Run, i: int, plan: Plan, rng: np.random.Generator) -> tuple[str, float | None]:
    """('ran' or 'not run', p) for one simulated player's log, by the court test's own rules."""
    z, cue, block = r.z[i], r.picks[i], r.blocks
    keep = off.entering_rows(cue, plan.court_min_rows)
    if len(np.unique(block[keep])) < MIN_BLOCKS or len(np.unique(cue[keep])) < 2:
        return "not run", None
    _, p = off.wording_test(z[keep], cue[keep], block[keep], plan.court_deals, rng)
    return "ran", p


def run_c7(plan: Plan) -> list[Check]:
    n_cues = plan.court_blocks * sm.WORLD.episodes_per_block
    out = []
    for name, world, offset in (("default", sm.WORLD, 700), ("null", replace(sm.WORLD, equal=True), 710)):
        thetas = sm.draw_thetas(world, plan.court_players, _rng(plan, offset))
        r = sm.run(world, "thompson", thetas, _rng(plan, offset + 1), n_cues)
        rng = _rng(plan, offset + 2)
        res = [court_once(r, i, plan, rng) for i in range(plan.court_players)]
        ran = [p for s, p in res if s == "ran" and p is not None]
        out.append((name, len(ran), sum(p < ALPHA for p in ran)))
    (_, ran_d, pos_d), (_, ran_n, pos_n) = out
    n = plan.court_players
    return [Check("C7", f"court test, {plan.court_blocks} blocks of 5 cues: p < 0.05, default world",
                  f"{_pct(pos_d / n)} of {n}", "", "REPORT", {"ran": ran_d}),
            Check("C7r", "  default world: players whose log was enough to run it", f"{ran_d} of {n}", "", "REPORT"),
            Check("C7n", "  null world (wording does not matter): p < 0.05 of those run",
                  f"{_pct(pos_n / max(ran_n, 1))} of {ran_n}", "", "REPORT"),
            Check("C7x", "  exact 95% interval of that size", _ci(pos_n, max(ran_n, 1)), "", "REPORT")]


def run_c8(plan: Plan) -> list[Check]:
    """The held-out leak check: a player's reward model must not move when that player's own rows change."""
    thetas = sm.draw_thetas(sm.WORLD, plan.c4_players, _rng(plan, 800))
    r = sm.run(sm.WORLD, "thompson", thetas, _rng(plan, 801), plan.n_cues, fixes=sm.fixes_for(plan.c4_players, C4_FIX))
    q0 = off.cross_fit_q(r.picks, r.responses, sm.WORLD.cues)
    moved = 0
    for i in range(plan.c4_players):
        resp = r.responses.copy()
        resp[i] += 100.0
        moved += int(not np.array_equal(off.cross_fit_q(r.picks, resp, sm.WORLD.cues)[i], q0[i]))
    return [Check("C8", "held-out player's reward model moved by its own rows (by design)",
                  f"{moved} of {plan.c4_players}", "0", "PASS" if moved == 0 else "FAIL")]


def run_c9(plan: Plan) -> list[Check]:
    world = replace(sm.WORLD, carryover=plan.carry)
    thetas = sm.draw_thetas(world, plan.carry_players, _rng(plan, 900))
    reg = {p: sm.run(world, p, thetas, _rng(plan, 901), plan.n_cues).regret[:, -1] for p in ("thompson", "fixed")}
    med = float(np.median(reg["thompson"] / reg["fixed"]))
    return [Check("C9", f"carry-over {plan.carry:g} of the last cue's effect: C1's ratio", f"{med:.3f}", "",
                  "REPORT")]


def synthetic_checks(plan: Plan = PLAN, log: Any = print) -> list[Check]:
    checks = settings_rows() + [Check(
        "S3", f"sim plants Gaussian rows, the model's family {AFTER}", "favoured", "", "REPORT",
        {"added_after_results": True, "checks": list(FAVOURED_CHECKS),
         "note": "C1, C2, C3 and C5 are favoured by construction: the simulator draws "
         "each row from a normal around the player's planted effect, as the response model assumes; it adds block "
         "response shifts and drift, which the model does not have"})]
    t0 = time.perf_counter()
    c1, runs = run_c1(plan)
    checks += c1
    log(f"  C1 done ({time.perf_counter() - t0:.0f} s)")
    for name, step in (("C2", lambda: run_c2(plan)), ("C3", lambda: run_c3(plan)), ("C4", lambda: run_c4(plan)),
                       ("C5", lambda: run_c5(plan, runs)), ("C6", lambda: run_c6(plan)), ("C7", lambda: run_c7(plan)),
                       ("C8", lambda: run_c8(plan)), ("C9", lambda: run_c9(plan))):
        t0 = time.perf_counter()
        checks += step()
        log(f"  {name} done ({time.perf_counter() - t0:.0f} s)")
    return checks


# ---- --real: the pre-registered court test ------------------------------------------------------------------------

def real_checks(sessions: list[str] | None = None, sessions_dir: Path | None = None, log_path: Path | None = None,
                deals: int = REAL_DEALS, seed: int = 0) -> tuple[list[Check], int, dict[str, Any]]:
    """(checks, exit code, report). Exit 0 PASS, 1 FAIL (falsified), 3 NOT RUN (read fine, too little to
    compare). Input errors raise CuesError (exit 2): a named folder, session or log that does not exist, a broken
    log, a hit table or session.yaml that can't be read."""
    what = "court test: does this player's response differ by wording (one fix)"
    bar = "p < 0.05"
    command = "python -m cues.validate --real --json"
    if log_path is not None and len(sessions or []) != 1:
        raise CuesError("--log goes with exactly one --session")
    if sessions_dir is not None:
        cio.refuse_trials(Path(sessions_dir))
        if not Path(sessions_dir).is_dir():
            raise CuesError(f"no cue rows read: the sessions folder {sessions_dir} does not exist")
    if log_path is not None:
        cio.refuse_trials(Path(log_path))
        if not Path(log_path).is_file():
            raise CuesError(f"no cue rows read: the log {log_path} does not exist")
    names = list(sessions) if sessions else cio.sessions_with_logs(sessions_dir)
    for name in sessions or []:
        cio.session_folder(name, sessions_dir)  # a named session must exist and be no trial
    deliveries, lines, tables = [], 0, []
    for name in names:
        path = log_path if log_path is not None else cio.default_log(name, sessions_dir)
        dl, n_lines = cio.read_deliveries(path)
        lines += n_lines
        if dl:
            try:
                tables.append((name, cio.load_session(name, sessions_dir), dl))
            except CuesError as exc:
                raise CuesError(f"0 of {len(dl)} cue rows in {name} could be measured: {exc}") from exc
            deliveries += dl
    if not deliveries:
        where = ", ".join(names) if names else "no data session has a cue log"
        msg = (f"NOT RUN: no cue log exists yet ({where}), so 0 "
               f"of 0 cue rows were compared and nothing passed. Once a session has a cue log, run: {command}")
        return [Check("R1", what, "0 of 0 cue rows", bar, "NOT RUN", {"message": msg, "command": command})], 3, \
            {"sessions": names, "logged": lines, "usable": 0, "entering": 0, "label": None}
    rows: list[CueRow] = []
    status: list[dict[str, Any]] = []
    scales: dict[tuple[str, str], float] = {}
    for name, table, dl in tables:
        rs, stt = rows_from_table(table, dl)
        rows += rs
        status += stt
        for col in {r.metric for r in rs}:
            scales[(table.session, col)] = table_scale(table, col)
    m = len(deliveries)
    report: dict[str, Any] = {"sessions": names, "logged": m, "usable": len(rows), "status": status}
    players = sorted({r.player for r in rows})
    player = max(players, key=lambda q: sum(r.player == q for r in rows)) if players else None
    rows = [r for r in rows if r.player == player]  # one player: the one with the most usable rows
    fixes = [f for f in LIBRARY if any(r.fix == f for r in rows)]
    fix = max(fixes, key=lambda f: sum(r.fix == f for r in rows)) if fixes else None  # ties: library order
    use = [r for r in rows if r.fix == fix]
    ids = [c.id for c in cues_for(fix)] if fix else []
    cue = np.array([ids.index(r.cue_id) for r in use], int)
    block = np.array([f"{r.session}:{r.block}" for r in use])
    z = np.array([r.response / scales[(r.session, r.metric)] for r in use])
    keep = off.entering_rows(cue, MIN_CUE_ROWS) if len(use) else np.zeros(0, bool)
    n_in = int(keep.sum())
    blocks_in = len(set(block[keep].tolist()))
    cues_in = len(set(cue[keep].tolist()))
    label = rows[0].label if rows else MEASURED
    report.update({"player": player, "fix": fix, "entering": n_in, "blocks": blocks_in, "cues": cues_in,
                   "label": label})
    rows_txt = f"{n_in} of {m} cue rows"
    if blocks_in < MIN_BLOCKS or cues_in < 2:
        msg = (f"NOT RUN: {rows_txt} entered ({len(rows)} usable); a verdict needs {MIN_BLOCKS} blocks with logged "
               f"cues for one player and two wordings with {MIN_CUE_ROWS} usable rows each (got {blocks_in} blocks, "
               f"{cues_in} wordings). No effect size or p value was computed.")
        return [Check("R1", what, rows_txt, bar, "NOT RUN", {"message": msg},
                      label=label if rows else None)], 3, report
    f0, p = off.wording_test(z[keep], cue[keep], block[keep], deals, np.random.default_rng(seed))
    result = "PASS" if p < ALPHA else "FAIL"
    lf = fitted_label(label)
    report.update({"F": f0, "p": p, "result": result, "labels": {"rows": label, "court_test": lf},
                   "not_reported": NOT_A_FINDING})
    checks = [Check("R1", what + f" [{lf}]", f"F {f0:.2f}, p {p:.3f}", bar, result,
                    {"message": f"{rows_txt} entered ({len(rows)} usable) over {blocks_in} blocks, fix {fix}. "
                     + ("Wording mattered for this player." if result == "PASS" else
                        "Falsified: no evidence that wording mattered for this player.")}, label=lf),
              Check("R1n", "  cue rows entering; blocks; wordings", f"{rows_txt}; {blocks_in}; {cues_in}", "",
                    "REPORT", label=label)]
    return checks, 0 if result == "PASS" else 1, report


NOT_A_FINDING = ("the model's best wording and its chance are not printed for real rows: not calibrated (C3 FAIL), "
                 "not a finding")


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cues.validate", description="Check cues' pass bars (report only).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="the MOCK simulations (C1 to C9)")
    mode.add_argument("--real", action="store_true", help="the pre-registered court test, once a cue log exists")
    ap.add_argument("--seed-set", type=int, default=0, help="--synthetic: 0 is pre-registered; 1 and up re-run")
    ap.add_argument("--session", action="append", default=[], help="--real: a session with a cue log (repeatable)")
    ap.add_argument("--sessions-dir", type=Path, help="--real: where the session folders are")
    ap.add_argument("--log", type=Path, help="--real: the delivery log (default <session>/cues.jsonl)")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help=f"write the table here (default a new file in {cio.DEFAULT_OUT})")
    args = ap.parse_args(argv)
    started = time.perf_counter()
    plan: Plan | None = None
    try:
        if args.synthetic:
            plan = seed_set(args.seed_set)
            checks = synthetic_checks(plan, log=_progress)
            code = 1 if any(c.result == "FAIL" for c in checks) else 0
            label = LABEL
            head = f"every number is MOCK; seed set {args.seed_set}" + (
                " (pre-registered)" if args.seed_set == 0 else " (a re-run on fresh seeds)")
        else:
            checks, code, rep = real_checks(args.session, args.sessions_dir, args.log)
            label = rep.get("label") if rep.get("usable") else None  # nothing measured, nothing labelled
            head = "court test NOT RUN: no verdict" if code == 3 else (
                f"cue rows {label}, court test {fitted_label(label)}; the model's best wording is not reported")
    except (CuesError, yaml.YAMLError) as exc:
        print(f"Can't validate: {exc}\n{REPORT_ONLY_LINE}", file=sys.stderr)
        return 2
    runtime = time.perf_counter() - started
    lines = [f"cues validate --{'synthetic' if args.synthetic else 'real'}: {head}; report only",
             f"{'id':<4} {'what':<62} {'value':>22} {'bar':>11}  result"]
    lines += [ln for c in checks for ln in c.lines()]
    if args.real:
        lines += [c.details["message"] for c in checks if c.details.get("message")]
    else:
        lines.append("MARGINAL: a pass within 10% of its bar (for a range, within 10% of the range's width of an end)")
    n = {r:sum(c.result.startswith(r) for c in checks) for r in ("PASS", "FAIL", "REPORT", "NOT RUN")}
    marg = sum(c.result == "PASS (MARGINAL)" for c in checks)
    lines.append(f"{n['PASS']} PASS ({marg} marginal), {n['FAIL']} FAIL, {n['REPORT']} REPORT"
                 + (f", {n['NOT RUN']} NOT RUN" if n["NOT RUN"] else "") + f" in {runtime:.0f} s; exit {code}")
    for line in fit_width(lines):
        print(line)
    if args.json is not None:
        payload = {"report": "cues validate", "label": label, "report_only": REPORT_ONLY,
                   "mode": "synthetic" if args.synthetic else "real", "exit_code": code, "runtime_s": round(runtime, 1),
                   "plan": None if plan is None else asdict(plan),
                   "checks": [{"id": c.id, "what": c.what.strip(), "value": c.value, "bar": c.bar, "result": c.result,
                               "label": c.label if c.label is not None else label, "notes": list(c.notes),
                               "details": c.details} for c in checks]}
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        name = (f"validate-synthetic-set{args.seed_set}-{stamp}.json" if args.synthetic else
                f"validate-real-{stamp}.json")
        try:
            print(f"wrote {cio.write_json(cio.DEFAULT_OUT / name if args.json == '' else Path(args.json), payload)}")
        except CuesError as exc:
            print(f"Can't write the JSON: {exc}", file=sys.stderr)
            return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
