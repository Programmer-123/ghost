"""The pass bars K1 to K7 as functions, shared by python -m strike.validate and the tests. Owner: aryan.

    K1  through the squash pack, the kernel reproduces model/evaluate.py's held-out predictions, scores and shuffle
        test (average, ridge, GP; the same folds) on model/synthetic.py's session, to 1e-9 (k1). Also run on the
        MOCK fixture and on a table of odd rows. The data path (rows, reasons, arrays, folds) is printed apart
        from the evaluation numbers, which come from the same model/evaluate.py code on both sides. A table both
        sides refuse is NOT RUN: nothing was compared
    K2  squash rows round trip without loss (k2)
    K3  each world's planted relations: the GP's shuffle p below 0.01 (k3_planted); each world's null variant
        (squash included): p above 0.05 in at least 93% of runs (k3_null)
    K4  the fix search finds the planted fix in at least 90% of simulated players, per pack (k4); and it is
        model/fix.py's search when there are no skeleton files (k4_matches_repo). In the toy worlds only the
        shifts a perfect predictor undoes count as faults (oracle-filtered), so k4_all reports, with no bar,
        every shift: the GP's pick against the perfect predictor's
    K5  no sport word and no pack import in the kernel, nothing outside strike imports strike, every pack lints
    K6  python -m strike.demo runs and prints the table (k6)
    KD  each toy world is deterministic: the same seed gives the same session, null session, simulated player and
        fix, and another seed a different session (kd)
    K7  the column-map importer round trips a made-up launch-monitor file and refuses a missing mapped column

Every number a synthetic world makes is MOCK. Each check is a Check: id, what, value, bar, status (PASS, FAIL or
REPORT) and data for the JSON report.
"""

from __future__ import annotations

import ast
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from coach.hit_table import OUTCOME_COLUMNS
from coach.hits import HitTable
from coach.rules_fix import FIX_COLUMNS
from model import data as model_data
from model import evaluate as model_evaluate
from model import fix as model_fix
from model import store as model_store
from strike import io as strike_io
from strike import demo as strike_demo
from strike.demo import fix_name
from strike.kernel.columns import ColumnMapError, column_map, factors, to_events, to_rows
from strike.kernel.data import build
from strike.kernel.event import MOCK, StrikeEvent
from strike.kernel.learn import LEARNERS, SHUFFLES, Learned, learn, shuffle
from strike.kernel.learn import evaluate as kernel_evaluate
from strike.kernel.lint import lint
from strike.kernel.pack import SimPlayer, SportPack
from strike.kernel.search import DRAWS, Candidate, _gain, search, truth_changes
from strike.packs import packs, squash

TOLERANCE = 1e-9
PLANTED_P = 0.01
NULL_P = 0.05
NULL_SHARE = 0.93
FIX_SHARE = 0.90
CALIBRATION_SHARE = 0.95
KERNEL_WORDS = ("squash", "wall", "racket", "golf", "club", "tennis", "serve", "forehand", "badminton", "shuttle",
                "smash", "cricket", "bowl", "boxing", "punch", "javelin")
NULL_RUNS = 600
NULL_PER_BLOCK = 6
NULL_SHUFFLES = 99
NULL_SEED = 10_000
CALIBRATION_SEED = 1_000
ALL_SHIFTS_SEED = 2_000  # the all-shifts K4 report: seeds no other check or calibration uses
NOT_RUN = "NOT RUN"  # a check that compared nothing; validate exits with its own code (never 0) when one appears
FIXED_CLOCK = datetime(2026, 12, 3, tzinfo=timezone.utc)  # the stored model's "built" field, never the time now


@dataclass
class Check:
    """One line of validate's output."""

    id: str
    what: str
    value: str
    bar: str
    status: str  # PASS, FAIL, REPORT or NOT RUN
    data: dict[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        return f"{self.id:<4} | {self.what} | {self.value} | {self.bar} | {self.status}"

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "what": self.what, "value": self.value, "bar": self.bar, "status": self.status,
                "data": self.data}


def verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


# ---- comparing two results ----------------------------------------------------------------------------------

@dataclass
class Diff:
    """The largest difference between the numbers of two nested results, and any difference in their shape."""

    largest: float = 0.0
    numbers: int = 0
    problems: list[str] = field(default_factory=list)


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def compare(a: Any, b: Any, path: str = "", diff: Diff | None = None) -> Diff:
    """Walk two nested results (dicts, lists, tuples, arrays, numbers, text, bools, None) side by side. Numbers are
    compared by their absolute difference, NaN only with NaN; everything else must be equal."""
    diff = Diff() if diff is None else diff
    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)) or set(a) != set(b):
            diff.problems.append(f"{path}: keys differ")
            return diff
        for k in a:
            compare(a[k], b[k], f"{path}/{k}", diff)
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        x, y = np.asarray(a), np.asarray(b)
        if x.shape != y.shape:
            diff.problems.append(f"{path}: shapes {x.shape} and {y.shape}")
        elif x.dtype.kind in "biuf" and y.dtype.kind in "biuf":
            x, y = x.astype(float), y.astype(float)
            if (np.isnan(x) != np.isnan(y)).any():
                diff.problems.append(f"{path}: the missing values differ")
            ok = ~np.isnan(x) & ~np.isnan(y)
            if ok.any():
                diff.largest = max(diff.largest, float(np.abs(x[ok] - y[ok]).max()))
            diff.numbers += int(ok.sum())
        elif x.tolist() != y.tolist():
            diff.problems.append(f"{path}: values differ")
    elif isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))) or len(a) != len(b):
            diff.problems.append(f"{path}: lengths differ")
            return diff
        for i, (u, v) in enumerate(zip(a, b)):
            compare(u, v, f"{path}[{i}]", diff)
    elif _is_number(a) and _is_number(b):
        u, v = float(a), float(b)
        if math.isnan(u) or math.isnan(v):
            if not (math.isnan(u) and math.isnan(v)):
                diff.problems.append(f"{path}: {a!r} and {b!r}")
        else:
            diff.largest = max(diff.largest, abs(u - v))
            diff.numbers += 1
    elif type(a) is not type(b) and not (isinstance(a, (bool, np.bool_)) and isinstance(b, (bool, np.bool_))):
        diff.problems.append(f"{path}: {type(a).__name__} and {type(b).__name__}")
    elif a != b:
        diff.problems.append(f"{path}: {a!r} and {b!r}")
    return diff


def _diff_text(d: Diff) -> str:
    text = f"largest difference {d.largest:.1e} over {d.numbers:,} numbers"
    if d.problems:
        text += f"; {len(d.problems)} other differences, first: {d.problems[0]}"
    return text


# ---- K1 and K2: the squash pack against today's code ---------------------------------------------------------

def k1(table: HitTable, shuffles: int = SHUFFLES, check_id: str = "K1", what: str = "") -> Check:
    """The kernel (through the squash pack) against model.data.dataset and model.evaluate.evaluate on one hit
    table: the rows used and why the others were left out, the folds, every held-out prediction (mean, low, high),
    the score table, and the shuffle test with the same seed."""
    what = what or f"squash: kernel = model.evaluate on {table.session}"
    bar = f"<= {TOLERANCE:g}, same rows, folds and counts"
    errors: dict[str, str] = {}
    try:
        ds = model_data.dataset(table)
        split = model_evaluate.lobo(ds)
        ref = model_evaluate.evaluate(ds, split, shuffles=shuffles, models=LEARNERS, do_ablation=False)
    except ValueError as exc:
        errors["model.evaluate"] = str(exc)
    try:
        events = squash.events_from_table(table)
        data = build(squash.PACK, events, squash.features_for(events), OUTCOME_COLUMNS)
        got = kernel_evaluate(data, LEARNERS, shuffles=shuffles)
    except ValueError as exc:
        errors["kernel"] = str(exc)
    if errors:
        if len(errors) == 2:  # nothing was compared, so nothing passed: NOT RUN, never a quiet REPORT
            return Check(check_id, what, f"NOT RUN: both refuse the table, nothing was compared "
                                         f"({errors['kernel']})", bar, NOT_RUN, {"errors": errors})
        (who, why), = errors.items()
        return Check(check_id, what, f"only {who} refuses the table: {why}", bar, "FAIL", {"errors": errors})
    # The data path is what the adapter and the pack's gates decide. The evaluation numbers come from the same
    # model/evaluate.py code on both sides, so they agree whenever the data path does; they are printed apart.
    data_pairs = {
        "row ids": ([r.get("hit_id") for r in ds.rows], [e.id for e in data.events]),
        "X": (ds.X, data.X), "Y": (ds.Y, data.Y), "groups": (ds.groups, data.groups), "label": (ds.label, data.label),
        "used": (ds.counts["used"], data.counts["used"]), "dropped": (ds.counts["dropped"], data.counts["dropped"]),
        "blocks": (ds.counts["blocks"], data.counts["blocks"]),
        "folds": (split.folds, got.split.folds), "skipped": (split.skipped, got.split.skipped),
    }
    eval_pairs = {
        "predictions": (ref["_preds"], got.predictions), "scores": (ref["table"], got.table),
        "shuffle": (ref.get("shuffle", {}), got.shuffle),
    }
    d_data, d_eval = Diff(), Diff()
    for d, pairs in ((d_data, data_pairs), (d_eval, eval_pairs)):
        for name, (a, b) in pairs.items():
            compare(a, b, name, d)
    ok = all(not d.problems and d.largest <= TOLERANCE for d in (d_data, d_eval))
    value = (f"data path (rows, reasons, arrays, folds): {_diff_text(d_data)}; evaluation (the same "
             f"model/evaluate.py code on both sides): {_diff_text(d_eval)} ({data.n} strikes, {len(split.folds)} "
             f"folds, {shuffles} shuffles, {data.label})")
    return Check(check_id, what, value, bar, verdict(ok),
                 {"largest_difference": max(d_data.largest, d_eval.largest), "numbers": d_data.numbers + d_eval.numbers,
                  "problems": (d_data.problems + d_eval.problems)[:20],
                  "data_path": {"largest_difference": d_data.largest, "numbers": d_data.numbers},
                  "evaluation_numbers": {"largest_difference": d_eval.largest, "numbers": d_eval.numbers},
                  "strikes": data.n, "label": data.label, "predicted": got.predicted, "counts": data.counts,
                  "evaluation": got.to_json()})


def odd_table(table: HitTable) -> HitTable:
    """The first five blocks of a table with odd values planted in them (MOCK): a shadow swing, a missing or None
    event, clean as None, 1 or numpy's True or missing, NaN, infinity, text, a bool, an int, numpy numbers, a
    missing outcome and a block of None. model/data.py and the kernel must treat each the same way."""
    rows = [dict(r) for r in table.rows[:95]]
    rows[0]["event"] = "shadow"
    rows[1]["event"] = None
    del rows[2]["event"]
    rows[4]["clean"] = None
    rows[5]["clean"] = 1
    rows[6]["clean"] = np.True_
    del rows[7]["clean"]
    rows[8]["elbow_deg"] = float("nan")
    rows[9]["elbow_deg"] = repr(rows[9]["elbow_deg"])
    rows[10]["hand_speed_mps"] = np.float64(rows[10]["hand_speed_mps"])
    rows[11]["wall_x_m"] = float("inf")
    rows[12]["stance_deg"] = True
    del rows[13]["wall_y_m"]
    rows[14]["block"] = None
    rows[15]["shoulder_turn_deg"] = 25
    rows[16]["contact_height_m"] = "n/a"
    rows[17]["roll_rate_dps"] = np.float32(1500.0)
    rows[18]["speed_launch_mps"] = np.int64(40)
    return HitTable(session=table.session, rows=rows, source="strike odd rows (MOCK)", mock=True,
                    geometry=table.geometry, geometry_label="MOCK", player=table.player)


def odd_rows(table: HitTable) -> list[dict[str, Any]]:
    """Rows the hit table never writes but a lossless adapter must still carry (MOCK)."""
    full = table.rows[0]
    return [
        {},
        {"hit_id": "odd-1"},
        {"hit_id": "odd-2", "elbow_deg": float("nan"), "wall_x_m": float("inf"), "clean": np.True_, "event": None},
        {"hit_id": "odd-3", "hand_speed_mps": np.float32(9.5), "hit_no": np.int64(3), "block": None},
        {"not_a_column": [1, 2], "hit_id": "odd-4", "event": "shadow", "t_contact_s": "12.5"},
        {"hit_id": "odd-5", "player_id": 7, "session": ("a", 1), "flags": b"bytes"},
        dict(reversed(list(full.items()))),
    ]


def k2(tables: Sequence[HitTable], extra: Sequence[dict[str, Any]] = (), check_id: str = "K2",
       what: str = "squash rows round trip through the adapter") -> Check:
    """Each row to a strike and back: the same columns in the same order, each holding the very same object."""
    rows = [(t.data_label, r) for t in tables for r in t.rows] + [(MOCK, r) for r in extra]
    changed, values = [], 0
    for label, r in rows:
        back = squash.to_row(squash.to_event(r, label))
        values += len(r)
        if list(back) != list(r) or any(back[k] is not r[k] for k in r):
            changed.append(str(r.get("hit_id")))
    return Check(check_id, what, f"{len(rows)} rows, {values:,} values: {len(changed)} rows changed",
                 "every value the same object, in the same column and order", verdict(bool(rows) and not changed),
                 {"rows": len(rows), "values": values, "changed": changed[:20]})


# ---- K3: planted relations and null worlds -----------------------------------------------------------------

def planted(pack: SportPack, seed: int = 0, shuffles: int = SHUFFLES) -> tuple[dict[str, dict[str, Any]], int]:
    """The GP's shuffle test on one session of the pack's world: ({outcome: real MAE, p, ...}, strikes)."""
    data = build(pack, pack.world.session(seed))
    return shuffle(data, "gp", shuffles, seed), data.n


def k3_planted(pack_name: str, result: dict[str, dict[str, Any]], strikes: int, check_id: str) -> Check:
    worst = max(result, key=lambda c: result[c]["p"])
    shuffles = result[worst]["shuffles"]
    return Check(check_id, f"{pack_name}: planted relations found, GP shuffle test, {shuffles} shuffles (MOCK)",
                 f"largest p {result[worst]['p']:.4f} ({worst}) of {len(result)} outcomes, {strikes} strikes",
                 f"every p < {PLANTED_P:g}", verdict(all(r["p"] < PLANTED_P for r in result.values())),
                 {"p": {c: r["p"] for c, r in result.items()},
                  "real_mae": {c: r["real_mae"] for c, r in result.items()},
                  "shuffled_mae_median": {c: r["shuffled_mae_median"] for c, r in result.items()},
                  "shuffles": shuffles, "strikes": strikes})


def null_runs(pack: SportPack, runs: int = NULL_RUNS, per_block: int = NULL_PER_BLOCK,
              shuffles: int = NULL_SHUFFLES, first_seed: int = NULL_SEED) -> list[dict[str, Any]]:
    """Each run: a new null session (each strike given another strike's outcomes) and the GP's shuffle test on one
    outcome, the outcomes taken in turn. Every run is independent, so the p values are too."""
    out = []
    for r in range(runs):
        c = pack.outcome_names[r % len(pack.outcome_names)]
        data = build(pack, pack.world.session(first_seed + r, null=True, per_block=per_block), outcomes=(c,))
        out.append({"seed": first_seed + r, "outcome": c, "p": shuffle(data, "gp", shuffles, seed=r)[c]["p"],
                    "strikes": data.n})
    return out


def k3_null(pack: SportPack, runs: list[dict[str, Any]], check_id: str) -> Check:
    above = sum(r["p"] > NULL_P for r in runs)
    share = above / len(runs) if runs else 0.0
    per = {c: f"{sum(r['p'] > NULL_P for r in runs if r['outcome'] == c)}/"
              f"{sum(r['outcome'] == c for r in runs)}" for c in pack.outcome_names}
    shuffles = NULL_SHUFFLES
    return Check(check_id, f"{pack.name} null world: runs with GP shuffle p > {NULL_P:g} ({len(runs)} runs, "
                           f"{shuffles} shuffles, {runs[0]['strikes'] if runs else 0} strikes each) (MOCK)",
                 f"{share:.1%} ({above}/{len(runs)})", f">= {NULL_SHARE:.0%}", verdict(share >= NULL_SHARE),
                 {"share": share, "above": above, "runs": len(runs), "per_outcome": per,
                  "p": [r["p"] for r in runs]})


# ---- K4: the smallest fix --------------------------------------------------------------------------------------

def true_gain(model: Learned, player: SimPlayer, fix: Candidate) -> float:
    """What one fix (its feature, way and size) is really worth on the player's strikes: the world's own noiseless
    change in each target outcome, through the same loss and averaging as the search (MOCK)."""
    outcomes = player.target.outcomes
    rows = [e for e in player.strikes if all(e.value(c) is not None for c in (*model.features, *outcomes))]
    X0 = np.array([[float(e.features[c]) for c in model.features] for e in rows], dtype=float)
    X1 = X0.copy()
    j = model.features.index(fix.feature)
    X1[:, j] = X0[:, j] + fix.direction * fix.size
    Y0 = {c: np.array([float(e.outcomes[c]) for e in rows], dtype=float) for c in outcomes}
    loss0 = np.asarray(player.target.loss(Y0), dtype=float)
    change = truth_changes(player.truth, outcomes)(rows, X0, X1, np.random.default_rng(0))
    return float(_gain(player.target, Y0, loss0, change)["mid"])


def fix_trials(pack: SportPack, per_fault: int, oracle_per_fault: int = 0, draws: int = DRAWS,
               first_seed: int = 0, faults: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Simulated players, per_fault for each of the world's faults (or the faults given): the GP learns their ten
    blocks and the kernel searches their faulty strikes. For the first oracle_per_fault of each, the same search with
    the world's own noiseless rules in place of the GP (a perfect predictor) says what the true best fix is, and how
    much of its true gain the GP's pick gets."""
    out = []
    for fault in pack.world.faults if faults is None else faults:
        for i in range(per_fault):
            player = pack.world.player(first_seed + i, fault)
            model = learn(build(pack, player.training))
            found = search(pack, model, player.target, player.strikes, draws=draws)
            row: dict[str, Any] = {"fault": fault, "seed": first_seed + i, "planted": fix_name(player.planted),
                                   "found": fix_name(found.best.key if found.best else None),
                                   "gain": None if found.best is None else dict(found.best.gain),
                                   "unit": found.unit, "label": found.label}
            if i < oracle_per_fault:
                truth = search(pack, model, player.target, player.strikes,
                               changes=truth_changes(player.truth, player.target.outcomes))
                row["oracle"] = fix_name(truth.best.key if truth.best else None)
                # The perfect predictor's single draw makes its gain the true gain of the best fix on offer.
                row["best_true_gain"] = None if truth.best is None else truth.best.gain["mid"]
                row["found_true_gain"] = 0.0 if found.best is None else true_gain(model, player, found.best)
            out.append(row)
    return out


def k4(pack: SportPack, trials: list[dict[str, Any]], check_id: str, players: int | None = None) -> list[Check]:
    """The share of trials whose found fix is the planted one. players: how many simulated players the trials
    come from, when each player hits every fault (the squash world); otherwise each trial is its own player."""
    right = sum(t["found"] == t["planted"] for t in trials)
    share = right / len(trials) if trials else 0.0
    by_fault = {f: f"{sum(t['found'] == t['planted'] for t in trials if t['fault'] == f)}/"
                   f"{sum(t['fault'] == f for t in trials)}" for f in pack.world.faults}
    wrong = Counter(f"{t['fault']}: {t['found']}" for t in trials if t["found"] != t["planted"])
    who = f"{len(trials)} trials of {players} simulated players" if players else \
        f"{len(trials)} simulated players"
    faults, candidates = pack.world.faults, pack.world.candidates
    which = "faults" if tuple(faults) == tuple(candidates) else \
        f"{len(faults)} of {len(candidates)} shifts (oracle-filtered):"
    checks = [Check(check_id, f"{pack.name}: the fix search finds the planted fix ({who}, {which} "
                              f"{', '.join(faults)}) (MOCK)",
                    f"{share:.1%} ({right}/{len(trials)}); by fault {by_fault}"
                    + (f"; missed: {dict(wrong)}" if wrong else ""), f">= {FIX_SHARE:.0%}",
                    verdict(share >= FIX_SHARE), {"share": share, "by_fault": by_fault, "trials": trials})]
    checked = [t for t in trials if "oracle" in t]
    if checked:
        agrees = sum(t["oracle"] == t["planted"] for t in checked)
        same = sum(t["oracle"] == t["found"] for t in checked)
        checks.append(Check(check_id + "o", f"{pack.name}: a perfect predictor (the world's own rules) picks the "
                                            "planted fix, and the GP's pick matches it (MOCK)",
                            f"planted {agrees}/{len(checked)}, GP = perfect {same}/{len(checked)}",
                            "the planted fix is the true best", "REPORT",
                            {"oracle_agrees": agrees, "gp_matches_oracle": same, "players": len(checked)}))
    return checks


def k4_all(pack: SportPack, trials: list[dict[str, Any]], check_id: str) -> Check:
    """REPORT, no bar: on every shift the world can plant (the K4 faults and the shifts the oracle filter left out),
    the GP's pick against a perfect predictor's: how often it is the same fix, and how much of the best true gain
    the GP's pick really gets (its true gain over the best true gain)."""
    checked = [t for t in trials if "oracle" in t]
    same = sum(t["found"] == t["oracle"] for t in checked)
    ratios = np.array([t["found_true_gain"] / t["best_true_gain"] for t in checked
                       if t["best_true_gain"] is not None and t["best_true_gain"] > 0], dtype=float)
    shifts = list(dict.fromkeys(t["fault"] for t in checked))
    by_shift = {f: f"{sum(t['found'] == t['oracle'] for t in checked if t['fault'] == f)}/"
                   f"{sum(t['fault'] == f for t in checked)}" for f in shifts}
    seeds = sorted({t["seed"] for t in checked})
    seed_text = f"seeds {seeds[0]} to {seeds[-1]}" if seeds else "no seeds"
    if len(ratios):
        ratio_text = (f"GP pick's true gain / best true gain: median {np.median(ratios):.2f}, lowest "
                      f"{ratios.min():.2f}, >= 0.9 in {np.mean(ratios >= 0.9):.0%} of {len(ratios)} players")
    else:
        ratio_text = "no player has a fix with a true gain above zero"
    share = same / len(checked) if checked else 0.0
    return Check(check_id, f"{pack.name}: all {len(shifts)} shifts, not only the {len(pack.world.faults)} K4 "
                           f"faults ({len(checked)} simulated players, {seed_text}): the GP's pick against a "
                           f"perfect predictor's (MOCK)",
                 f"same fix {same}/{len(checked)} ({share:.0%}); {ratio_text}; same fix by shift {by_shift}",
                 "no bar: what the oracle filter leaves out of K4", "REPORT",
                 {"same_fix": same, "players": len(checked), "by_shift": by_shift, "seeds": seeds,
                  "gain_ratio": ratios.tolist(),
                  "gain_ratio_median": float(np.median(ratios)) if len(ratios) else None,
                  "gain_ratio_share_at_least_0_9": float(np.mean(ratios >= 0.9)) if len(ratios) else None})


def _key(fix: str) -> str:
    column, sign = FIX_COLUMNS[fix]
    return f"{column} {'+' if sign > 0 else '-'}"


def k4_matches_repo(tables: Sequence[HitTable], draws: int = DRAWS, check_id: str = "K4r",
                    blocks: int | None = None) -> Check:
    """The kernel's search against model/fix.py's search with no skeleton files (each fix shifts its own column),
    block by block: the stored model from model/store.py's build, the kernel's from learn, on the same rows. Every
    size, gain (low, mid, high), median before and after, own range and cap, what was not checked, the best fix,
    and which strikes were used or left out."""
    d = Diff()
    searched = 0
    for table in tables:
        ds = model_data.dataset(table)
        held = model_evaluate.evaluate(ds, model_evaluate.lobo(ds), shuffles=0, models=("average", "gp"),
                                       do_ablation=False)
        stored = model_store.build(ds, held, str(table.player), clock=lambda: FIXED_CLOCK)
        events = squash.events_from_table(table)
        learned = learn(build(squash.PACK, events, squash.features_for(events), OUTCOME_COLUMNS))
        compare(stored.own_ranges, learned.own_ranges, f"{table.session}/own ranges", d)
        target = squash.target_for(table.geometry)
        names = list(dict.fromkeys(str(r.get("block")) for r in table.rows))[:blocks]
        for b in names:
            rows = [r for r in table.rows if str(r.get("block")) == b]
            ref = model_fix.search(stored, table, rows, sessions_dir=None, draws=draws)
            got = search(squash.PACK, learned, target, [e for e in events if str(e.block) == b], draws=draws)
            searched += 1
            at = f"{table.session}/{b}"
            ref_tried: dict[str, dict[str, Any]] = {}
            for c in ref["tried"]:
                ref_tried.setdefault(_key(c["fix"]), c)
            got_tried = {fix_name(c.key): c for c in got.tried}
            compare(sorted(ref_tried), sorted(got_tried), f"{at}/tried", d)
            for k in set(ref_tried) & set(got_tried):
                r, g = ref_tried[k], got_tried[k]
                compare([r["size"], r["gain"]["low"], r["gain"]["mid"], r["gain"]["high"], r["column_now"],
                         r["column_after"], list(r["own_range"]), r["capped_by_own_range"]],
                        [g.size, g.gain["low"], g.gain["mid"], g.gain["high"], g.now, g.after, list(g.own_range),
                         g.capped], f"{at}/{k}", d)
            skipped = sorted({_key(f) for f in ref["not_checked"] if FIX_COLUMNS[f][0] is not None})
            compare(skipped, sorted(got.not_checked), f"{at}/not checked", d)
            compare(list(dict.fromkeys(_key(c["fix"]) for c in ref["fixes"])), [fix_name(c.key) for c in got.fixes],
                    f"{at}/fixes in order", d)
            compare(None if ref["best"] is None else _key(ref["best"]["fix"]),
                    None if got.best is None else fix_name(got.best.key), f"{at}/best", d)
            compare([ref["hits_used"], sorted(i for i, _ in ref["left_out"])],
                    [got.used, sorted(str(i) for i, _ in got.left_out)], f"{at}/strikes used", d)
    return Check(check_id, f"squash: the kernel's fix search = model.fix.search with no skeleton files "
                           f"({searched} blocks, {draws} draws) (MOCK)",
                 _diff_text(d), f"<= {TOLERANCE:g}, same fixes, best and strikes",
                 verdict(not d.problems and d.largest <= TOLERANCE),
                 {"largest_difference": d.largest, "numbers": d.numbers, "problems": d.problems[:20],
                  "blocks": searched})


def calibrate(pack: SportPack, seeds: int, first_seed: int = CALIBRATION_SEED) -> list[Check]:
    """For every fault the world can plant: how often a perfect predictor (the world's own rules in the kernel's
    search) picks the planted fix, on seeds the checks never use. A fault is listed only at 95% or more."""
    checks = []
    for fault in pack.world.candidates:
        picks: Counter = Counter()
        planted_fix = ""
        for seed in range(first_seed, first_seed + seeds):
            player = pack.world.player(seed, fault)
            model = learn(build(pack, player.training))
            truth = search(pack, model, player.target, player.strikes,
                           changes=truth_changes(player.truth, player.target.outcomes))
            picks[fix_name(truth.best.key if truth.best else None)] += 1
            planted_fix = fix_name(player.planted)
        share = picks[planted_fix] / seeds
        listed = fault in pack.world.faults
        others = {k: v for k, v in picks.most_common() if k != planted_fix}
        checks.append(Check("C", f"{pack.name} {fault}: a perfect predictor picks the planted fix {planted_fix} "
                                 f"(seeds {first_seed} to {first_seed + seeds - 1}) (MOCK)",
                            f"{share:.0%} ({picks[planted_fix]}/{seeds})" + (f"; otherwise {others}" if others else ""),
                            f">= {CALIBRATION_SHARE:.0%} to be a fault; listed: {'yes' if listed else 'no'}",
                            verdict(share >= CALIBRATION_SHARE) if listed else "REPORT",
                            {"fault": fault, "share": share, "picks": dict(picks), "listed": listed}))
    return checks


def kd(pack: SportPack, check_id: str, seed: int = 0, draws: int = 100) -> Check:
    """The same seed twice gives the same session, null session, simulated player (training and faulty strikes) and
    fix; another seed gives a different session. Everything MOCK."""
    def snap(events: list[StrikeEvent]) -> list[tuple[Any, ...]]:
        return [(e.id, e.block, tuple(sorted(e.features.items())), tuple(sorted(e.outcomes.items()))) for e in events]

    def fix(player: SimPlayer) -> tuple[str, dict[str, float] | None]:
        found = search(pack, learn(build(pack, player.training)), player.target, player.strikes, draws=draws)
        return fix_name(found.best.key if found.best else None), None if found.best is None else dict(found.best.gain)

    fault = pack.world.faults[0]
    a, b = pack.world.player(seed, fault), pack.world.player(seed, fault)
    same = {"session": snap(pack.world.session(seed)) == snap(pack.world.session(seed)),
            "null session": snap(pack.world.session(seed, null=True)) == snap(pack.world.session(seed, null=True)),
            "player": snap(a.training + a.strikes) == snap(b.training + b.strikes) and a.target.aim == b.target.aim,
            "fix": fix(a) == fix(b)}
    other = snap(pack.world.session(seed + 1)) != snap(pack.world.session(seed))
    ok = all(same.values()) and other
    return Check(check_id, f"{pack.name}: the same seed gives the same session, null session, simulated player and "
                           f"fix ({draws} draws); seed {seed + 1} a different session (MOCK)",
                 "; ".join(f"{k} {'same' if v else 'DIFFERENT'}" for k, v in same.items())
                 + f"; seed {seed + 1} {'differs' if other else 'IDENTICAL'}", "all the same, the other seed differs",
                 verdict(ok), {"same": same, "other_seed_differs": other})


# ---- K5: the kernel stays sport-free, and pack lint ---------------------------------------------------------

def k5_words(check_id: str = "K5a") -> Check:
    found = {}
    files = strike_io.kernel_files()
    for p in files:
        text = strike_io.read_source(p).lower()
        hits = [w for w in KERNEL_WORDS if w in text]
        if hits:
            found[p.name] = hits
    return Check(check_id, f"the kernel's modules contain none of the words {', '.join(KERNEL_WORDS)} (any case, "
                           "inside any word)", f"{len(found)} of {len(files)} files: {found or 'none'}", "0 files",
                 verdict(not found and bool(files)), {"files": [p.name for p in files], "found": found})


def _imports(source: str) -> list[str]:
    names = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(("." * node.level) + (node.module or ""))
    return names


def k5_imports(check_id: str = "K5b") -> Check:
    bad = {}
    for p in strike_io.kernel_files():
        wrong = [m for m in _imports(strike_io.read_source(p))
                 if m.startswith(".") or (m.startswith("strike") and not m.startswith("strike.kernel"))]
        if wrong:
            bad[p.name] = wrong
    return Check(check_id, "the kernel imports nothing of strike's but the kernel (no pack, demo, check or io)",
                 f"{len(bad)} files: {bad or 'none'}", "0 files", verdict(not bad), {"found": bad})


# report-only packages that read the v2 engine core and packs; their own isolation tests keep the coach, the trial
# runner, the measuring code and the model away from them
REPORT_READERS = ("cricketpack", "packdemo")


def k5_report_only(check_id: str = "K5c") -> Check:
    """Nothing outside services/strike imports strike, but the report-only readers: the coach, the trial runner,
    the measuring code and the model never see it."""
    bad = {}
    for p in strike_io.service_files():
        if strike_io.SERVICES_DIR in p.parents and p.relative_to(strike_io.SERVICES_DIR).parts[0] in REPORT_READERS:
            continue
        names = [m for m in _imports(strike_io.read_source(p)) if m == "strike" or m.startswith("strike.")]
        if names:
            bad[str(p.relative_to(strike_io.SERVICES_DIR))] = names
    return Check(check_id, "report only: no module outside services/strike imports strike, but the report-only "
                           f"{', '.join(REPORT_READERS)}",
                 f"{len(bad)} modules: {bad or 'none'}", "0 modules", verdict(not bad), {"found": bad})


def k5_lint(check_id: str = "K5d") -> Check:
    problems = {name: lint(p) for name, p in packs().items()}
    count = sum(len(v) for v in problems.values())
    return Check(check_id, "pack lint: every feature has a unit, a sensor and cues; changeable ones a safe range "
                           "and steps; outcomes, target, gates, blocks and world declared",
                 f"{count} problems in {len(problems)} packs" + (f": {problems}" if count else ""), "0 problems",
                 verdict(count == 0), {"problems": problems})


# ---- K6: the demo ---------------------------------------------------------------------------------------------

def k6(output: str, returncode: int, check_id: str = "K6",
       what: str = "python -m strike.demo runs and prints the table") -> Check:
    names = list(strike_demo.packs())  # the packs the demo itself shows
    rows = {n: sum(line.startswith(n + " ") for line in output.splitlines()) for n in names}
    ok = returncode == 0 and all(v >= 3 for v in rows.values()) and "MOCK" in output.splitlines()[0]
    return Check(check_id, what, f"exit {returncode}, {len(output.splitlines())} lines; rows per pack {rows}",
                 "exit 0, every pack in all three tables, labelled MOCK", verdict(ok),
                 {"returncode": returncode, "rows": rows})


# ---- K7: the column-map importer -----------------------------------------------------------------------------

MOCK_COLUMN_MAP: dict[str, Any] = {  # a made-up launch monitor's export: every column name is invented
    "label": "MOCK", "player": "golfer1", "session": "mock-launch-monitor", "missing": ["", "-"],
    "columns": {
        "Mock shot": {"field": "id"},
        "Mock block": {"field": "block"},
        "Mock club speed": {"field": "club_speed_mps", "unit": "mph"},
        "Mock club path": {"field": "club_path_deg"},
        "Mock face angle": {"field": "face_angle_deg"},
        "Mock attack angle": {"field": "attack_angle_deg"},
        "Mock impact": {"field": "impact_x_mm", "unit": "in"},
        "Mock carry": {"field": "carry_m", "unit": "yd"},
        "Mock offline": {"field": "offline_m", "unit": "yd"},
        "Mock launch": {"field": "launch_deg"},
        "Mock spin": {"field": "spin_rpm"},
    },
}
MOCK_DIGITS = {"Mock club speed": 1, "Mock club path": 2, "Mock face angle": 2, "Mock attack angle": 2,
               "Mock impact": 3, "Mock carry": 1, "Mock offline": 1, "Mock launch": 1, "Mock spin": 0}
MOCK_NOTE = 'MOCK, made up "by hand"'


def mock_launch_monitor(seed: int = 0, per_block: int = 2) -> tuple[list[str], list[dict[str, str]]]:
    """A made-up launch-monitor export (MOCK): the golf world's strikes written in the made-up map's columns and
    units, with an unmapped note column and two cells the device left empty."""
    pack = packs()["golf_iron"]
    cmap = column_map(MOCK_COLUMN_MAP)
    columns = [e.column for e in cmap.entries]
    header = columns[:2] + ["Mock note"] + columns[2:]
    scale = factors(cmap, pack, header)
    rows = []
    for i, e in enumerate(pack.world.session(seed, per_block=per_block), start=1):
        row = {"Mock shot": str(i), "Mock block": str(e.block), "Mock note": MOCK_NOTE if i % 4 == 1 else ""}
        for entry in cmap.entries[2:]:
            v = e.features.get(entry.field, e.outcomes.get(entry.field))
            row[entry.column] = f"{float(v) / scale[entry.column]:.{MOCK_DIGITS[entry.column]}f}"
        rows.append(row)
    rows[2]["Mock spin"] = "-"
    rows[4]["Mock launch"] = ""
    return header, rows


def _strikes_match(a: list[StrikeEvent], b: list[StrikeEvent]) -> tuple[float, list[str]]:
    largest, problems = 0.0, []
    if len(a) != len(b):
        return largest, [f"{len(a)} strikes and {len(b)}"]
    for x, y in zip(a, b):
        same = (x.id, x.player, x.session, x.block, x.label, x.extras, x.fields) == \
            (y.id, y.player, y.session, y.block, y.label, y.extras, y.fields)
        if not same or set(x.features) != set(y.features) or set(x.outcomes) != set(y.outcomes):
            problems.append(f"strike {x.id}: fields differ")
            continue
        for k in [*x.features, *x.outcomes]:
            u, v = x.features.get(k, x.outcomes.get(k)), y.features.get(k, y.outcomes.get(k))
            if (u is None) != (v is None):
                problems.append(f"strike {x.id} {k}: {u!r} and {v!r}")
            elif u is not None:
                largest = max(largest, abs(u - v) / max(abs(u), 1e-300))
    return largest, problems


def k7(folder: Path | None = None) -> list[Check]:
    """The made-up export through the made-up map and back, then again (on disk in `folder` when given, else in
    memory); and the same file without one mapped column, which must be refused by that column's name."""
    pack = packs()["golf_iron"]
    cmap = column_map(MOCK_COLUMN_MAP)
    header, rows = mock_launch_monitor()

    def through(h: list[str], r: list[dict[str, str]], name: str) -> tuple[list[str], list[dict[str, str]]]:
        if folder is None:
            return strike_io.parse_csv(strike_io.format_csv(h, r))
        return strike_io.read_csv(strike_io.write_csv(folder / name, h, r))

    h1, r1 = through(header, rows, "mock_launch_monitor.csv")
    events = to_events(pack, h1, r1, cmap)
    h2, r2 = through(*to_rows(pack, events, cmap), "mock_launch_monitor_back.csv")
    again = to_events(pack, h2, r2, cmap)
    problems = [] if (h1, h2) == (header, header) else ["the header changed"]
    if r1 != rows:
        problems.append("the file did not read back as written")
    numeric = {e.column for e in cmap.entries if e.field not in ("id", "player", "session", "block")}
    largest = 0.0
    for a, b in zip(rows, r2):
        for c in header:
            if c not in numeric:
                if a[c] != b[c]:
                    problems.append(f"text column {c!r}: {a[c]!r} and {b[c]!r}")
            elif (a[c].strip() in cmap.missing) != (b[c].strip() in cmap.missing):
                problems.append(f"column {c!r}: a missing cell was not kept missing")
            elif a[c].strip() not in cmap.missing:
                u, v = float(a[c]), float(b[c])
                largest = max(largest, abs(u - v) / max(abs(u), 1e-300))
    rel, more = _strikes_match(events, again)
    problems += more
    largest = max(largest, rel)
    labels = sorted({e.label for e in events})
    where = "on disk" if folder is not None else "in memory"
    first = Check("K7a", f"golf_iron CSV importer: a made-up launch-monitor file ({len(rows)} strikes, "
                         f"{len(header)} columns, mph, in and yd) through a column map and back, {where} (MOCK)",
                  f"largest relative difference {largest:.1e}; {len(problems)} other differences; labels {labels}",
                  f"text identical, numbers within {TOLERANCE:g}, missing cells kept",
                  verdict(not problems and largest <= TOLERANCE and labels == [MOCK]),
                  {"strikes": len(rows), "columns": header, "largest_relative_difference": largest,
                   "problems": problems[:20]})
    gone = "Mock spin"
    try:
        to_events(pack, [c for c in header if c != gone], [{k: v for k, v in r.items() if k != gone} for r in rows],
                  cmap)
        message = ""
    except ColumnMapError as exc:
        message = str(exc)
    second = Check("K7b", f"the importer refuses the file without the mapped column {gone!r}, naming it",
                   f"refused: {message}" if message else "accepted", "refused, the message names the column",
                   verdict(repr(gone) in message), {"message": message})
    return [first, second]


__all__ = ["ALL_SHIFTS_SEED", "CALIBRATION_SHARE", "Check", "Diff", "FIX_SHARE", "KERNEL_WORDS", "MOCK_COLUMN_MAP",
           "NOT_RUN", "NULL_P", "NULL_RUNS", "NULL_SHARE", "PLANTED_P", "TOLERANCE", "calibrate", "compare",
           "fix_trials", "k1", "k2", "k3_null", "k3_planted", "k4", "k4_all", "k4_matches_repo", "k5_imports", "kd",
           "k5_lint", "k5_report_only", "k5_words", "k6", "k7", "mock_launch_monitor", "null_runs", "odd_rows",
           "odd_table", "planted", "true_gain", "verdict"]
