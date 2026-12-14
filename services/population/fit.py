"""Fit the population model on real players and run the whole pipeline on them. Owner: aryan.

    python -m population.fit --players p1:SESSION[,SESSION] p2:SESSION ... [--json [PATH]]

For each player: their rows through coach.hits.load_table (so a reference player's REF blocks are theirs and
never player1's), their usable hits as arrays (model.data.dataset), their body metrics (body.py) from their
clean hits' swing files and session.yaml. Then, for wall height and wall sideways: leave one player out and
the four learning curves (curves.py), "the prior is worth N hits", and, when every player has the fault
blocks, the study's R (study.py). With fewer than MIN_PLAYERS_FOR_CLAIM usable players (every fault block)
nothing here is a claim: the run proves the pipeline works end to end, prints NOT RUN with "N usable of M
loaded" players and exits 3, and keeps its numbers in the JSON under "not_a_result". Model outputs for real
hits are PREDICTED; inputs built by model.synthetic are MOCK. Everything is report only.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from model.data import FEATURES
from model.store import FIX_OUTCOMES
from population import body, curves, study
from population import io as pio

MIN_PLAYERS_FOR_CLAIM = 6  # the smallest study size in the power table
GRID: tuple[int, ...] = (0, 3, 5, 10, 20, 40, 80, 120)
TEST_SHARE = 0.25
SEED = 20261207
FAULT_KINDS = ("normal", "late", "early", "open", "closed")
FIX_CHOOSER = "fixdir.choose, the feature-space stand-in for model.fix.search (pre-registered: the power table used it)"


class FitError(ValueError):
    """The pipeline can't run on these players; the message says what to change."""


@dataclass
class Input:
    """One player as the pipeline takes them."""

    name: str
    X: np.ndarray  # (n, features)
    Y: np.ndarray  # (n, 2) FIX_OUTCOMES
    blocks: list[str]
    metrics: body.BodyMetrics
    mock: bool
    tables: list[Any] = field(default_factory=list)  # the player's hit tables (empty for made-up inputs)


@dataclass
class Result:
    players: list[str]
    hits: dict[str, int]
    label: str  # PREDICTED for real players, MOCK when any input is MOCK
    inputs_label: str  # MEASURED or MOCK
    curves: dict[str, curves.Curves]
    worth: dict[str, curves.Worth]
    folds: dict[str, list[dict[str, Any]]]
    study: dict[str, Any] | None
    claim: str  # "no claim" or the rule's decision
    status: str  # "NOT RUN" below MIN_PLAYERS_FOR_CLAIM, else the decision
    notes: list[str] = field(default_factory=list)


def kind_of(block: Any) -> str | None:
    """The study's kind of a block name: normal..., late, early, open, closed, else None."""
    b = str(block).strip().lower()
    for kind in FAULT_KINDS:
        if b == kind or b.startswith(kind + "-") or b.startswith(kind + " ") or (kind == "normal" and
                                                                                   b.startswith("normal")):
            return kind
    return None


def usable_of(players: list[Input]) -> list[Input]:
    """The players who can enter R: every fault block (normal, late, early, open, closed), five hits in each
    fault and at least one normal hit."""
    return [p for p in players if all(sum(kind_of(b) == k for b in p.blocks) >= (5 if k != "normal" else 1)
                                      for k in FAULT_KINDS)]


def study_estimate(players: list[Input], rng: np.random.Generator) -> dict[str, Any]:
    """The study's R on real players, every player held out in turn (study.py, steps 1 to 5)."""
    usable = usable_of(players)
    if len(usable) < 3:
        return {"usable_players": len(usable), "of": len(players), "usable": [p.name for p in usable],
                "hits_used": int(sum(len(p.Y) for p in usable)), "why": "fewer than three players have every "
                "fault block (normal, late, early, open, closed) with five hits each"}
    sums = study.sums_of([(p.X, p.Y) for p in usable])
    prior = study.fold_priors(sums)
    pools = [len(p.Y) - 2 * study.fixdir.BASELINE_BALLS for p in usable]
    grid = study.grid_for(min(pools))
    acc_w, acc_o = [], []
    for i, p in enumerate(usable):
        kinds = [kind_of(b) for b in p.blocks]
        code = {k: j for j, k in enumerate(FAULT_KINDS)}
        block = np.array([code.get(k, len(FAULT_KINDS)) for k in kinds])
        codes = {k: (code[k],) for k in FAULT_KINDS}
        pr = study.Prior(**{f: (np.asarray(getattr(prior, f))[i] if f in study.PRIOR_ARRAYS else getattr(prior, f))
                            for f in prior.__dataclass_fields__})
        w, o = study.accuracy_curves(p.X, p.Y, block, codes, pr, grid, rng, features=FEATURES)
        acc_w.append(w)
        acc_o.append(o)
    est = study.estimate(np.array(acc_w), np.array(acc_o), grid, rng)
    return {"usable_players": len(usable), "of": len(players), "usable": [p.name for p in usable],
            "hits_used": int(sum(len(p.Y) for p in usable)), "fold_fits": 2 * len(usable),
            "fold_max_decrease": prior.max_decrease, "fold_steps": prior.steps, "unconverged": prior.unconverged,
            "r": float(est.r), "lo": float(est.lo),
            "hi": float(est.hi), "n_with": float(est.n_with), "n_without": float(est.n_without),
            "decision": study.words(est.decision), "grid": list(grid), "curve_with": est.curve_with.tolist(),
            "curve_without": est.curve_without.tolist()}


def run(players: list[Input], seed: int = SEED, grid: tuple[int, ...] = GRID) -> Result:
    """The whole pipeline on these players."""
    if len(players) < 2:
        raise FitError(f"the pipeline needs at least two players, got {len(players)}")
    names = [p.name for p in players]
    if len(set(names)) != len(names):
        raise FitError("two players have the same name")
    rng = np.random.default_rng(seed)
    mock = any(p.mock for p in players)
    cvs, worths, folds, notes = {}, {}, {}, []
    for o, outcome in enumerate(FIX_OUTCOMES):
        plist = [curves.Player(p.name, p.X, p.Y[:, o], p.metrics.vector(), "MOCK" if p.mock else "MEASURED")
                 for p in players]
        cv, fo = curves.lopo_players(plist, grid, TEST_SHARE, rng)
        cvs[outcome], folds[outcome] = cv, fo
        worths[outcome] = curves.worth(cv, rng)
        notes.extend(n for n in cv.notes if n not in notes)
    P = len(players)
    use = usable_of(players)
    est = study_estimate(players, rng) if P >= 3 else {
        "usable_players": len(use), "of": P, "usable": [p.name for p in use],
        "hits_used": int(sum(len(p.Y) for p in use)), "why": "R needs at least three players"}
    usable = int(est.get("usable_players", 0))
    # the claim gate counts the players who entered R, not the players loaded
    if P >= MIN_PLAYERS_FOR_CLAIM and usable >= MIN_PLAYERS_FOR_CLAIM and "decision" in est:
        claim = status = est["decision"]
    else:
        status = "NOT RUN"
        if P == 2:
            claim = "two players: no claim"
        elif P < MIN_PLAYERS_FOR_CLAIM:
            claim = f"{P} players: no claim"
        else:
            claim = f"{usable} of {P} loaded players usable (every fault block): no claim"
        if "decision" in est:  # nothing may quote a decision from a NOT RUN
            est = {**{k: v for k, v in est.items() if k != "decision"}, "rule_output_not_a_decision": est["decision"]}
    return Result(players=names, hits={p.name: int(len(p.Y)) for p in players},
                  label="MOCK" if mock else "PREDICTED", inputs_label="MOCK" if mock else "MEASURED",
                  curves=cvs, worth=worths, folds=folds, study=est, claim=claim, status=status, notes=notes)


def load(spec: dict[str, list[str]], sessions_dir: Path | None = None, raw_dir: Path | None = None) -> list[Input]:
    """Read each named player's sessions (io.py) into the pipeline's inputs. The folders default to the repo's
    data/processed/sessions and data/raw/sessions (tests point them at tmp_path)."""
    out = []
    for player, names in spec.items():
        tables = [pio.session_table(s, player=player, sessions_dir=sessions_dir) for s in names]
        data = pio.player_data(player, tables)
        swings: list[dict[str, Any]] = []
        info: dict[str, Any] = {}
        for t in tables:
            clean = [str(r["hit_id"]) for r in t.rows if r.get("clean")]
            swings.extend(pio.swing_files(t.session, clean, sessions_dir=sessions_dir))
            info = {**(pio.session_yaml(t.session, raw_dir=raw_dir) or {}), **info}
        bm = body.body_metrics(player, swings, info)
        out.append(Input(player, data.X, data.Y, [str(r.get("block")) for r in data.rows], bm, data.mock,
                         list(data.tables)))
    return out


def summary_lines(res: Result) -> list[str]:
    """What a person reads. Below the claim minimum no effect size or interval is printed."""
    P = len(res.players)
    s = res.study or {}
    lines = [f"players: {s.get('usable_players', 0)} usable of {P} loaded ({MIN_PLAYERS_FOR_CLAIM} usable needed for a "
             f"claim); hits in R: {s.get('hits_used', 0)}; hits loaded: "
             + ", ".join(f"{k} {v}" for k, v in res.hits.items()) + f"; inputs {res.inputs_label}"]
    for outcome, cv in res.curves.items():
        finite = {a: int(np.isfinite(cv.err[a]).sum()) for a in curves.ARMS}
        lines.append(f"{outcome}: leave-one-player-out ran on {P} folds; finite errors per learner {finite}; "
                     f"EM largest drop {cv.max_decrease:.1e}")
    if res.status == "NOT RUN":
        lines.append(f"NOT RUN: {res.claim}. The pipeline ran end to end; its numbers are in the JSON under "
                     "not_a_result and are not printed here.")
    else:
        lines.append(f"study R {s['r']:.2f} (80% {s['lo']:.2f} to {s['hi']:.2f}) on {s['usable_players']} usable of "
                     f"{s['of']} loaded players, {res.label}, fix chooser: {FIX_CHOOSER}: {res.claim} "
                     f"({study.rule_text()})")
        for outcome, w in res.worth.items():
            lines.append(f"{outcome}: the prior is worth {w.text()} ({w.how}), {res.label}")
    lines.extend(f"note: {n}" for n in res.notes)
    return [w for line in lines for w in textwrap.wrap(line, 118, subsequent_indent="  ")]


def _column_means(a: np.ndarray) -> list[float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=0).tolist()


def to_json(res: Result) -> dict[str, Any]:
    numbers = {"curves": {o: {"grid": list(cv.grid), "median": {a: cv.median(a).tolist() for a in curves.ARMS},
                              "coverage_80": _column_means(cv.coverage)}
                          for o, cv in res.curves.items()},
               "worth": {o: w.__dict__ for o, w in res.worth.items()}, "study": res.study}
    key = "not_a_result" if res.status == "NOT RUN" else "result"
    return {"label": res.label, "inputs_label": res.inputs_label, "report_only": True, "players": res.players,
            "hits": res.hits, "min_players_for_claim": MIN_PLAYERS_FOR_CLAIM, "status": res.status,
            "usable_players": (res.study or {}).get("usable_players", 0), "fix_chooser": FIX_CHOOSER,
            "claim": res.claim, "folds": res.folds, key: numbers, "notes": res.notes}


def exit_code(status: str) -> int:
    """GO 0, NO-GO 1, NOT RUN 3, inconclusive 4."""
    return {study.GO: 0, study.NO_GO: 1, study.INCONCLUSIVE: 4}.get(status, 3)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fit the population model on real players (report only).")
    ap.add_argument("--players", nargs="+", required=True, metavar="PLAYER:SESSION[,SESSION]")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help=f"write the result here (default folder {pio.DEFAULT_OUT})")
    args = ap.parse_args(argv)
    started = time.perf_counter()
    try:
        spec = pio.parse_players(args.players)
        players = load(spec)
    except (pio.PopulationIOError, body.BodyError) as exc:
        print(f"population fit: NOT RUN: {exc}. 0 of {MIN_PLAYERS_FOR_CLAIM} players compared.")
        return 3
    if len(players) < 2:
        hits = sum(len(p.Y) for p in players)
        print(f"population fit: NOT RUN: {len(players)} of {MIN_PLAYERS_FOR_CLAIM} players needed for a claim "
              f"({hits} hits): one player, no population to learn from, no claim.")
        return 3
    try:
        res = run(players)
    except (FitError, curves.CurvesError, study.StudyError, ValueError) as exc:
        print(f"population fit: NOT RUN: the pipeline stopped: {exc}")
        return 3
    print(f"population fit: report only; {res.label}")
    for line in summary_lines(res):
        print(line)
    code = exit_code(res.status)
    print(f"population fit: {res.status} in {time.perf_counter() - started:.0f} s; exit {code}")
    if args.json is not None:
        path = pio.write_report(to_json(res), pio.DEFAULT_OUT / "fit.json" if args.json == "" else args.json)
        print(f"wrote {path}")
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
