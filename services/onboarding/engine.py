"""The repo's own gate, fix chooser and held-out error, run for one set of blocks played so far. Owner: aryan.

Setup holds what stays fixed: the training day's usable rows (every block a card), the held-out day, its
fault trials, the label, and the chooser's skeleton folder (real sessions only). Engine.step(blocks) trains on
those blocks' clean drives and returns a Step:

- the gate: model/evaluate.py evaluate (train on the blocks, test on the held-out day, shuffle test) and
  model/store.py. On MEASURED rows the verdict is store.decide itself. decide refuses rows labelled MOCK by
  design, so on MOCK rows the verdict is store.verdicts (each wall outcome beats predict-the-average with
  shuffle p < ALPHA), with no held-out row among the training rows: decide's own rule after its label check.
  Gate.route says which;
- the held-out error of the GP and of predict-the-average on every held-out row (for M3);
- the fix chooser: model/fix.py search on a model fitted by model/store.py build, once per held-out trial, and
  whether coach/trial_design.py counts its fix as right (a decline is wrong).

Steps are cached by the set of blocks, so policies that have played the same blocks share one fit. Nothing
here re-implements the gate or the chooser: both are imported and called.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import HitTable
from model import store
from model.data import FEATURES, Dataset, dataset
from model.evaluate import SHUFFLES, combine, evaluate
from model.fix import search
from model.store import FIX_OUTCOMES
from onboarding.plan import PlanError, Trial, blocks_in_order, needed_right, trials_from, wall_target

OUTCOMES: tuple[str, ...] = FIX_OUTCOMES  # wall height and wall sideways: what the gate and the chooser read
MODELS = ("average", "gp")
GATE_DECIDE = "model.store.decide"
GATE_VERDICTS = "model.store.verdicts (decide refuses rows labelled MOCK by design)"
CHOOSER = "model.fix.search"
_BUILT = datetime(2026, 12, 5, tzinfo=timezone.utc)  # a fixed build stamp: outputs never depend on the clock


@dataclass
class Setup:
    """What every step shares: the training day (cards), the held-out day and its trials."""

    train: Dataset  # all nine features, wall outcomes; groups are block names in hit order
    test: Dataset
    test_table: HitTable  # the held-out day's geometry (target) and rows, for the chooser
    trials: list[Trial]
    label: str  # MOCK or MEASURED
    player: str
    sessions: tuple[str, str]  # (training day, held-out day)
    target: tuple[float, float]  # the training day's target: (from the forehand wall, height), m
    sessions_dir: Path | None = None  # the hits' skeleton files, when the chooser should edit them
    shuffles: int = SHUFFLES

    @property
    def blocks(self) -> list[str]:
        return blocks_in_order(self.train.groups)


def make_setup(train_table: HitTable, test_table: HitTable, sessions_dir: Path | None = None,
               shuffles: int = SHUFFLES) -> Setup:
    """The setup for a training day and a held-out day. Both must be real or both made up, and different sessions
    (the gate only opens on swings from another session)."""
    if train_table.session == test_table.session:
        raise PlanError(f"the held-out day must be another session, not {train_table.session} again: the gate only "
                        "counts swings the model never trained on")
    if train_table.mock != test_table.mock:
        raise PlanError("one day is MOCK and the other is real; use two real sessions or two made-up ones")
    train = dataset(train_table, features=FEATURES, outcomes=OUTCOMES)
    test = dataset(test_table, features=FEATURES, outcomes=OUTCOMES)
    if train.label not in ("MOCK", "MEASURED") or train.label != test.label:
        raise PlanError(f"the days are labelled {train.label} and {test.label}; both must be MEASURED or both MOCK")
    return Setup(train=train, test=test, test_table=test_table, trials=trials_from(test.rows), label=train.label,
                 player=train_table.player, sessions=(train_table.session, test_table.session),
                 target=wall_target(train_table.geometry), sessions_dir=sessions_dir, shuffles=int(shuffles))


@dataclass
class Gate:
    """The gate's verdict on one training set, with what it read."""

    passes: bool
    route: str
    why: str  # the gate's own words
    decide_why: str  # what store.decide said (on MOCK rows: why it refused)
    p: dict[str, float | None]
    mae: dict[str, float | None]
    average_mae: dict[str, float | None]
    shuffles: int


def gate_from(evaluation: dict[str, Any], training: Dataset) -> Gate:
    """The repo's gate on a real evaluation: store.decide on MEASURED rows, else store.verdicts as above."""
    summary = store.held_out_summary(evaluation, training)
    ok, decide_why = store.decide(summary)
    each = store.verdicts(summary)
    if summary.get("label") == store.REAL:
        passes, route, why = bool(ok), GATE_DECIDE, decide_why
    else:
        unseen = summary.get("seen_in_training") == 0
        passes = bool(unseen and all(v["passes"] for v in each.values()))
        route = GATE_VERDICTS
        why = "; ".join(v["why"] for v in each.values()) + ("" if unseen else "; held-out rows were trained on")
    outs = summary.get("outcomes", {})
    return Gate(passes=passes, route=route, why=why, decide_why=decide_why,
                p={c: (outs.get(c) or {}).get("p") for c in OUTCOMES},
                mae={c: (outs.get(c) or {}).get("mae") for c in OUTCOMES},
                average_mae={c: (outs.get(c) or {}).get("average_mae") for c in OUTCOMES},
                shuffles=int((outs.get(OUTCOMES[0]) or {}).get("shuffles") or 0))


@dataclass
class Step:
    """Everything computed after one set of blocks, under one sensor set."""

    blocks: frozenset[str]
    n: int  # clean drives trained on
    gate: Gate | None
    err: np.ndarray  # (held-out rows, 2) absolute error of the GP: wall height, wall sideways (m)
    avg_err: np.ndarray  # the same for predict-the-average
    picks: list[str | None]  # the chooser's fix per trial (None: declined, or not asked)
    right: np.ndarray  # (trials,) bool
    asked: np.ndarray  # (trials,) bool: which trials the chooser was run on
    methods: set[str] = field(default_factory=set)
    model: Any = field(default=None, repr=False)  # model/store.py build's StoredModel, made when first asked
    evaluation: Any = field(default=None, repr=False)  # the fit's evaluation, kept until the model is built

    def direction(self, n_trials: int) -> bool | None:
        """True when the right share reaches the bar, False when it can't, None when not decided yet."""
        need = needed_right(n_trials)
        right = int(self.right[self.asked].sum())
        wrong = int(self.asked.sum()) - right
        if right >= need:
            return True
        if wrong > n_trials - need:
            return False
        return None


class Engine:
    """Gate, chooser and held-out error for any set of training blocks, under one sensor set, cached."""

    def __init__(self, setup: Setup, features: tuple[str, ...] = FEATURES) -> None:
        self.setup = setup
        self.features = tuple(features)
        self.train = setup.train.with_features(self.features)
        self.test = setup.test.with_features(self.features)
        self._steps: dict[frozenset[str], Step] = {}
        self._gates: dict[tuple[frozenset[str], int], bool] = {}
        self.fits = 0  # how many training sets were fitted (for the runtime notes)
        # where the scoring time goes (for O6): the point fits with the gate's shuffle test, M1's gate reruns on
        # resampled held-out days, and the fix chooser (store.build plus model.fix.search per trial)
        self.seconds = {"fit_and_gate": 0.0, "m1_reruns": 0.0, "chooser": 0.0}
        self.calls = {"fit_and_gate": 0, "m1_reruns": 0, "chooser": 0}

    def _spent(self, part: str, t0: float) -> None:
        self.seconds[part] += time.perf_counter() - t0
        self.calls[part] += 1

    def rows_for(self, blocks: Any) -> np.ndarray:
        wanted = set(blocks)
        unknown = wanted - set(self.setup.blocks)
        if unknown:
            raise PlanError(f"blocks {sorted(unknown)} are not in the training day ({', '.join(self.setup.blocks)})")
        return np.flatnonzero(np.isin(self.train.groups, list(wanted)))

    def _fit(self, blocks: frozenset[str], shuffles: int) -> tuple[Dataset, dict[str, Any]]:
        t0 = time.perf_counter()
        tr = self.train.take(self.rows_for(blocks))
        both, split = combine(tr, self.test)
        self.fits += 1
        ev = evaluate(both, split, shuffles=shuffles, models=MODELS, do_ablation=False)
        self._spent("fit_and_gate", t0)
        return tr, ev

    def step(self, blocks: Any, gate: bool = True, trials: str = "all") -> Step:
        """The step for these blocks. gate: run the shuffle test and the gate. trials: "all" asks the chooser on
        every trial, "decide" stops once the bar is surely met or surely missed, "none" skips the chooser."""
        key = frozenset(blocks)
        st = self._steps.get(key)
        if st is None or (gate and st.gate is None):
            tr, ev = self._fit(key, self.setup.shuffles if gate else 0)
            n_tr = tr.n
            gp, avg = ev["_preds"]["gp"]["mean"][n_tr:], ev["_preds"]["average"]["mean"][n_tr:]
            y = self.test.Y
            g = gate_from(ev, tr) if gate else None
            if st is None:
                n_trials = len(self.setup.trials)
                st = Step(blocks=key, n=n_tr, gate=g, err=np.abs(y - gp), avg_err=np.abs(y - avg),
                          picks=[None] * n_trials, right=np.zeros(n_trials, bool), asked=np.zeros(n_trials, bool),
                          evaluation=ev)
                self._steps[key] = st
            else:
                st.gate = g
                if st.model is None:
                    st.evaluation = ev
        if trials != "none":
            self._ask(st, trials)
        return st

    def _ask(self, st: Step, mode: str) -> None:
        trials = self.setup.trials
        if not trials:
            return
        for i in _round_robin(trials):
            if st.asked[i]:
                continue
            if mode == "decide" and st.direction(len(trials)) is not None:
                return
            t0 = time.perf_counter()
            if st.model is None:
                tr = self.train.take(self.rows_for(st.blocks))
                st.model = store.build(tr, st.evaluation, self.setup.player, clock=lambda: _BUILT)
                st.evaluation = None
            res = search(st.model, self.setup.test_table, trials[i].rows, sessions_dir=self.setup.sessions_dir)
            self._spent("chooser", t0)
            best = res.get("best")
            pick = None if best is None else str(best["fix"])
            st.picks[i], st.right[i], st.asked[i] = pick, trials[i].right(pick), True
            if best is not None:
                st.methods.add(str(best.get("method")))

    def gate_on(self, blocks: Any, test_rows: np.ndarray, draw: int) -> bool:
        """The gate on these blocks against a resampled held-out day (rows of self.test), for M1's interval."""
        key = (frozenset(blocks), int(draw))
        if key not in self._gates:
            t0 = time.perf_counter()
            tr = self.train.take(self.rows_for(blocks))
            both, split = combine(tr, self.test.take(test_rows))
            self.fits += 1
            ev = evaluate(both, split, shuffles=self.setup.shuffles, models=MODELS, do_ablation=False)
            self._gates[key] = gate_from(ev, tr).passes
            self._spent("m1_reruns", t0)
        return self._gates[key]


def _round_robin(trials: list[Trial]) -> list[int]:
    """Trial indices taking one trial of each fault in turn, so an early stop has seen every fault."""
    by: dict[str, list[int]] = {}
    for i, t in enumerate(trials):
        by.setdefault(t.condition, []).append(i)
    out: list[int] = []
    queues = list(by.values())
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    return out


__all__ = ["CHOOSER", "Engine", "GATE_DECIDE", "GATE_VERDICTS", "Gate", "MODELS", "OUTCOMES", "Setup", "Step",
           "gate_from", "make_setup"]
