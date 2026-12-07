"""The gate: the fixed rule that decides which instruments carry real information about the ball. Owner: aryan.

Stage 1 (Gate.evaluate, discovery day only), in this order for every logged proposal:
  1. the same code as an earlier proposal: refused, nothing spent;
  2. the code is run in the sandbox; a refusal, crash, time-out, more than 20% missing values or no variation
     inside the blocks: failed, nothing spent;
  3. |correlation| above 0.98 with one of the nine features or with an earlier proposal, or the nine features
     together explaining all but 4% of it: refused as a duplicate, nothing spent;
  4. otherwise it is test number t of the stream: the two-sided within-block shuffle p value of the partial
     statistic (stats.py) is compared with LORD++'s level for test t. At or below: screened in.
Stage 2 (confirm, confirmation day only, after the freeze): every screened-in instrument is run on the new day,
its p value is one-sided in the direction stage 1 saw, and Holm at 0.05 over all survivors decides.

What the proposer hears is one word (screened_in, screened_out, refused_duplicate, failed) and, for a refusal
or failure, the reason. No p value, statistic, level or direction ever leaves the gate except into the
registry file. The Gate is the only object that holds a day's outcomes next to an evaluator, and its
evaluator accepts nothing but a ticket from Registry.propose.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol, Sequence

import numpy as np

from discovery import stats
from discovery.day import Day, Outcomes
from discovery.errors import DataError, DiscoveryError, RegistryError
from discovery.registry import Registry, Ticket
from discovery.sandbox import RunResult

STATUSES = ("screened_in", "screened_out", "refused_duplicate", "failed")
MIN_ROWS = 30
COURT_MIN_HITS = 100    # usable hits a day for a court verdict; fixed before any court session exists


class Runner(Protocol):
    def run(self, code: str, day: Day) -> RunResult: ...


@dataclass(frozen=True)
class GateParams:
    """The gate's settings. They are written into the registry's first record and never change after it."""
    discovery_session: str
    q: float = 0.10                  # online false-discovery level of stage 1
    w0: float = 0.05                 # LORD++ starting wealth
    horizon: int = 20                # proposals planned: LORD++ treats the first `horizon` tests alike
    gamma_exponent: float = 1.6      # how fast the level falls for tests beyond the horizon
    shuffles: int = 200              # per half of the blocks: (shuffles + 1) ** 2 cells per p value
    duplicate_r: float = 0.98
    max_missing_share: float = 0.20
    alpha_confirm: float = 0.05      # Holm, stage 2
    seed: int = 20261205             # salt of the shuffle streams

    @classmethod
    def from_registry(cls, registry: Registry) -> "GateParams":
        return cls(**{k: v for k, v in registry.params.items() if k in cls.__dataclass_fields__})

    def as_params(self, label: str) -> dict[str, Any]:
        return {**asdict(self), "label": label, "statistic": "within-block partial correlation with the "
                "out-of-fold ridge residual; product-set within-block shuffle; LORD++; Holm"}


@dataclass(frozen=True)
class Verdict:
    """What the proposer is told. `status` is the only part that can depend on an outcome."""
    proposal: int
    status: str
    reason: str = ""

    def public(self) -> dict[str, Any]:
        return {"proposal": self.proposal, "status": self.status, "reason": self.reason}


def _rng(seed: int, stage: int, code_hash: str) -> np.random.Generator:
    """Each test gets its own shuffle stream, fixed by the registry's salt, the stage and the code."""
    return np.random.default_rng([int(seed), int(stage), int(code_hash[:15], 16)])


def _listed(values: np.ndarray) -> list[float | None]:
    return [None if not np.isfinite(v) else float(v) for v in values]


class _DayTest:
    """One day's fixed part of the test, per outcome, built on first use. Holds the outcomes."""

    def __init__(self, day: Day, outcomes: Outcomes) -> None:
        if len(outcomes.values) != day.n:
            raise DataError("the outcomes do not have one row per hit of the day")
        self.day = day
        self._outcomes = outcomes
        self.block, self.block_names = stats.block_numbers(day.blocks)
        self._parts: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._designs: dict[tuple[str, bool], stats.Design] = {}

    def _part(self, outcome: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(rows with this outcome, their block numbers, the out-of-fold residual on those rows)."""
        if outcome not in self._parts:
            y = self._outcomes.column(outcome)
            rows = np.flatnonzero(np.isfinite(y) & np.isfinite(self.day.features).all(axis=1))
            block, names = stats.block_numbers([self.day.blocks[i] for i in rows])
            if len(rows) < MIN_ROWS or len(names) < 2:
                raise DataError(f"{self.day.session} has {len(rows)} usable hits with {outcome} in {len(names)} "
                                f"blocks: the gate needs at least {MIN_ROWS} hits in two or more blocks")
            self._parts[outcome] = (rows, block, stats.out_of_fold_residual(self.day.features[rows], y[rows], block))
        return self._parts[outcome]

    def design(self, outcome: str, trend: bool = False) -> tuple[np.ndarray, stats.Design]:
        """(rows with this outcome, the design on those rows)."""
        rows, block, resid = self._part(outcome)
        if (outcome, trend) not in self._designs:
            self._designs[(outcome, trend)] = stats.make_design(self.day.features[rows], resid, block, trend=trend)
        return rows, self._designs[(outcome, trend)]

    def rmse(self, outcome: str, extra: np.ndarray | None) -> float:
        rows, block, _ = self._part(outcome)
        return stats.held_out_rmse(self.day.features[rows], self._outcomes.column(outcome)[rows], block, extra)


class Gate:
    """Stage 1 on the discovery day. Make one per run; it replays its state from the registry."""

    def __init__(self, registry: Registry, day: Day, outcomes: Outcomes, runner: Runner,
                 drift_check: bool = False, describe: bool = False) -> None:
        self.registry = registry
        self.params = GateParams.from_registry(registry)
        if day.session != self.params.discovery_session:
            raise DataError(f"this registry was opened for the discovery day {self.params.discovery_session}, "
                            f"not for {day.session}: stage 1 uses one day only")
        self.day = day
        self.runner = runner
        self.drift_check = drift_check
        self.describe = describe
        self.rule = stats.OnlineRule(q=self.params.q, w0=self.params.w0, horizon=self.params.horizon,
                                     exponent=self.params.gamma_exponent)
        self._test = _DayTest(day, outcomes)
        self.block = self._test.block
        self.n_blocks = len(self._test.block_names)
        self._earlier: list[tuple[int, str, np.ndarray]] = []      # (proposal, name, values with NaN = missing)
        names = {p["proposal"]: p["name"] for p in registry.proposals()}
        for k, ev in sorted(registry.evaluations().items()):
            if ev.get("values") is not None and ev["status"] != "failed":
                self._earlier.append((k, names[k], np.array([np.nan if v is None else v for v in ev["values"]],
                                                            dtype=float)))

    # ---- the stream's state, read from the registry ---------------------------------------------------
    def _stream(self) -> tuple[int, list[int]]:
        """(tests made so far, the test numbers that were screened in)."""
        tested = [ev for _, ev in sorted(self.registry.evaluations().items()) if ev.get("tested")]
        return len(tested), [ev["test_index"] for ev in tested if ev["status"] == "screened_in"]

    def next_level(self) -> float:
        """The level the next tested proposal will get. Internal: never show it to a proposer."""
        done, rejected = self._stream()
        return self.rule.level(done + 1, rejected)

    # ---- the one evaluator ----------------------------------------------------------------------------
    def evaluate(self, ticket: Ticket, at: str | None = None) -> Verdict:
        """Stage 1 for one logged proposal. Raises NotLoggedError for anything that is not in the registry."""
        proposal = self.registry.logged(ticket)
        if self.registry.frozen:
            raise RegistryError("the registry is frozen: stage 1 is over")
        if ticket.proposal in self.registry.evaluations():
            raise RegistryError(f"proposal {ticket.proposal} already has its evaluation")
        result = self._stage_one(proposal)
        self.registry.record_evaluation(ticket, result, at)
        return Verdict(ticket.proposal, result["status"], result["reason"])

    def _stage_one(self, proposal: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"stage": 1, "status": "failed", "reason": "", "tested": False, "values": None,
                               "label": self.day.label, "report_only": True}
        for other in self.registry.proposals():
            if other["proposal"] < proposal["proposal"] and other["code_hash"] == proposal["code_hash"]:
                return {**out, "status": "refused_duplicate",
                        "reason": f"the same code as proposal {other['proposal']} ({other['name']})"}
        run = self.runner.run(proposal["code"], self.day)
        if not run.ok:
            return {**out, "reason": run.error}
        raw = np.asarray(run.values, float)
        out.update(values=_listed(raw), n_hits=int(len(raw)), swing_errors=int(run.swing_errors),
                   first_error=run.first_error)
        filled, missing = stats.impute_block_median(raw, self.block)
        out["n_missing"] = missing
        if missing > self.params.max_missing_share * len(raw):
            why = f" (first error: {run.first_error})" if run.first_error else ""
            return {**out, "reason": f"{missing} of {len(raw)} hits gave no value{why}; more than "
                                     f"{self.params.max_missing_share:.0%} missing cannot be tested"}
        centred = stats.centre_within(filled, self.block, self.n_blocks)
        ssw = float(centred @ centred)
        if ssw <= 1e-18 * max(float(filled @ filled), 1e-300) or ssw <= 1e-300:
            return {**out, "reason": "it does not vary inside the blocks, so the within-block test has nothing "
                                     "to work with (a number that only tells blocks apart cannot pass)"}
        earlier = list(self._earlier)                 # compare with what came before, then join the list
        self._earlier.append((proposal["proposal"], proposal["name"], raw))
        limit = self.params.duplicate_r                # all three checks use only hits where it has a value
        k, r = stats.strongest_match(raw, self.day.features, self.block, self.n_blocks)
        if r > limit:
            return {**out, "status": "refused_duplicate",
                    "reason": f"|correlation| above {limit} with the existing feature {self.day.feature_names[k]}"}
        if stats.share_left(raw, self.day.features, self.block, self.n_blocks) < 1.0 - limit ** 2:
            return {**out, "status": "refused_duplicate", "reason": "the nine existing features together already "
                    f"explain it (multiple correlation above {limit} inside the blocks)"}
        if earlier:
            k, r = stats.strongest_match(raw, np.column_stack([v for _, _, v in earlier]), self.block,
                                         self.n_blocks)
            if r > limit:
                return {**out, "status": "refused_duplicate", "reason": f"|correlation| above {limit} with "
                        f"proposal {earlier[k][0]} ({earlier[k][1]})"}
        try:
            rows, design = self._test.design(proposal["outcome"])
        except DiscoveryError as exc:
            return {**out, "reason": str(exc)}
        done, rejected = self._stream()
        t = done + 1
        level = self.rule.level(t, rejected)
        z, _ = stats.impute_block_median(raw[rows], design.block)
        shuffle = stats.shuffle_p(design, z, self.params.shuffles, _rng(self.params.seed, 1, proposal["code_hash"]))
        out.update(tested=True, test_index=t, level=level, p_value=shuffle.p, statistic=shuffle.statistic,
                   direction=1 if shuffle.statistic >= 0 else -1, cells=shuffle.cells, n_rows=int(len(rows)),
                   status="screened_in" if shuffle.p <= level else "screened_out")
        if self.drift_check:
            _, drift = self._test.design(proposal["outcome"], trend=True)
            out["p_value_drift_removed"] = stats.shuffle_p(
                drift, z, self.params.shuffles, _rng(self.params.seed, 3, proposal["code_hash"])).p
        if self.describe:
            out["rmse_without"] = self._test.rmse(proposal["outcome"], None)
            out["rmse_with"] = self._test.rmse(proposal["outcome"], z)
        return out


def usable_hits(records: Sequence[dict[str, Any]],
                results: Sequence[dict[str, Any]] | None) -> tuple[int, int | None]:
    """The usable hits a day is judged on against COURT_MIN_HITS. One rule, used by confirm and validate alike.

    Discovery day: the fewest rows any stage-1 survivor was tested on (with no survivor, the fewest any tested
    proposal was tested on; 0 when nothing was tested). Confirmation day: the fewest rows any survivor was
    tested on in `results`, where a survivor with no count (it failed, too many hits gave no value, too few rows)
    counts as 0. None when nothing was screened in, so the confirmation day was never read.
    """
    tested = [r for r in records if r.get("kind") == "evaluation" and r.get("tested")]
    pool = [r for r in tested if r.get("status") == "screened_in"] or tested
    day1 = min((int(r.get("n_rows") or 0) for r in pool), default=0)
    day2 = min((int(r.get("n_rows") or 0) for r in results), default=0) if results else None
    return day1, day2


def court_verdict(day1: int, day2: int | None, any_admitted: bool) -> str:
    """NOT RUN when a day had fewer than COURT_MIN_HITS usable hits, else admitted or not admitted."""
    if day1 < COURT_MIN_HITS or (day2 is not None and day2 < COURT_MIN_HITS):
        return "NOT RUN"
    return "admitted" if any_admitted else "not admitted"


def confirm(registry: Registry, day: Day, outcomes: Outcomes, runner: Runner, drift_check: bool = False,
            at: str | None = None) -> dict[str, Any]:
    """Stage 2: confirm the stage-1 survivors on a day stage 1 never touched, and write the one confirmation.

    The registry must be frozen first. Same statistic, one-sided in the direction stage 1 saw, Holm at
    alpha_confirm over every survivor (one that cannot be run on the new day counts with p = 1).
    """
    if not registry.frozen:
        raise RegistryError("freeze the registry and write down its hash before the confirmation day is read")
    if registry.confirmation is not None:
        raise RegistryError("this registry already has its confirmation: a study is confirmed once")
    params = GateParams.from_registry(registry)
    if day.session == params.discovery_session:
        raise DataError(f"{day.session} is the discovery day: stage 2 needs a day stage 1 never touched")
    survivors = registry.survivors()
    test = _DayTest(day, outcomes) if survivors else None
    results: list[dict[str, Any]] = []
    for s in survivors:
        direction = int(s["evaluation"]["direction"])
        row: dict[str, Any] = {"proposal": s["proposal"], "name": s["name"], "outcome": s["outcome"],
                               "direction": direction, "p_value": 1.0, "statistic": None, "reason": ""}
        run = runner.run(s["code"], day)
        assert test is not None
        if not run.ok:
            row["reason"] = run.error
        else:
            raw = np.asarray(run.values, float)
            try:
                rows, design = test.design(s["outcome"])
                z, missing = stats.impute_block_median(raw[rows], design.block)
                ssw, left = stats.within_block_parts(design, z)
                if missing > params.max_missing_share * len(rows):
                    row["reason"] = f"{missing} of {len(rows)} hits gave no value on the confirmation day"
                elif left <= 1e-12 * max(ssw, 1e-300):
                    row["reason"] = "it does not vary inside the blocks on the confirmation day"
                else:
                    shuffle = stats.shuffle_p(design, z, params.shuffles, _rng(params.seed, 2, s["code_hash"]),
                                              side=direction)
                    row.update(p_value=shuffle.p, statistic=shuffle.statistic, cells=shuffle.cells,
                               n_rows=int(len(rows)), n_missing=missing)
                    if drift_check:
                        _, drift = test.design(s["outcome"], trend=True)
                        row["p_value_drift_removed"] = stats.shuffle_p(
                            drift, z, params.shuffles, _rng(params.seed, 4, s["code_hash"]), side=direction).p
            except DiscoveryError as exc:
                row["reason"] = str(exc)
        results.append(row)
    admitted, bars = stats.holm([r["p_value"] for r in results], params.alpha_confirm)
    for row, ok, bar in zip(results, admitted, bars):
        row.update(admitted=bool(ok), holm_bar=bar)
    day1, day2 = usable_hits(registry.records, results)
    verdict = court_verdict(day1, day2, any(r["admitted"] for r in results))
    for row in results:
        row["verdict"] = "NOT RUN" if verdict == "NOT RUN" else ("admitted" if row["admitted"] else "not admitted")
    payload = {"stage": 2, "session": day.session, "results": results, "label": day.label, "report_only": True,
               "n_hits": int(day.n), "verdict": verdict,
               "usable_hits": {"discovery": day1, "confirmation": day2, "minimum": COURT_MIN_HITS},
               "admitted": [r["proposal"] for r in results if r["admitted"]], "alpha": params.alpha_confirm}
    registry.record_confirmation(payload, at)
    return payload


def close_without_survivors(registry: Registry, session: str, at: str | None = None) -> dict[str, Any]:
    """Stage 2 when stage 1 let nothing through: record that nothing is admitted, without reading the
    confirmation day at all."""
    if not registry.frozen:
        raise RegistryError("freeze the registry and write down its hash before the confirmation day is read")
    if registry.survivors():
        raise RegistryError("stage 1 has survivors: they must be confirmed on the confirmation day")
    day1, _ = usable_hits(registry.records, None)
    payload = {"stage": 2, "session": session, "results": [], "admitted": [], "report_only": True,
               "verdict": court_verdict(day1, None, False),
               "usable_hits": {"discovery": day1, "confirmation": None, "minimum": COURT_MIN_HITS},
               "label": str(registry.params.get("label", "")),
               "alpha": GateParams.from_registry(registry).alpha_confirm,
               "note": "stage 1 screened nothing in, so the confirmation day was not read"}
    registry.record_confirmation(payload, at)
    return payload
