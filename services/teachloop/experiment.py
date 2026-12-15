"""The "coach the teacher" protocol in simulation: demos, coaching or practice, more demos, robots. Owner: aryan.

For each seed (one simulated study) and each arm (practice, kcl, ghost), people_per_arm fresh MOCK people each:

    1. give `demos` demonstrations (block 1); a robot is trained on them and tested on the held-out starts
    2. hear their arm's coaching: nothing, the fixed five-cue list, or Ghost's one cue (with its forecast sealed
       as a teaching episode before block 2 starts)
    3. give `demos` more (block 2); a second robot is trained on block 2 alone and tested on the same starts
    4. gain = robot success after minus before, in points (0..100)

Verdict (the pre-registered bar): diff = mean gain(ghost) - mean gain(practice).
    PASS when diff >= 10 points, KILL when diff <= 0, otherwise UNCLEAR (the grey zone in between).
People practise in sub-blocks of 10 demos, so practice accrues during a block. Random streams are keyed by
(seed, arm, person, block, sub-block), so the same keys give the same people and the same noise.
Every number here is MOCK: these are simulated people, not measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from teachloop import coach as coaches
from teachloop.demonstrators import Demos, Person, block, concat, draw_person, give_cue
from teachloop.episode import Forecast, Instruction, Log, Measured, result_entry, seal_entry
from teachloop.learner import eval_starts, success_rate, train
from teachloop.params import Params, as_report

MOCK = "MOCK"
ASSUMED_LABEL = "ASSUMED"
PASS_BAR = 10.0  # points: coached gain must beat practice-only gain by at least this
KILL_BAR = 0.0  # points: no gain from coaching at all
SUB_BLOCK = 10
ARMS = ("practice", "kcl", "ghost")
TASK_NAME = "planar-push-v1"
CLOCK_START = datetime(2027, 3, 1, 9, 0, tzinfo=timezone.utc)


def verdict(diff: float) -> str:
    if diff >= PASS_BAR:
        return "PASS"
    if diff <= KILL_BAR:
        return "KILL"
    return "UNCLEAR"


@dataclass
class Clock:
    """A pretend clock (one minute per tick) so the same seed writes the same episode file."""

    now: datetime = CLOCK_START

    def tick(self) -> str:
        self.now = self.now + timedelta(minutes=1)
        return self.now.isoformat()


@dataclass
class PersonResult:
    pid: str
    arm: str
    habits_before: dict[str, float]
    habits_after: dict[str, float]
    success_before: float  # robot success, points
    success_after: float
    cues: list[str] = field(default_factory=list)
    forecast: float | None = None
    interval: tuple[float, float] | None = None
    switched: bool = False

    @property
    def gain(self) -> float:
        return self.success_after - self.success_before


def rng_for(*key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(k) for k in key]))


def _block(person: Person, n: int, key: tuple[int, ...], params: Params) -> tuple[Demos, Person]:
    """n demos (one random stream per key), practising after each sub-block of SUB_BLOCK."""
    return block(person, n, rng_for(*key), params, sub_block=SUB_BLOCK)


def coached_block(person: Person, arm: str, feats: dict[str, float], key: tuple[int, ...], demos: int,
                  params: Params) -> tuple[Demos, Person, coaches.Plan, list[str], bool]:
    """The arm's coaching, then a block of demos: (demos, person after, the plan, cues given, switched or not).
    Ghost re-measures after probe_demos and switches to its next-ranked cue when the first hardly moved."""
    pop = params.population
    p = coaches.plan(arm, feats, params)
    cue_rng = rng_for(*key, 99)
    cues: list[str] = []
    switched = False
    if arm == "kcl":
        for f in pop.faults:
            person = give_cue(person, f, cue_rng, pop, strength=pop.list_dilution)
        cues = list(pop.faults)
    if arm != "ghost" or p.cue is None:
        d, person = _block(person, demos, key, params)
        return d, person, p, cues, switched
    person = give_cue(person, p.cue, cue_rng, pop)
    cues = [p.cue]
    probe = min(params.coach.probe_demos, demos)
    dp, person = _block(person, probe, (*key, 1), params)
    parts = [dp]
    if demos > probe:
        if coaches.should_switch(p.cue, feats, coaches.measure(dp, params), params):
            nxt = next(k for k, _ in p.ranking if k != p.cue)
            person = give_cue(person, nxt, cue_rng, pop)
            cues.append(nxt)
            switched = True
        dr, person = _block(person, demos - probe, (*key, 2), params)
        parts.append(dr)
    return concat(parts), person, p, cues, switched


def run_person(person: Person, arm: str, key: tuple[int, ...], demos: int, params: Params,
               starts: Any = None, log: Log | None = None, clock: Clock | None = None) -> PersonResult:
    """One person through the protocol. key fixes the random streams (the same key: common random numbers)."""
    if arm not in coaches.COACHES:
        raise ValueError(f"unknown arm {arm!r}: use one of {', '.join(coaches.COACHES)}")
    starts = starts if starts is not None else eval_starts(params)
    clock = clock or Clock()
    habits0 = dict(person.habits)
    d1, person = _block(person, demos, (*key, 1), params)
    s1 = 100.0 * success_rate(train(d1, params), params, starts)
    feats = coaches.measure(d1, params)
    eid = f"{person.pid}-b2"
    seal_hash = None
    if log is not None:  # seal before block 2 is simulated: the plan depends on block 1 alone
        p = coaches.plan(arm, feats, params)
        forecast = None
        if p.forecast is not None and p.interval is not None:
            forecast = Forecast(value=round(p.forecast, 3), unit="robot_success_points_gain",
                                interval=(round(p.interval[0], 3), round(p.interval[1], 3)), label=MOCK,
                                sealed_at=clock.tick())
        instruction = Instruction(id=p.cue, text=p.text or "") if p.cue else None
        seal_hash = log.add(seal_entry(eid, person.pid, TASK_NAME, 2, clock.tick(), instruction, forecast))["hash"]
    d2, person, p, cues, switched = coached_block(person, arm, feats, (*key, 2), demos, params)
    s2 = 100.0 * success_rate(train(d2, params), params, starts)
    res = PersonResult(pid=person.pid, arm=arm, habits_before=habits0, habits_after=dict(person.habits),
                       success_before=s1, success_after=s2, cues=cues, forecast=p.forecast, interval=p.interval,
                       switched=switched)
    if log is not None and seal_hash is not None:
        log.add(result_entry(eid, seal_hash, Measured(value=round(res.gain, 3), unit="robot_success_points_gain",
                                                      label=MOCK, measured_at=clock.tick()),
                             links={"demos": f"sim://{person.pid}/block2"}))
    return res


def path(person: Person, key: tuple[int, ...], cue_at: int | None, blocks: int, demos: int, params: Params,
         starts: Any = None) -> list[float]:
    """Robot success (points) after each of `blocks` blocks, with Ghost coaching before block cue_at (1-based,
    None for practice only). Blocks before cue_at use the same random streams as the practice path."""
    starts = starts if starts is not None else eval_starts(params)
    out = []
    feats: dict[str, float] = {}
    for j in range(1, blocks + 1):
        if cue_at == j:
            d, person, _, _, _ = coached_block(person, "ghost", feats, (*key, j, 7), demos, params)
        else:
            d, person = _block(person, demos, (*key, j) if cue_at is None or j < cue_at else (*key, j, 7), params)
        feats = coaches.measure(d, params)
        out.append(100.0 * success_rate(train(d, params), params, starts))
    return out


def scaled(params: Params, cue_scale: float) -> Params:
    """The same world with the true cue effect (its mean and spread) multiplied by cue_scale; the coach's beliefs
    are left alone."""
    pop = params.population
    return replace(params, population=replace(pop, cue_mean=pop.cue_mean * cue_scale, cue_sd=pop.cue_sd * cue_scale))


def run_study(seed: int, people_per_arm: int, demos: int, params: Params, arms: tuple[str, ...] = ARMS,
              log: Log | None = None) -> dict[str, list[PersonResult]]:
    starts = eval_starts(params)
    clock = Clock()
    out: dict[str, list[PersonResult]] = {}
    for a_idx, arm in enumerate(arms):
        out[arm] = []
        for i in range(people_per_arm):
            key = (seed, ARMS.index(arm) if arm in ARMS else a_idx, i)
            person = draw_person(f"s{seed}-{arm}-p{i}", rng_for(*key, 0), params.population)
            out[arm].append(run_person(person, arm, key, demos, params, starts, log, clock))
    return out


def _person_report(r: PersonResult) -> dict[str, Any]:
    out: dict[str, Any] = {
        "pid": r.pid, "label": MOCK, "habits_before": {**{k: round(v, 3) for k, v in r.habits_before.items()},
                                                       "label": MOCK},
        "habits_after": {**{k: round(v, 3) for k, v in r.habits_after.items()}, "label": MOCK},
        "robot_success_before": round(r.success_before, 1), "robot_success_after": round(r.success_after, 1),
        "gain": round(r.gain, 1), "cues": r.cues, "switched_cue": r.switched,
    }
    if r.forecast is not None and r.interval is not None:
        planted = set(r.habits_before)
        out["forecast"] = {"value": round(r.forecast, 1), "interval": [round(r.interval[0], 1),
                                                                       round(r.interval[1], 1)],
                           **coaches.score_forecast(r.forecast, r.interval, r.gain), "label": MOCK,
                           "first_cue_on_a_real_habit": r.cues[0] in planted}
    return out


def summarise(studies: dict[int, dict[str, list[PersonResult]]], params: Params, demos: int,
              people_per_arm: int, cue_scale: float) -> dict[str, Any]:
    per_seed = []
    for seed, arms in studies.items():
        means = {a: float(np.mean([r.gain for r in rs])) for a, rs in arms.items()}
        entry: dict[str, Any] = {"seed": seed, "label": MOCK,
                                 "arms": {a: {"mean_gain": round(m, 1), "label": MOCK,
                                              "people": [_person_report(r) for r in arms[a]]}
                                          for a, m in means.items()}}
        if "ghost" in means and "practice" in means:
            diff = means["ghost"] - means["practice"]
            entry["ghost_minus_practice"] = round(diff, 1)
            entry["verdict"] = verdict(diff)
        if "kcl" in means and "practice" in means:
            entry["kcl_minus_practice"] = round(means["kcl"] - means["practice"], 1)
        per_seed.append(entry)
    ghost = [r for arms in studies.values() for r in arms.get("ghost", []) if r.forecast is not None]
    fc: dict[str, Any] = {"label": MOCK, "n": len(ghost)}
    if ghost:
        errs = [r.gain - float(r.forecast or 0.0) for r in ghost]
        fc |= {"mean_error": round(float(np.mean(errs)), 1), "mean_abs_error": round(float(np.mean(np.abs(errs))), 1),
               "interval_coverage": round(float(np.mean([r.interval[0] <= r.gain <= r.interval[1]
                                                         for r in ghost if r.interval])), 3),
               "first_cue_on_a_real_habit": round(float(np.mean([r.cues[0] in r.habits_before for r in ghost])), 3),
               "switched": round(float(np.mean([r.switched for r in ghost])), 3)}
    verdicts = [e.get("verdict") for e in per_seed if "verdict" in e]
    return {
        "report_only": True, "label": MOCK, "schema": "teachloop-run-v1",
        "note": "Simulated people and robots. Every number is MOCK; the settings are ASSUMED (see params).",
        "protocol": {"people_per_arm": people_per_arm, "demos_per_block": demos, "cue_scale": cue_scale,
                     "pass_bar_points": PASS_BAR, "kill_bar_points": KILL_BAR,
                     "eval_starts": params.learner.eval_starts, "label": ASSUMED_LABEL},
        "studies": per_seed,
        "verdict_counts": {"label": MOCK, **{v: verdicts.count(v) for v in ("PASS", "UNCLEAR", "KILL")}},
        "forecast_scores": fc,
        "params": as_report(params),
    }



def run(seeds: list[int], people_per_arm: int = 3, demos: int = 50, params: Params | None = None,
        cue_scale: float = 1.0, arms: tuple[str, ...] = ARMS) -> tuple[dict[str, Any], Log]:
    """The whole protocol for each seed: (report, the teaching-episode log of every coached block)."""
    base = params or Params()
    world = scaled(base, cue_scale)
    log = Log()
    studies = {s: run_study(s, people_per_arm, demos, world, arms, log) for s in seeds}
    return summarise(studies, world, demos, people_per_arm, cue_scale), log


def table(report: dict[str, Any]) -> str:
    """A short text table of a run report."""
    lines = ["teachloop run (every number MOCK: simulated people)",
             f"{'seed':>6} {'practice':>9} {'kcl':>7} {'ghost':>7} {'ghost-prac':>11}  verdict"]
    for e in report["studies"]:
        arms = e["arms"]

        def g(a: str) -> str:
            return f"{arms[a]['mean_gain']:+.1f}" if a in arms else "-"
        diff = f"{e['ghost_minus_practice']:+.1f}" if "ghost_minus_practice" in e else "-"
        lines.append(f"{e['seed']:>6} {g('practice'):>9} {g('kcl'):>7} {g('ghost'):>7} {diff:>11}  "
                     f"{e.get('verdict', '-')}")
    vc = report["verdict_counts"]
    lines.append(f"verdicts: PASS {vc['PASS']}, UNCLEAR {vc['UNCLEAR']}, KILL {vc['KILL']} "
                 f"(bar: PASS >= {PASS_BAR:.0f} points, KILL <= {KILL_BAR:.0f})")
    fc = report["forecast_scores"]
    if fc.get("n"):
        lines.append(f"ghost forecasts: n {fc['n']}, mean error {fc['mean_error']:+.1f} points, mean abs error "
                     f"{fc['mean_abs_error']:.1f}, 90% interval coverage {fc['interval_coverage']:.2f}, first cue on "
                     f"a real habit {fc['first_cue_on_a_real_habit']:.2f}")
    return "\n".join(lines)
