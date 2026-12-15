"""The real "coach the teacher" study with people: session files, Ghost's sealed cue, scoring, pooling. Owner: aryan.

The design (from power.py's crossover recommendation): each person gives three blocks of demonstrations on the
browser page (page/study.html, the same physics as task.py). A seeded coin, drawn by code before the session,
puts Ghost's ONE cue before block 2 or before block 3. A robot (learner.py) is trained on each block alone and
tested on the fixed held-out starts; its success rate is the outcome.

    new     session.json for the page (participant code, seed, cue_before, start states, task settings) and the
            first teach-episode-v1 seal lines: block 1 and the uncued block (no instruction, no forecast)
    cue     after the block before the cue: measure those demos with coach.measure, pick one cue with coach.plan,
            seal the cued block's forecast (PREDICTED) as a hash-chained line, and write cue.json for the page
    score   train a robot per block, write each block's result line (MEASURED: real human demos, simulated robot),
            score the sealed forecast, and the person's cued-minus-uncued gain
    pool    the pre-registered crossover t-test across people, its 95 % interval and the verdict (PILOT below 26)

The coin uses permuted blocks of four seeds (two "cue before 2", two "cue before 3" in each), so seeds 1, 2, 3, ...
given in participant order stay balanced. Demos from the page are re-simulated with task.py from their recorded
start and actions; Python's states are the ones used, and the largest gap to the page's own result is reported.
Pure functions here; every file read and write is in io.py.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

import numpy as np
from scipy import stats

from teachloop import coach as coaches
from teachloop.demonstrators import Demos
from teachloop.episode import Forecast, Instruction, Log, Measured, check, result_entry, seal_entry
from teachloop.experiment import TASK_NAME, rng_for
from teachloop.learner import eval_starts, success_rate, train
from teachloop.params import Params
from teachloop.task import Batch, start_states, state_array, step

SESSION_SCHEMA = "teachloop-session-v1"
DEMOS_SCHEMA = "teachloop-demos-v1"
CUE_SCHEMA = "teachloop-cue-v1"
SCORE_SCHEMA = "teachloop-score-v1"
POOL_SCHEMA = "teachloop-pool-v1"
BLOCKS = 3
COIN_SALT = 20270301
STARTS_SALT = 20270302
COIN_BLOCK = 4
FULL_STUDY = 26  # people for 80 % power at a 10-point effect (power.py, crossover)
MIN_EFFECT = 5.0  # points: the smallest effect worth caring about (TEACHLOOP.md section 6)
ALPHA = 0.05
CEILING = 90.0  # block-1 robot success above this leaves little room to gain
PARITY_WARN = 1e-6  # metres: page and task.py final box positions should agree far better than this
GAIN_UNIT = "simulated_robot_success_points_gain"
SUCCESS_UNIT = "simulated_robot_success_points"
CODE_RE = re.compile(r"^[A-Z]{1,6}[0-9]{1,4}$")
Now = Callable[[], datetime]


class SessionError(ValueError):
    """A session file, demos file or command order breaks the study protocol."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).isoformat()


def parse_time(text: Any) -> datetime:
    try:
        t = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        raise SessionError(f"{text!r} is not an ISO 8601 time") from None
    if t.tzinfo is None:
        raise SessionError(f"{text!r} has no time zone")
    return t


# ---------- new ----------

def coin(seed: int) -> int:
    """The block Ghost's cue comes before (2 or 3) for this seed: permuted blocks of four, two of each."""
    group, pos = divmod(int(seed), COIN_BLOCK)
    order = rng_for(COIN_SALT, group).permutation([2, 2, 3, 3])
    return int(order[pos])


def check_code(participant: str) -> str:
    if not CODE_RE.match(participant or ""):
        raise SessionError(f"participant {participant!r} is not a code: use capital letters then digits, like P01. "
                           "Never use a name.")
    return participant


def task_settings(params: Params) -> dict[str, Any]:
    t = params.task
    return {"dt": t.dt, "steps": t.steps, "half_size": t.half_size, "limit_c": t.limit_c,
            "pusher_radius": t.pusher_radius, "v_max": t.v_max, "coast": t.coast, "goal": list(t.goal),
            "tol_pos": t.tol_pos, "tol_angle": t.tol_angle, "label": "ASSUMED"}


def new_session(participant: str, seed: int, demos: int = 50, params: Params | None = None) -> dict[str, Any]:
    """The session file the page loads. The same participant, seed and demos give the same file."""
    params = params or Params()
    check_code(participant)
    if demos < 2:
        raise SessionError("demos per block must be at least 2")
    b = start_states(BLOCKS * demos, rng_for(STARTS_SALT, int(seed)), params.task)
    starts = state_array(b).reshape(BLOCKS, demos, 5)
    s: dict[str, Any] = {
        "schema": SESSION_SCHEMA, "report_only": True, "participant": participant, "seed": int(seed),
        "task_name": TASK_NAME, "blocks": BLOCKS, "demos_per_block": demos, "cue_before": coin(seed),
        "label": "ASSUMED",
        "note": "SIMULATED ROBOT TASK. The coin (cue_before) and the start states were drawn by code from the seed.",
        "task": task_settings(params),
        "starts": [[[float(v) for v in row] for row in blk] for blk in starts],
    }
    s["session_id"] = hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()[:16]
    return s


def uncued_block(session: dict[str, Any]) -> int:
    return 5 - int(session["cue_before"])


def episode_id(session: dict[str, Any], block: int) -> str:
    return f"{session['participant']}-{session['session_id'][:8]}-b{block}"


def first_seals(session: dict[str, Any], now: Now | None = None) -> Log:
    """Seal lines for block 1 and the uncued block, written before the session (no cue, no forecast)."""
    now = now or utc_now
    log = Log()
    for k in (1, uncued_block(session)):
        log.add(seal_entry(episode_id(session, k), session["participant"], TASK_NAME, k, iso(now())))
    return log


def instructions(session: dict[str, Any], folder: str) -> str:
    """The experimenter's script for this session (printed and saved as instructions.txt)."""
    p, k = session["participant"], session["cue_before"]
    before = k - 1
    lines = [
        f"Teachloop session {p} (seed {session['seed']}, session id {session['session_id']})",
        "SIMULATED ROBOT TASK. Participant code only: never write a name in any file.",
        "",
        "1. Open services/teachloop/page/study.html in Chrome, Safari or Firefox (double-click it).",
        f"2. Load {folder}/session.json with the page's 'Load session file' button.",
        "3. Read the participant the instructions on screen. Do not coach them yourself, at any point.",
        f"4. The participant gives {BLOCKS} blocks of {session['demos_per_block']} attempts. The page downloads "
        f"{p}-block1.json, {p}-block2.json and {p}-block3.json as each block ends, then {p}-all.json.",
        f"5. After block {before} the page waits for a cue file. Run:",
        f"     python -m teachloop session cue --session {folder} --demos ~/Downloads/{p}-block{before}.json",
        f"   then load {folder}/cue.json in the page. Let the participant read the tip on screen; do not add to it.",
        "   (After the other break the page shows 'short break' by itself.)",
        "6. At the end run:",
        f"     python -m teachloop session score --session {folder} --demos ~/Downloads/{p}-all.json",
        "7. Press 'Clear saved progress from this browser', then move the downloaded files into the session folder.",
        "Nothing leaves this laptop automatically. Only run people other than yourself after ethics approval.",
    ]
    return "\n".join(lines)


# ---------- demos from the page ----------

def merge_demos(docs: list[dict[str, Any]], session: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Blocks by number from one or more demos files (block files or the all file), checked against the session."""
    out: dict[int, dict[str, Any]] = {}
    for d in docs:
        if not isinstance(d, dict) or d.get("schema") != DEMOS_SCHEMA:
            raise SessionError(f"not a demos file: the schema must be {DEMOS_SCHEMA} (the page writes it)")
        if d.get("session_id") != session["session_id"]:
            raise SessionError("a demos file belongs to another session: check the participant's files")
        if d.get("participant") != session["participant"]:
            raise SessionError("a demos file names another participant")
        for blk in d.get("blocks", []):
            k = int(blk["block"])
            if k in out and out[k] != blk:
                raise SessionError(f"two different copies of block {k} were given: pass one of them")
            out[k] = blk
    return out


def block_demos(blk: dict[str, Any], session: dict[str, Any], params: Params) -> tuple[Demos, float]:
    """A block's attempts re-simulated with task.py from the session's starts and the recorded actions:
    (the demos, the largest gap in metres between the page's final box position and Python's)."""
    k, n, T = int(blk["block"]), session["demos_per_block"], params.task.steps
    atts = sorted(blk.get("attempts", []), key=lambda a: a["index"])
    if len(atts) != n or [a["index"] for a in atts] != list(range(n)):
        raise SessionError(f"block {k} has {len(atts)} attempts, not {n}: the block is not finished")
    starts = np.asarray(session["starts"][k - 1], dtype=float)
    for a in atts:
        if not np.allclose(np.asarray(a["start"], dtype=float), starts[a["index"]], atol=1e-12):
            raise SessionError(f"block {k} attempt {a['index']} did not start where the session says")
    actions = np.asarray([a["actions"] for a in atts], dtype=float)
    if actions.shape != (n, T, 2) or not np.isfinite(actions).all():
        raise SessionError(f"block {k}: every attempt needs {T} finite actions of (vx, vy)")
    b = Batch(pusher=starts[:, :2].copy(), box=starts[:, 2:].copy(), motion=np.zeros((n, 3)))
    states = np.zeros((n, T, 5))
    for t in range(T):
        states[:, t] = state_array(b)
        b = step(b, actions[:, t], params.task)
    page_final = np.asarray([a["final_box"] for a in atts], dtype=float)
    gap = float(np.abs(page_final[:, :2] - b.box[:, :2]).max())
    return Demos(states=states, actions=actions, final_box=b.box.copy()), gap


def block_times(blk: dict[str, Any]) -> tuple[datetime, datetime]:
    atts = blk["attempts"]
    return (min(parse_time(a["started_at"]) for a in atts), max(parse_time(a["ended_at"]) for a in atts))


def _rounded(feats: dict[str, float]) -> dict[str, Any]:
    return {**{k: round(v, 5) for k, v in feats.items()}, "label": "MEASURED"}


# ---------- cue ----------

def _seals(lines: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {e["episode_id"]: e for e in lines if e["kind"] == "seal"}


def make_cue(session: dict[str, Any], lines: list[dict[str, Any]], docs: list[dict[str, Any]],
             params: Params | None = None, now: Now | None = None
             ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """(the cue file for the page, the seal entry to chain, a summary) for the cued block. Refuses when the cue was
    already sealed or the cued block has already been played."""
    params, now = params or Params(), now or utc_now
    k = int(session["cue_before"])
    eid = episode_id(session, k)
    if eid in _seals(lines):
        raise SessionError(f"the cue for block {k} is already sealed: load the cue.json written then")
    blocks = merge_demos(docs, session)
    if any(b >= k for b in blocks):
        raise SessionError(f"the demos already include block {k} or later: the forecast must be sealed before "
                           f"block {k} starts, so this session cannot be cued now")
    if k - 1 not in blocks:
        raise SessionError(f"give the demos of block {k - 1} (the block just before the cue)")
    demos, gap = block_demos(blocks[k - 1], session, params)
    _, ended = block_times(blocks[k - 1])
    t_seal = now()
    if t_seal <= ended:
        raise SessionError("the computer clock says the cue is being sealed before the last block ended")
    feats = coaches.measure(demos, params)
    plan = coaches.plan("ghost", feats, params)
    assert plan.cue is not None and plan.forecast is not None and plan.interval is not None
    sealed = iso(t_seal)
    forecast = Forecast(value=round(plan.forecast, 3), unit=GAIN_UNIT,
                        interval=(round(plan.interval[0], 3), round(plan.interval[1], 3)), label="PREDICTED",
                        sealed_at=sealed)
    instruction = Instruction(id=plan.cue, text=plan.text or "")
    entry = seal_entry(eid, session["participant"], TASK_NAME, k, sealed, instruction, forecast)
    cue = {"schema": CUE_SCHEMA, "session_id": session["session_id"], "participant": session["participant"],
           "before_block": k, "cue_id": plan.cue, "text": plan.text, "seal_hash": None}
    summary = {"cue": plan.cue, "text": plan.text, "measured_block": k - 1, "features": _rounded(feats),
               "ranking": {**{c: round(g, 2) for c, g in plan.ranking}, "label": "PREDICTED"}, "parity_gap_m": gap}
    return cue, entry, summary


# ---------- score ----------

def robot_success(demos: Demos, params: Params, starts: Batch) -> float:
    return 100.0 * success_rate(train(demos, params), params, starts)


def score_session(session: dict[str, Any], lines: list[dict[str, Any]], docs: list[dict[str, Any]],
                  params: Params | None = None, now: Now | None = None
                  ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(the score report, the result entries to chain: one per block). Checks that the forecast was sealed before the
    cued block started and that the cued block was played with that cue."""
    params, now = params or Params(), now or utc_now
    check(lines)
    seals = _seals(lines)
    if any(e["kind"] == "result" for e in lines):
        raise SessionError("this session is already scored: see score.json")
    k = int(session["cue_before"])
    ids = {b: episode_id(session, b) for b in range(1, BLOCKS + 1)}
    if ids[k] not in seals or seals[ids[k]]["forecast"] is None:
        raise SessionError(f"no forecast was sealed for block {k}: the cue step was skipped, so the cued block "
                           "cannot be scored as cued")
    missing = [b for b, e in ids.items() if e not in seals]
    if missing:
        raise SessionError(f"blocks {missing} have no seal line: the episode file is not this session's")
    blocks = merge_demos(docs, session)
    if sorted(blocks) != list(range(1, BLOCKS + 1)):
        raise SessionError(f"give all {BLOCKS} blocks (the page's -all.json file); found {sorted(blocks)}")
    for b in range(1, BLOCKS + 1):
        started, _ = block_times(blocks[b])
        if parse_time(seals[ids[b]]["sealed_at"]) >= started:
            raise SessionError(f"block {b} started before its seal line was written: the forecast was not sealed "
                               "first, so this session cannot be scored")
        if (b == k) != bool(blocks[b].get("cued")):
            raise SessionError(f"block {b}'s cue on the page does not match the session's coin (cue before block {k})")
    if blocks[k].get("cue_seal_hash") != seals[ids[k]]["hash"]:
        raise SessionError(f"block {k} was played with a cue file that does not match the sealed cue")
    starts = eval_starts(params)
    succ, feats, gaps = {}, {}, {}
    for b in range(1, BLOCKS + 1):
        demos, gaps[b] = block_demos(blocks[b], session, params)
        succ[b] = robot_success(demos, params, starts)
        feats[b] = coaches.measure(demos, params)
    t = now()
    if any(parse_time(e["sealed_at"]) >= t for e in seals.values()):
        raise SessionError("the computer clock is behind a seal line: check the clock before scoring")
    gain = {2: succ[2] - succ[1], 3: succ[3] - succ[2]}
    cued_gain, uncued_gain = gain[k], gain[5 - k]
    fseal = seals[ids[k]]["forecast"]
    fscore = coaches.score_forecast(fseal["value"], tuple(fseal["interval"]), cued_gain)
    stamp = iso(t)
    entries = []
    for b in range(1, BLOCKS + 1):
        value, unit = (succ[b], SUCCESS_UNIT) if b == 1 else (gain[b], GAIN_UNIT)
        m = Measured(value=round(value, 3), unit=unit, label="MEASURED", measured_at=stamp)
        md = m.as_dict() | {"robot_success": round(succ[b], 3), "demo_features": _rounded(feats[b]),
                            "note": "real human demos on the simulated task; simulated robot"}
        entry = result_entry(ids[b], seals[ids[b]]["hash"], m, links={"demos": f"{session['participant']}-all.json"})
        entry["measured"] = md
        entries.append(entry)
    report = {
        "schema": SCORE_SCHEMA, "report_only": True, "participant": session["participant"],
        "session_id": session["session_id"], "seed": session["seed"], "cue_before": k,
        "cue": seals[ids[k]]["instruction"],
        "robot_success": {"block1": round(succ[1], 3), "block2": round(succ[2], 3), "block3": round(succ[3], 3),
                          "unit": SUCCESS_UNIT, "label": "MEASURED"},
        "gains": {"block1_to_2": round(gain[2], 3), "block2_to_3": round(gain[3], 3), "cued": round(cued_gain, 3),
                  "uncued": round(uncued_gain, 3), "cued_minus_uncued": round(cued_gain - uncued_gain, 3),
                  "period_difference": round(gain[2] - gain[3], 3), "unit": GAIN_UNIT, "label": "MEASURED"},
        "forecast": {"value": fseal["value"], "interval": fseal["interval"], "unit": GAIN_UNIT, "label": "PREDICTED",
                     "sealed_at": fseal["sealed_at"]},
        "forecast_score": {**{k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in fscore.items()},
                           "label": "MEASURED"},
        "demo_features": {f"block{b}": _rounded(feats[b]) for b in feats},
        "parity": {"max_final_gap_m": max(gaps.values()), "warn_above_m": PARITY_WARN, "label": "MEASURED"},
        "ceiling": succ[1] > CEILING,
        "eval_starts": params.learner.eval_starts,
        "scored_at": stamp,
    }
    return report, entries


def score_text(r: dict[str, Any]) -> str:
    s, g, f, fs = r["robot_success"], r["gains"], r["forecast"], r["forecast_score"]
    out = [f"{r['participant']}: SIMULATED ROBOT success (MEASURED, points) block 1 {s['block1']:.1f}, block 2 "
           f"{s['block2']:.1f}, block 3 {s['block3']:.1f}",
           f"cue before block {r['cue_before']}: {r['cue']['id']}",
           f"gain with the cue {g['cued']:+.1f}, without {g['uncued']:+.1f}: "
           f"cued minus uncued {g['cued_minus_uncued']:+.1f} points (MEASURED)",
           f"sealed forecast (PREDICTED) {f['value']:+.1f} [{f['interval'][0]:+.1f}, {f['interval'][1]:+.1f}]: error "
           f"{fs['error']:+.1f}, inside the interval: {'yes' if fs['inside_interval'] else 'no'}"]
    if r["ceiling"]:
        out.append(f"note: block-1 robot success is above {CEILING:.0f}, so there is little room to gain")
    if r["parity"]["max_final_gap_m"] > PARITY_WARN:
        out.append(f"WARNING: the page's physics and task.py differ by {r['parity']['max_final_gap_m']:.2e} m; "
                   "the scores use task.py")
    return "\n".join(out)


# ---------- pool ----------

@dataclass(frozen=True)
class Test:
    estimate: float
    ci95: tuple[float, float]
    ci90: tuple[float, float]
    p_one_sided: float
    df: float


def crossover_test(d_early: np.ndarray, d_late: np.ndarray) -> Test:
    """power.py's crossover analysis: d = (block 1 to 2 gain) - (block 2 to 3 gain) per person; effect =
    (mean d, cue before 2 - mean d, cue before 3) / 2; one-sided Welch t-test, with its intervals halved too."""
    nx, ny = len(d_early), len(d_late)
    vx, vy = d_early.var(ddof=1) / nx, d_late.var(ddof=1) / ny
    diff = float(d_early.mean() - d_late.mean())
    se = float(np.sqrt(vx + vy))
    df = float((vx + vy) ** 2 / max(vx ** 2 / (nx - 1) + vy ** 2 / (ny - 1), 1e-24)) if se > 0 else float(nx + ny - 2)
    if se > 0:
        p = float(stats.t.sf(diff / se, df))
    else:
        p = 0.0 if diff > 0 else 1.0
    q95, q90 = float(stats.t.ppf(0.975, df)), float(stats.t.ppf(0.95, df))
    return Test(estimate=diff / 2, ci95=((diff - q95 * se) / 2, (diff + q95 * se) / 2),
                ci90=((diff - q90 * se) / 2, (diff + q90 * se) / 2), p_one_sided=p, df=df)


def rule(t: Test) -> str:
    """The pre-registered verdict (TEACHLOOP.md section 6)."""
    if t.p_one_sided < ALPHA and t.estimate >= MIN_EFFECT:
        return "PASS"
    if t.ci90[1] < MIN_EFFECT:
        return "KILL"
    return "NOT ENOUGH EVIDENCE"


def pool_scores(scores: list[dict[str, Any]]) -> dict[str, Any]:
    if any(s.get("schema") != SCORE_SCHEMA for s in scores):
        raise SessionError(f"every session folder needs a score.json ({SCORE_SCHEMA}): run session score first")
    codes = [s["participant"] for s in scores]
    if len(set(codes)) != len(codes):
        raise SessionError("a participant appears twice: pool each person once")
    early = np.asarray([s["gains"]["period_difference"] for s in scores if s["cue_before"] == 2], dtype=float)
    late = np.asarray([s["gains"]["period_difference"] for s in scores if s["cue_before"] == 3], dtype=float)
    n = len(scores)
    out: dict[str, Any] = {"schema": POOL_SCHEMA, "report_only": True, "people": n, "cue_before_2": len(early),
                           "cue_before_3": len(late), "pilot": n < FULL_STUDY, "full_study_people": FULL_STUDY,
                           "participants": codes,
                           "ceiling_people": [s["participant"] for s in scores if s["ceiling"]],
                           "per_person_cued_minus_uncued": {**{s["participant"]: s["gains"]["cued_minus_uncued"]
                                                               for s in scores}, "label": "MEASURED"}}
    fe = np.asarray([s["forecast_score"]["error"] for s in scores], dtype=float)
    out["forecasts"] = {"mean_error": round(float(fe.mean()), 2), "mean_abs_error": round(float(np.abs(fe).mean()), 2),
                        "interval_coverage": round(float(np.mean([s["forecast_score"]["inside_interval"]
                                                                  for s in scores])), 3), "label": "MEASURED"}
    if len(early) < 2 or len(late) < 2:
        out["test"] = None
        out["verdict"] = "CANNOT TEST: need at least 2 people in each cue order"
        return out
    t = crossover_test(early, late)
    v = rule(t)
    out["test"] = {"name": "crossover, one-sided Welch t-test on period differences (power.py)",
                   "estimate": round(t.estimate, 3), "ci95": [round(t.ci95[0], 3), round(t.ci95[1], 3)],
                   "ci90": [round(t.ci90[0], 3), round(t.ci90[1], 3)], "p_one_sided": round(t.p_one_sided, 5),
                   "df": round(t.df, 2), "unit": "simulated_robot_success_points", "label": "MEASURED"}
    out["rule_output"] = v
    out["verdict"] = f"PILOT (fewer than {FULL_STUDY} people): no PASS or KILL is claimed" if n < FULL_STUDY else v
    return out


def pool_text(r: dict[str, Any]) -> str:
    out = []
    if r["pilot"]:
        out.append(f"PILOT: {r['people']} people, fewer than the {r['full_study_people']} the design needs. "
                   "Treat every number below as a pilot estimate.")
    out.append(f"people {r['people']} (cue before block 2: {r['cue_before_2']}, before block 3: {r['cue_before_3']})")
    for code, v in r["per_person_cued_minus_uncued"].items():
        if code != "label":
            out.append(f"  {code}: cued minus uncued gain {v:+.1f} points (MEASURED, simulated robot)")
    t = r["test"]
    if t:
        out.append(f"crossover effect of Ghost's cue {t['estimate']:+.1f} points, 95% interval [{t['ci95'][0]:+.1f}, "
                   f"{t['ci95'][1]:+.1f}], one-sided p = {t['p_one_sided']:.4f} (MEASURED, simulated robot)")
        out.append(f"pre-registered rule: PASS if p < {ALPHA} and estimate >= {MIN_EFFECT:.0f}; KILL if the 90% "
                   f"interval's top ({t['ci90'][1]:+.1f}) is below {MIN_EFFECT:.0f}; otherwise NOT ENOUGH EVIDENCE")
        out.append(f"rule output: {r['rule_output']}")
    fc = r["forecasts"]
    out.append(f"Ghost's sealed forecasts: mean error {fc['mean_error']:+.1f}, "
               f"mean abs error {fc['mean_abs_error']:.1f} points, 90% interval coverage {fc['interval_coverage']:.2f}")
    if r["ceiling_people"]:
        out.append(f"block-1 robot above {CEILING:.0f} (little room to gain): {', '.join(r['ceiling_people'])}")
    out.append(f"verdict: {r['verdict']}")
    return "\n".join(out)


# ---------- page-check ----------

SCRIPTED = {  # (start [pusher x, y, box x, y, heading], segments [(vx, vy, steps)]) for the parity check
    "centre_push": ([-0.20, 0.0, 0.0, 0.0, 0.0], [(0.15, 0.0, 120), (0.0, 0.0, 40)]),
    "off_centre_turn": ([-0.20, 0.03, 0.0, 0.0, 0.1], [(0.20, 0.0, 100), (0.0, -0.05, 20), (0.1, 0.0, 40)]),
    "too_fast_coast": ([-0.20, -0.02, 0.0, 0.02, -0.2], [(0.9, 0.05, 30), (0.0, 0.0, 130)]),
    "start_inside_box": ([0.01, 0.005, 0.0, 0.0, 0.3], [(0.0, 0.0, 5), (0.1, 0.1, 60), (-0.2, 0.05, 95)]),
    "side_swipe": ([0.0, -0.12, 0.05, 0.0, -0.25], [(0.0, 0.3, 50), (-0.1, -0.1, 40), (0.3, 0.0, 70)]),
}


def segments_to_actions(segs: list[tuple[float, float, int]]) -> np.ndarray:
    return np.asarray([[vx, vy] for vx, vy, n in segs for _ in range(n)], dtype=float)


def replay(start: list[float], actions: np.ndarray, params: Params) -> np.ndarray:
    """task.py's final box (x, y, heading) after these actions from this start."""
    s = np.asarray(start, dtype=float)
    b = Batch(pusher=s[None, :2].copy(), box=s[None, 2:].copy(), motion=np.zeros((1, 3)))
    for a in actions:
        b = step(b, a[None, :], params.task)
    return b.box[0].copy()


def page_check(params: Params | None = None) -> str:
    """Golden final poses of the scripted pushes, with one line to paste into the page's browser console each."""
    params = params or Params()
    settings = json.dumps({k: v for k, v in task_settings(params).items() if k != "label"})
    out = ["Physics parity, by hand: open page/study.html, open the browser console, paste each line and compare.",
           f"var p = {settings};"]
    for name, (start, segs) in SCRIPTED.items():
        box = replay(start, segments_to_actions(segs), params)
        seg = json.dumps([list(s) for s in segs])
        js = f"TeachPhysics.replay(p, {json.dumps(start)}, TeachPhysics.segments({seg})).finalBox"
        out.append(f"// {name}: task.py gives [{box[0]:.12f}, {box[1]:.12f}, {box[2]:.12f}]")
        out.append(js + ";")
    out.append("Each value should match to about 1e-9 or better.")
    return "\n".join(out)

