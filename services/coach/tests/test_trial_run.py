"""The blind-trial routine (scripts/blind_trial.py, coach/trial_run.py) on the dry-run court. No API: Claude's
turn is the real SessionAgent with the tests' scripted client, and the screen and voice are recorders.

What is checked: the secret order and its commitment, a whole 20-trial dry run, a stop and restart at every
step of a trial, the offline answer and Claude's REPLAYED turn, an API failure that falls back to the code,
and that the coach is never handed the condition.
"""

from __future__ import annotations

import json
import random
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import anthropic
import httpx2 as httpx
import pytest

from coach import trial_court as tc
from coach import trial_log
from coach import trial_run as tr
from coach.hits import load_mock
from coach.tests.test_session_agent import FakeClient, reply, text, tool
from coach.tools import CONDITION_WORDS, CoachTools, ToolContext
from coach.trial_design import CONDITIONS, TRIALS_PER_CONDITION
from coach.trial_score import summarise, trial_records
from measure.build import write_table

SESSION = "2026-12-09-dryrun-trial"


class Crash(Exception):
    """Stands in for the process being killed."""


class Clock:
    """A clock that moves 1.5 s every time it is read, so trial times are known."""

    def __init__(self) -> None:
        self.t = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.t += timedelta(seconds=1.5)
        return self.t


def setup(tmp_path: Path, seed: int = 3) -> tuple[tr.TrialPaths, tc.SyntheticCourt]:
    paths = tr.TrialPaths.dry(SESSION, root=tmp_path)
    tc.make_training(tc.training_session_name(SESSION), paths.sessions_dir, paths.baselines_dir)
    tr.create_order(paths, SESSION, rng=random.Random(seed))
    court = tc.SyntheticCourt(session=SESSION, sessions_dir=paths.sessions_dir, order=tr.read_secret_order(paths),
                              trials_dir=paths.trials_dir, seed=seed)
    return paths, court


def runner(paths: tr.TrialPaths, court: Any, agent: Any = None, **kw: Any) -> tr.TrialRunner:
    kw.setdefault("clock", Clock())
    return tr.TrialRunner(paths, SESSION, agent=agent or tr.CodeAgent(), court=court, poll_s=0.0, **kw)


def lines(paths: tr.TrialPaths, trial: str | None = None, kind: str | None = None) -> list[dict[str, Any]]:
    return [e for e in trial_log.read_log(paths.log)
            if (trial is None or e.get("trial") == trial) and (kind is None or e.get("kind") == kind)]


def first_trial_with(paths: tr.TrialPaths, condition: str) -> str:
    return next(t for t, c in tr.read_secret_order(paths).items() if c == condition)


# ---- the secret order --------------------------------------------------------------------------------

def test_the_order_is_secret_committed_and_never_made_twice(tmp_path: Path) -> None:
    paths = tr.TrialPaths.dry(SESSION, root=tmp_path)
    line = tr.create_order(paths, SESSION, rng=random.Random(1))
    order = tr.read_secret_order(paths)
    assert sorted(order) == list(tr.TRIAL_IDS)
    assert {c: list(order.values()).count(c) for c in CONDITIONS} == {c: TRIALS_PER_CONDITION for c in CONDITIONS}
    assert paths.order.stat().st_mode & 0o777 == 0o600 and paths.salt.stat().st_mode & 0o777 == 0o600
    assert line["kind"] == tr.ORDER_KIND and line["dry_run"] is True
    assert not CONDITION_WORDS.search(json.dumps(lines(paths)))  # the log never holds the order
    assert tr.check_commitment(paths.log, paths.order)["verified"] is True
    with pytest.raises(tr.TrialRunError, match="never made twice"):
        tr.create_order(paths, SESSION)
    swapped = dict(order)
    a, b = next(t for t in order if order[t] == "late"), next(t for t in order if order[t] == "normal")
    swapped[a], swapped[b] = swapped[b], swapped[a]
    paths.order.write_text(json.dumps(swapped), encoding="utf-8")
    assert tr.check_commitment(paths.log, paths.order)["verified"] is False


def test_a_lost_order_is_never_rolled_again_for_trials_already_played(tmp_path: Path) -> None:
    paths, court = setup(tmp_path)
    runner(paths, court).run(["T01"])
    paths.order.unlink()
    paths.salt.unlink()
    with pytest.raises(tr.TrialRunError, match="never make a new one"):
        tr.create_order(paths, SESSION)


# ---- a whole dry run ----------------------------------------------------------------------------------

def test_a_twenty_trial_dry_run_offline(tmp_path: Path) -> None:
    paths, court = setup(tmp_path)
    screen, speaker = tr.NullScreen(), tr.NullSpeaker()
    done = runner(paths, court, screen=screen, speaker=speaker).run()
    assert [d["trial"] for d in done] == list(tr.TRIAL_IDS)
    states = tr.read_states(paths.log, SESSION)
    assert all(s.phase == "done" for s in states.values())
    assert all(s.decision is not None for s in states.values())  # the code answers every trial
    predictions = [s for s in states.values() if s.decision["kind"] == "prediction"]
    assert predictions and all(s.retest is not None for s in predictions)
    assert len(speaker.said) == len(predictions)  # one cue spoken per prediction
    assert all(d["seconds"] > 0 for d in done)
    assert trial_log.verify_chain(paths.log) == len(lines(paths))
    # Step lines name the trial, never its condition: no condition word in any of them.
    for e in lines(paths, kind=tr.STEP_KIND):
        assert not CONDITION_WORDS.search(json.dumps(e)), e
    order = tr.read_secret_order(paths)
    entry = summarise(trial_records(order, trial_log.read_log(paths.log), session=SESSION))
    assert entry["trials_played"] == 20 and entry["decided_by"]["code (offline)"] == 20
    assert "code's top fix, logged offline" in entry["result"]
    # The screen showed each trial's condition to the player, and the ghost card for every prediction.
    shown = {(v.get("trial"), v.get("stage")) for v in screen.views}
    assert all((t, "instruction") in shown and (t, "done") in shown for t in tr.TRIAL_IDS)
    assert sum(1 for t, s in shown if s == "ghost") == len(predictions)
    assert screen.views[-1]["stage"] == "finished" and screen.views[-1]["left"] == []
    # A second run has nothing left to do.
    assert runner(paths, court).run() == []


# ---- stop and restart -------------------------------------------------------------------------------

class CrashingScreen(tr.NullScreen):
    def __init__(self, when: Any) -> None:
        super().__init__()
        self.when, self.fired = when, False

    def show(self, view: dict[str, Any]) -> None:
        super().show(view)
        if not self.fired and self.when(view):
            self.fired = True
            raise Crash(view.get("stage"))


class CrashAfterLogging:
    """The code's answer is logged, then the process dies before the routine writes its step."""

    decided_by = tr.CODE

    def decide(self, ctx: ToolContext, trial: str, hit_ids: list[str]) -> tr.Outcome:
        tr.CodeAgent().decide(ctx, trial, hit_ids)
        raise Crash("after log_prediction")


class CrashBeforeAnswer:
    decided_by = tr.CLAUDE

    def decide(self, ctx: ToolContext, trial: str, hit_ids: list[str]) -> tr.Outcome:
        raise Crash("mid-turn")


class CrashingCourt(tc.SyntheticCourt):
    def hit(self, trial: str, phase: str, n: int | None = None) -> list[str]:
        if phase == "retest" and not getattr(self, "fired", False):
            self.fired = True
            super().hit(trial, phase, 2)  # two balls in, then the laptop dies
            raise Crash("during the retest")
        return super().hit(trial, phase, n)


CRASHES = {
    "baseline balls in, step not written": dict(screen=lambda v: v.get("stage") == "baseline"),
    "coach cut off before answering": dict(agent=CrashBeforeAnswer()),
    "prediction logged, step not written": dict(agent=CrashAfterLogging()),
    "during the retest balls": dict(court=True),
    "retest scored, step not written": dict(screen=lambda v: v.get("stage") == "retest"
                                            and (v.get("balls") or {}).get("have") == 5),
}


@pytest.mark.parametrize("where", list(CRASHES))
def test_a_stop_and_restart_in_the_middle_of_a_trial(tmp_path: Path, where: str) -> None:
    paths, court = setup(tmp_path)
    trial = first_trial_with(paths, "late")  # a fault the code backs a fix for on the made-up court
    how = CRASHES[where]
    if how.get("court"):
        court = CrashingCourt(session=SESSION, sessions_dir=paths.sessions_dir, order=court.order,
                              trials_dir=paths.trials_dir, seed=3)
    first = runner(paths, court, agent=how.get("agent"),
                   screen=CrashingScreen(how["screen"]) if "screen" in how else None)
    with pytest.raises(Crash):
        first.run([trial])
    assert tr.read_states(paths.log, SESSION)[trial].phase != "done"
    # A fresh process: everything it knows comes from the trial log and the hit table.
    court2 = tc.SyntheticCourt(session=SESSION, sessions_dir=paths.sessions_dir, order=court.order,
                               trials_dir=paths.trials_dir, seed=3)
    done = runner(paths, court2).run([trial])
    st = tr.read_states(paths.log, SESSION)[trial]
    assert done[0]["trial"] == trial and st.phase == "done" and st.resumes == 1
    assert st.decision["kind"] == "prediction"  # so the cue and retest steps were run too
    decisions = [e for e in lines(paths, trial) if e["kind"] in trial_log.DECISIONS]
    assert len(decisions) == 1  # one answer, never a second
    retests = lines(paths, kind="retest")
    assert len(retests) <= 1 and (st.decision["kind"] != "prediction" or len(retests) == 1)
    steps = [e["step"] for e in lines(paths, trial, tr.STEP_KIND)]
    assert steps.count("baseline") == 1 and steps.count("coach") <= 1 and steps.count("done") == 1
    table = tc.read_rows(paths.sessions_dir, SESSION)
    assert sum(r["block"] == trial for r in table) == 10  # 5 baseline + 5 retest balls, none hit twice
    assert trial_log.verify_chain(paths.log) == len(lines(paths))


def test_a_cut_off_turn_runs_again_but_a_finished_turn_without_an_answer_does_not(tmp_path: Path) -> None:
    paths, court = setup(tmp_path)

    class Silent:
        decided_by = tr.CLAUDE
        calls = 0

        def decide(self, ctx: ToolContext, trial: str, hit_ids: list[str]) -> tr.Outcome:
            Silent.calls += 1
            return tr.Outcome("no answer", tr.CLAUDE, why="the turn ended without a prediction or decline")

    runner(paths, court, agent=Silent()).run(["T01"])
    runner(paths, court, agent=Silent()).run(["T01"])
    assert Silent.calls == 1
    entry = summarise(trial_records(tr.read_secret_order(paths), trial_log.read_log(paths.log), session=SESSION))
    assert entry["trials_played"] == 1 and entry["trials"][0]["answer"] == "no answer"


# ---- Claude's turn, offline answers and replays ----------------------------------------------------------

def code_pick(ctx: ToolContext, hit_ids: list[str]) -> dict[str, Any] | None:
    """What the code recommends for these hits, from a separate context so the turn's state is untouched."""
    peek = ToolContext(table=ctx.table, trials_dir=ctx.trials_dir, players_dir=ctx.players_dir,
                       baselines_dir=ctx.baselines_dir, sessions_dir=ctx.sessions_dir, blind=True)
    peek.pin_trial(ctx.trial_block)
    return CoachTools(peek).find_smallest_fix(hit_ids)["recommended"]


CUE = "Cue: Meet the ball a little further in front."


class ScriptedClaude(tr.ClaudeAgent):
    """The real SessionAgent, its client scripted per trial: log the code's pick with a cue, or decline."""

    def __init__(self, tmp_path: Path, error: Exception | None = None) -> None:
        super().__init__(runs_dir=tmp_path / "runs", reference=None)
        self.error, self.clients = error, []

    def decide(self, ctx: ToolContext, trial: str, hit_ids: list[str]) -> tr.Outcome:
        pick = code_pick(ctx, hit_ids)
        first = reply(text("Looking at the trial."), tool("get_history", n=10), tool("find_smallest_fix",
                                                                                     hit_ids=hit_ids))
        if pick is None:
            passes = [first, reply(text("No change is backed, so I have no fix I can back."))]
        else:
            passes = [first, reply(tool("log_prediction", hit_ids=hit_ids, fix=pick["fix"],
                                        size=pick["size"]["value"], hypothesis="the change from the usual swing")),
                      reply(text(f"I logged one fix.\n{CUE}"))]
        self.client = FakeClient(passes, error=self.error)
        self.clients.append(self.client)
        return super().decide(ctx, trial, hit_ids)


def test_claude_coaches_each_trial_blind(tmp_path: Path) -> None:
    paths, court = setup(tmp_path)
    late, normal = first_trial_with(paths, "late"), first_trial_with(paths, "normal")
    agent = ScriptedClaude(tmp_path)
    screen = tr.NullScreen()
    runner(paths, court, agent=agent, screen=screen).run([late, normal])
    states = tr.read_states(paths.log, SESSION)
    assert states[late].decision["kind"] == "prediction" and states[late].decided_by == tr.CLAUDE
    assert states[late].steps["coach"]["cue"] == CUE.removeprefix("Cue: ")
    assert states[late].steps["cue"]["cue_source"] == "coach" and states[late].retest is not None
    ghost = next(v for v in screen.views if v.get("stage") == "ghost")
    assert ghost["cue"] == CUE.removeprefix("Cue: ") and ghost["ghost"]["label"] == "PREDICTED"
    assert states[normal].decision["kind"] == "decline"
    # The coach was given the trial's name and its tools, never the condition or the order.
    for client in agent.clients:
        sent = json.dumps([c["messages"] for c in client.calls])
        assert not CONDITION_WORDS.search(sent) and "order" not in sent.lower()
        assert json.dumps(client.calls[0]["messages"][0]).count("Trial T") == 1
    assert (tmp_path / "runs").is_dir()  # recordings stay in the dry run's own folder


def test_an_api_failure_retries_then_logs_the_code_answer(tmp_path: Path) -> None:
    paths, court = setup(tmp_path)
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.APIConnectionError(request=request)
    trial = first_trial_with(paths, "late")
    agent = ScriptedClaude(tmp_path, error=error)
    runner(paths, court, agent=agent).run([trial])
    st = tr.read_states(paths.log, SESSION)[trial]
    assert len(agent.clients) == 2  # max_tries, then the operator's default: the code's answer, offline
    assert st.decided_by == tr.CODE and st.steps["coach"]["tries"] == 3 and st.phase == "done"


def test_offline_answers_and_claudes_replayed_turn(tmp_path: Path) -> None:
    paths, court = setup(tmp_path)
    late = first_trial_with(paths, "late")
    runner(paths, court).run([late, "T01"] if late != "T01" else [late])
    before = trial_log.read_log(paths.log)
    got = tr.replay(paths, SESSION, ScriptedClaude(tmp_path), clock=Clock())
    assert {g["trial"] for g in got} == {late, "T01"} and all(g["replayed"] for g in got)
    replays = lines(paths, kind=tr.REPLAY_KIND)
    assert all(r["label"] == tr.REPLAYED for r in replays)
    states = tr.read_states(paths.log, SESSION)
    for trial in {late, "T01"}:
        st = states[trial]
        # Claude saw the table as it was at the baseline: the retest balls stayed hidden.
        assert st.replay["hits_seen"] == st.steps["baseline"]["hits_in_table"]
        assert st.replay["replay_of"] == st.decision["id"]
    # The trial's answer is still the one logged on court; the replay sits beside it.
    assert [e for e in trial_log.read_log(paths.log) if e["kind"] in trial_log.DECISIONS] == \
           [e for e in before if e["kind"] in trial_log.DECISIONS]
    entry = summarise(trial_records(tr.read_secret_order(paths), trial_log.read_log(paths.log), session=SESSION))
    assert entry["replayed"]["trials"] == len({late, "T01"}) and entry["replayed"]["label"] == "REPLAYED"
    assert tr.replay(paths, SESSION, ScriptedClaude(tmp_path)) == []  # one replay per trial


def test_recorded_hits_rehearse_the_routine(tmp_path: Path) -> None:
    rows = [dict(r, miss_m=None, wall_x_m=None, wall_y_m=None, block="IMG_1", flags="no wall sound")
            for r in load_mock().rows]
    src = tmp_path / "old" / "hits.parquet"
    write_table(rows, src)
    paths, _ = setup(tmp_path)
    court = tc.RecordedCourt(session=SESSION, sessions_dir=paths.sessions_dir, order=tr.read_secret_order(paths),
                             trials_dir=paths.trials_dir, sources=(src,))
    done = runner(paths, court).run(["T01", "T02"])
    assert [d["answer"] for d in done] == ["decline", "decline"]  # no wall point: nothing to back
    assert all(r["block"] in ("T01", "T02") for r in tc.read_rows(paths.sessions_dir, SESSION))


# ---- before the trials, the screen, the measuring hook ----------------------------------------------------

def test_preflight_names_what_is_missing(tmp_path: Path) -> None:
    paths = tr.TrialPaths.dry("2026-12-09-session", root=tmp_path)
    problems = tr.preflight(paths, "2026-12-09-session", offline=True)
    assert any("no secret order" in p for p in problems)
    assert any("no frozen baseline" in p for p in problems)
    assert any("should hold 'trial'" in p for p in problems)
    ready, _ = setup(tmp_path)
    assert tr.preflight(ready, SESSION, offline=True) == []


def test_the_browser_screen_serves_the_page_and_the_state() -> None:
    from coach.trial_screen import CYAN, ORANGE, BrowserScreen, TerminalScreen

    screen = BrowserScreen(port=0, open_browser=False)
    try:
        page = urllib.request.urlopen(screen.url, timeout=5).read().decode()
        assert ORANGE in page and CYAN in page and "PREDICTED" in page and "MEASURED" in page
        view = {"stage": "ghost", "trial": "T03", "index": 3, "of": 20, "condition_title": "OPEN FACE",
                "condition_text": "Tilt it up.", "block_hint": "GhostCapture block: T03", "label": "DRY RUN",
                "ghost": {"words": "roll over more", "size": 12.0, "unit": "deg", "gain_cm": 30,
                          "retest_low_cm": 10, "retest_high_cm": 50}, "cue": "Roll it over.",
                "balls": {"have": 2, "need": 5}}
        screen.show(view)
        assert json.loads(urllib.request.urlopen(screen.url + "state", timeout=5).read()) == view
        assert screen.server.server_address[0] == "127.0.0.1"
    finally:
        screen.close()
    out = TerminalScreen(color=False).render(view)
    assert "OPEN FACE" in out and "GHOST, PREDICTED: roll over more 12.0 deg" in out and "Roll it over." in out


def test_the_build_hook_measures_only_when_a_new_clip_arrives(tmp_path: Path) -> None:
    raw, table = tmp_path / "raw", tmp_path / "hits.parquet"
    ran: list[list[str]] = []
    now = [0.0]
    b = tr.Builder(raw, table, run=lambda cmd: ran.append(cmd) or 0, mono=lambda: now[0])
    assert b.maybe_build() is False  # no clip yet
    (raw / "phone").mkdir(parents=True)
    (raw / "phone" / "GC_T01.mov").write_bytes(b"x")
    assert b.maybe_build() is True and ran[-1][-3:] == ["-m", "measure.build", str(raw)][-3:]
    table.write_bytes(b"newer")
    now[0] += 60
    assert b.maybe_build() is False  # the table is newer than every clip
