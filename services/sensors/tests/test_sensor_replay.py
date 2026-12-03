"""The one-sensor replay on a made-up trial day (sensors/replay.py and scripts/sensor_replay.py).

One made-up day is played once for the whole file: four trials on the dry-run court, with the code deciding, in
folders under pytest's temporary folder. The folders are not marked as a dry run, so the script's write path can
be tried. The made-up player and ball follow the coach's own RULES, so no count here says anything about the real
coach. No API calls.
"""

from __future__ import annotations

import importlib.util
import json
import random
import re
import sys
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from coach import trial_court as tc
from coach import trial_log
from coach import trial_run as tr
from coach.baseline import load as load_baseline
from coach.hit_table import BALL, BODY, TIMING, WATCH
from coach.hits import load_table
from coach.trial_design import FAULT_CONDITIONS, named_fault
from coach.trial_score import TrialScoreError
from sensors import replay as sr
from sensors import score as ss

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "sensor_replay.py"
SESSION = "2026-12-09-dryrun-trial"
SEED = 3
PLAYED = ["T01", "T02", "T03", "T06"]  # with this seed: an open face, a late and an early contact, a play normally
NOT_PLAYED = [t for t in tr.TRIAL_IDS if t not in PLAYED]
USUAL_SWING = "change from the usual swing"


class Clock:
    """A clock that moves 1.5 s every time it is read."""

    def __init__(self) -> None:
        self.t = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.t += timedelta(seconds=1.5)
        return self.t


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sensor_replay", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclass looks the module up while it loads
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


@dataclass
class Day:
    paths: tr.TrialPaths
    scored: Any  # the script's first run: it decided, saved and scored
    log_before: bytes  # the trial log before the script ran
    answers_saved_when_order_read: list[bool]  # one entry each time the script opened the order
    said: list[str]

    @property
    def answers(self) -> dict[str, Any]:
        return json.loads(self.scored.answers_path.read_text(encoding="utf-8"))

    @property
    def order(self) -> dict[str, str]:
        return tr.read_secret_order(self.paths)


@pytest.fixture(scope="module")
def day(tmp_path_factory: pytest.TempPathFactory, script: ModuleType) -> Day:
    root = tmp_path_factory.mktemp("trial-day")
    paths = replace(tr.TrialPaths.dry(SESSION, root=root), dry_run=False)
    tc.make_training(tc.training_session_name(SESSION), paths.sessions_dir, paths.baselines_dir)
    tr.create_order(paths, SESSION, rng=random.Random(SEED))
    court = tc.SyntheticCourt(session=SESSION, sessions_dir=paths.sessions_dir, order=tr.read_secret_order(paths),
                              trials_dir=paths.trials_dir, seed=SEED)
    tr.TrialRunner(paths, SESSION, agent=tr.CodeAgent(), court=court, poll_s=0.0, clock=Clock()).run(PLAYED)
    log_before = paths.log.read_bytes()
    # The order is moved out of reach until the script itself asks for it. If deciding an answer needed the order,
    # by any route, the run would fail here.
    hidden = paths.order.with_name("order.out-of-reach")
    paths.order.rename(hidden)
    saved: list[bool] = []
    said: list[str] = []
    real = script.read_order

    def read_order(path: Path) -> dict[str, str]:
        saved.append(script.answers_path_for(paths, SESSION).is_file())
        hidden.rename(paths.order)
        return real(path)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(script, "read_order", read_order)
        scored = script.run(paths, trials_over=True, clock=Clock(), out=said.append)
    return Day(paths, scored, log_before, saved, said)


def quiet(_: str) -> None:
    pass


# ---- the four worlds ------------------------------------------------------------------------------------

def test_the_worlds_hide_only_the_skeletons_and_the_watchs_columns() -> None:
    hidden = {w.key: set(w.hidden) for w in sr.WORLDS}
    assert hidden == {"ball": set(BODY) | set(WATCH), "camera": set(WATCH), "watch": set(BODY), "both": set()}
    assert sr.WORLD_KEYS == ("ball", "camera", "watch", "both") and sr.CONTROL == "both"
    for columns in hidden.values():
        assert not columns & (set(BALL) | set(TIMING))  # the ball and the timing stay in every world
    assert set(ss.PLAIN) == set(sr.WORLD_KEYS)


def test_hiding_never_changes_the_rows_it_is_given() -> None:
    rows = [{"hit_id": "a", "elbow_deg": 150.0, "forearm_roll_deg": 12.0, "wall_y_m": 0.9}]
    masked = sr.mask(rows, BODY)
    assert masked == [{"hit_id": "a", "elbow_deg": None, "forearm_roll_deg": 12.0, "wall_y_m": 0.9,
                       **{c: None for c in BODY}}]
    assert rows == [{"hit_id": "a", "elbow_deg": 150.0, "forearm_roll_deg": 12.0, "wall_y_m": 0.9}]
    assert sr.mask(rows, ()) == rows and sr.mask(rows, ())[0] is not rows[0]


def test_a_world_table_stops_at_the_baseline_balls_and_holds_no_hidden_number(day: Day) -> None:
    table = load_table(SESSION, sessions_dir=day.paths.sessions_dir)
    before = [dict(r) for r in table.rows]
    base = tr.read_states(day.paths.log, SESSION)["T02"].steps["baseline"]
    ids = [str(r["hit_id"]) for r in table.rows]
    cut = ids.index(str(base["last_hit"])) + 1
    assert cut < len(ids)  # later balls exist: the trial's own retest and the trials after it
    for world in sr.WORLDS:
        got = sr.world_table(table, world, str(base["last_hit"]))
        assert [r["hit_id"] for r in got.rows] == ids[:cut]
        assert all(r[c] is None for r in got.rows for c in world.hidden)
        kept = [c for c in before[0] if c not in world.hidden]
        assert all(r[c] == b[c] for r, b in zip(got.rows, before) for c in kept)
        assert got.source.endswith(f"#sensors-{world.key}") and "#frozen-at-" in got.source
        assert (got.session, got.player, got.mock) == (table.session, table.player, False)
    assert table.rows == before  # the table itself is untouched
    assert any(r[c] is not None for r in before for c in BODY) and any(r[c] is not None for r in before for c in WATCH)


def test_a_world_baseline_knows_nothing_of_the_hidden_sensor(day: Day) -> None:
    player = load_table(SESSION, sessions_dir=day.paths.sessions_dir).player
    frozen = load_baseline(player, day.paths.baselines_dir)
    tables = sr.training_tables(frozen, day.paths.sessions_dir, player)
    assert list(tables) == list(frozen.sessions)
    for world in sr.WORLDS:
        built = sr.world_baseline(frozen, tables, world)
        for column in world.hidden:
            assert column not in built.own_ranges and column not in built.normal, (world.key, column)
            assert column not in built.near_columns and column not in built.near_scale
        assert (built.player, built.sessions, built.built, built.mock) == (frozen.player, frozen.sessions,
                                                                          frozen.built, False)
        assert built.miss_sd_m == frozen.miss_sd_m and built.normal_miss_m == frozen.normal_miss_m  # the ball's
    assert sr.world_baseline(frozen, tables, sr.WORLDS[-1]).to_json() == frozen.to_json()  # the control is the frozen one
    assert set(frozen.normal) & set(BODY) and set(frozen.normal) & set(WATCH)  # so there was something to hide


def test_the_copied_training_tables_hold_no_hidden_number(day: Day, tmp_path: Path) -> None:
    player = load_table(SESSION, sessions_dir=day.paths.sessions_dir).player
    frozen = load_baseline(player, day.paths.baselines_dir)
    tables = sr.training_tables(frozen, day.paths.sessions_dir, player)
    for world in sr.WORLDS:
        folder = sr.write_sessions(tmp_path / world.key, tables, world)
        assert sorted(p.name for p in folder.iterdir()) == sorted(tables)  # nothing but the training days
        for session, rows in tables.items():
            assert sorted(p.name for p in (folder / session).iterdir()) == ["hits.parquet"]
            copy = load_table(session, sessions_dir=folder, player=player).rows
            assert len(copy) == len(rows) and all(r[c] is None for r in copy for c in world.hidden)
            if not world.hidden:
                assert copy == rows


def test_how_a_fix_was_found_is_read_from_its_own_words() -> None:
    assert sr.found_by("aim rule: the balls went 4.0 deg right") == "aim rule"
    assert sr.found_by("height rule: the balls hit the wall high") == "height rule"
    assert sr.found_by("change from the usual swing: the hand met the ball 12 cm back") == USUAL_SWING
    assert sr.found_by("fault rule elbow_bent (elbow 131 deg at contact)") == "fault rule elbow_bent"
    assert sr.found_by(None) is None and sr.found_by("  ") is None


# ---- the replay on the made-up day ------------------------------------------------------------------------

def test_every_trial_with_baseline_balls_is_decided_in_every_world(day: Day) -> None:
    a = day.answers
    assert (a["format"], a["session"], a["decider"]) == (sr.FORMAT, SESSION, sr.DECIDER)
    assert a["trials_decided"] == PLAYED and a["trials_without_baseline"] == NOT_PLAYED
    assert a["trials_not_finished_when_decided"] == NOT_PLAYED
    assert list(a["worlds"]) == list(sr.WORLD_KEYS)
    for world in sr.WORLDS:
        block = a["worlds"][world.key]
        assert (block["name"], block["hidden"]) == (world.name, list(world.hidden))
        assert list(block["trials"]) == PLAYED
        for answer in block["trials"].values():
            assert answer["answer"] in ("prediction", "decline")
            assert (answer["fix"] is not None) == (answer["answer"] == "prediction")
            assert set(answer["backed"]) <= set(answer["offered"])
    assert a["sha256"] == sr.digest(a["worlds"])
    assert a["inputs"]["hit_table_sha256"] == sr.hit_table_hash(day.paths.sessions_dir, SESSION)
    assert a["inputs"]["hit_table_rows"] == len(load_table(SESSION, sessions_dir=day.paths.sessions_dir).rows)


def test_the_all_three_world_gives_the_courts_own_answers(day: Day) -> None:
    """The control: with nothing hidden, the replay is the offline court again, answer for answer."""
    states = tr.read_states(day.paths.log, SESSION)
    both = day.answers["worlds"]["both"]["trials"]
    for trial in PLAYED:
        live = states[trial].decision
        assert live is not None and states[trial].decided_by == tr.CODE
        assert both[trial]["answer"] == live["kind"], trial
        if live["kind"] == "prediction":
            assert (both[trial]["fix"], both[trial]["column"], both[trial]["size"], both[trial]["gain_cm"]) == (
                live["fix"], live["column"], live["size"], live["gain_cm"]), trial
    assert day.answers["baseline"]["baseline_reproduces_frozen"] is True
    assert day.answers["baseline"]["tables_copy_exactly"] is True
    assert any(a["answer"] == "prediction" for a in both.values())  # the day has something to name
    e = day.scored.entry
    assert e["control_vs_court"] == {"same_answer": len(PLAYED), "of": len(PLAYED), "note": e["control_vs_court"]["note"]}


def test_a_hidden_sensors_numbers_are_never_the_reason_for_a_fix(day: Day) -> None:
    for world in sr.WORLDS:
        for trial, answer in day.answers["worlds"][world.key]["trials"].items():
            if answer["found_by"] == USUAL_SWING:
                assert answer["column"] not in world.hidden, (world.key, trial)
    # with the swing's every number hidden, only the ball's flight is left to go on
    for answer in day.answers["worlds"]["ball"]["trials"].values():
        assert answer["found_by"] in (None, *ss.FROM_THE_BALL)


def test_the_order_is_opened_only_after_every_answer_is_saved(day: Day) -> None:
    # The day's order file was out of reach while the answers were decided, and the script opened it once.
    assert day.answers_saved_when_order_read == [True]
    assert day.scored.decided_now is True
    assert any("They are never decided again" in line for line in day.said)


def test_the_trial_log_is_never_written(day: Day, script: ModuleType) -> None:
    script.run(day.paths, trials_over=True, out=quiet)
    assert day.paths.log.read_bytes() == day.log_before
    assert trial_log.verify_chain(day.paths.log) == day.answers["inputs"]["trial_log_lines"]


def test_the_score_is_the_answers_counted_against_the_order(day: Day) -> None:
    e, order = day.scored.entry, day.order
    faults = [t for t in PLAYED if order[t] in FAULT_CONDITIONS]
    assert [order[t] for t in PLAYED] == ["open", "late", "early", "normal"]
    assert (e["fault_trials"], e["trials_played"], e["label"], e["dry_run"]) == (len(faults), len(PLAYED), "REPLAYED",
                                                                               False)
    for world in sr.WORLD_KEYS:
        trials = day.answers["worlds"][world]["trials"]
        assert e["worlds"][world]["named_fault"]["right"] == sum(named_fault(order[t], trials[t]["fix"])
                                                               for t in faults), world
    assert [r["trial"] for r in e["trials"]] == PLAYED and [r["condition"] for r in e["trials"]] == [
        order[t] for t in PLAYED]
    assert e["trials_not_finished"] == NOT_PLAYED and e["trials_without_baseline"] == []
    assert e["order_commitment"]["status"] == "verified" and e["answers_sha256"] == day.answers["sha256"]
    assert e["hit_table_changed_since_decided"] is False and e["answers_not_counted"] == []
    assert (e["session"], e["script"], e["player"]) == (SESSION, "scripts/sensor_replay.py", day.answers["player"])


# ---- the answers file -----------------------------------------------------------------------------------

def test_a_second_run_decides_nothing_the_first_answers_stand(day: Day, script: ModuleType,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*_: Any, **__: Any) -> None:
        raise AssertionError("the trials were decided a second time")

    monkeypatch.setattr(script.sr, "replay", never)
    said: list[str] = []
    again = script.run(day.paths, trials_over=True, clock=Clock(), out=said.append)
    assert again.decided_now is False and any("nothing is decided again" in line for line in said)
    drop = ("scored_at",)
    assert ({k: v for k, v in again.entry.items() if k not in drop}
            == {k: v for k, v in day.scored.entry.items() if k not in drop})


def test_answers_changed_after_they_were_saved_are_refused(day: Day, script: ModuleType, tmp_path: Path,
                                                           capsys: pytest.CaptureFixture[str]) -> None:
    answers = day.answers
    path = sr.save_answers(tmp_path / "copy" / "answers.json", answers)
    assert sr.load_answers(path, SESSION) == answers and not list(path.parent.glob(".*"))  # no temporary file left
    assert sr.load_answers(tmp_path / "none.json", SESSION) is None
    with pytest.raises(sr.ReplayError, match="not a format-1 replay of session"):
        sr.load_answers(path, "2026-12-10-trial")
    fault = next(t for t in PLAYED if answers["worlds"]["ball"]["trials"][t]["answer"] == "prediction")
    answers["worlds"]["ball"]["trials"][fault]["fix"] = "contact_forward"
    path.write_text(json.dumps(answers), encoding="utf-8")
    with pytest.raises(sr.ReplayError, match="changed after they were written"):
        sr.load_answers(path, SESSION)
    results = tmp_path / "results.json"
    assert script.main(["--trials-over", "--answers", str(path), "--results", str(results)], paths=day.paths) == 1
    assert "changed after they were written" in capsys.readouterr().err and not results.exists()
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(sr.ReplayError, match="can't read the answers"):
        sr.load_answers(path, SESSION)


def test_the_answers_live_beside_the_trials_they_answer(script: ModuleType) -> None:
    real = script.answers_path_for(tr.TrialPaths(), "2026-12-09-trial")
    assert real.parts[-4:] == ("processed", "sensor-replay", "2026-12-09-trial", "answers.json")
    assert real.parent.parent.parent == tr.TrialPaths().trials_dir.parent
    dry = script.answers_path_for(tr.TrialPaths.dry(SESSION), SESSION)
    assert dry.is_relative_to(tr.DRY_ROOT / SESSION)  # a dry run's answers go when its folder goes


# ---- when it runs, and what it refuses ---------------------------------------------------------------------

def test_it_refuses_until_every_trial_is_finished(day: Day, script: ModuleType, tmp_path: Path,
                                                  capsys: pytest.CaptureFixture[str]) -> None:
    assert sr.trials_finished(day.paths, SESSION) == (PLAYED, NOT_PLAYED)
    other = tmp_path / "answers.json"
    with pytest.raises(script.NotFinished, match="16 of 20 trials in session .* aren't finished"):
        script.run(day.paths, answers_path=other, out=quiet)
    assert not other.exists()  # nothing was decided
    results = tmp_path / "results.json"
    assert script.main(["--answers", str(other), "--results", str(results)], paths=day.paths) == 2
    err = capsys.readouterr().err
    assert "Nothing was decided or written" in err and "--trials-over" in err
    assert not other.exists() and not results.exists()


def test_the_session_comes_from_the_trial_log_alone(script: ModuleType) -> None:
    def line(session: str, kind: str = "decline", **extra: Any) -> dict[str, Any]:
        return {"kind": kind, "trial": "T01", "session": session, **extra}

    assert script.trial_session([], "2026-12-09-trial") == "2026-12-09-trial"
    assert script.trial_session([line("a"), line("a", "trial_step"), line("m", mock=True)]) == "a"
    assert script.trial_session([line("a", "trial_step")]) == "a"  # a trial that only has its steps so far
    with pytest.raises(script.NotFinished, match="no trial has been run"):
        script.trial_session([{"kind": "prediction", "trial": None, "session": "a"}, line("b", "trial_order")])
    with pytest.raises(script.NotFinished, match="more than one session"):
        script.trial_session([line("a"), line("b")])


def test_a_changed_order_is_refused_and_the_answers_stay_saved(day: Day, script: ModuleType, tmp_path: Path,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    original = day.paths.order.read_text(encoding="utf-8")
    order = json.loads(original)
    a, b = next(t for t in order if order[t] == "late"), next(t for t in order if order[t] == "normal")
    order[a], order[b] = order[b], order[a]
    results = tmp_path / "results.json"
    try:
        day.paths.order.write_text(json.dumps(order), encoding="utf-8")
        with pytest.raises(TrialScoreError, match="does not match its commitment"):
            script.run(day.paths, trials_over=True, out=quiet)
        assert script.main(["--trials-over", "--results", str(results)], paths=day.paths) == 1
        assert "The answers are saved, but not scored" in capsys.readouterr().err
    finally:
        day.paths.order.write_text(original, encoding="utf-8")
    assert not results.exists() and sr.load_answers(day.scored.answers_path, SESSION) is not None


def test_no_hit_table_or_no_frozen_baseline_stops_the_replay(day: Day, tmp_path: Path) -> None:
    with pytest.raises(sr.ReplayError, match="no hit table for session"):
        sr.replay(tr.TrialPaths.dry(SESSION, root=tmp_path / "empty"), SESSION)
    with pytest.raises(sr.ReplayError, match="there is no frozen baseline"):
        sr.replay(replace(day.paths, baselines_dir=tmp_path / "no-baselines"), SESSION)


# ---- what it writes ---------------------------------------------------------------------------------------

def c1_script_writes(day: Day, script: ModuleType, results: Path) -> dict[str, Any]:
    """scripts/trial_report.py on the day's own log: writes c1 the way the first command does."""
    assert script.trial_report.main(["--log", str(day.paths.log), "--order", str(day.paths.order), "--session",
                                     SESSION, "--sessions-dir", str(day.paths.sessions_dir), "--results",
                                     str(results)]) == 0
    return json.loads(results.read_text(encoding="utf-8"))["c1"]


def test_it_waits_for_c1_then_writes_beside_it(day: Day, script: ModuleType, tmp_path: Path,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    results = tmp_path / "results.json"
    args = ["--trials-over", "--results", str(results)]
    assert script.main(args, paths=day.paths) == 0
    out = capsys.readouterr().out
    assert "sensor_replay not written yet: results.json has no scored c1 yet" in out
    assert "run scripts/trial_report.py first" in out and not results.exists()

    c1 = c1_script_writes(day, script, results)
    capsys.readouterr()
    assert script.main(args, paths=day.paths) == 0
    assert "wrote sensor_replay to" in capsys.readouterr().out
    written = json.loads(results.read_text(encoding="utf-8"))
    assert list(written) == ["c1", "sensor_replay"] and written["c1"] == c1  # c1 is untouched
    e = written["sensor_replay"]
    assert (e["label"], e["session"], e["dry_run"], e["script"]) == ("REPLAYED", SESSION, False,
                                                                    "scripts/sensor_replay.py")
    named = c1["named_fault"]
    assert (e["on_court"]["right"], e["on_court"]["of"], e["trials_played"]) == (named["right"], named["of"],
                                                                               c1["trials_played"])
    assert e["named_on_court"] == named["right"] and e["fault_trials"] == named["of"]
    assert {k: v for k, v in e.items() if k != "scored_at"} == {k: v for k, v in day.scored.entry.items()
                                                               if k != "scored_at"}
    assert results.read_text(encoding="utf-8").endswith("}\n")

    # c1 moves on (say a trial is scored differently): the entry beside it is not written over a different count
    stale = json.loads(results.read_text(encoding="utf-8"))
    stale["c1"]["named_fault"]["right"] += 1
    results.write_text(json.dumps(stale), encoding="utf-8")
    assert script.main(args, paths=day.paths) == 0
    assert "sensor_replay not written yet: c1 in results.json has" in capsys.readouterr().out
    assert json.loads(results.read_text(encoding="utf-8")) == stale


def test_a_dry_run_is_never_written(day: Day, script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture[str]) -> None:
    results = tmp_path / "results.json"
    c1_script_writes(day, script, results)  # c1 is there and matches, so only the dry run stands in the way
    before = results.read_text(encoding="utf-8")
    capsys.readouterr()
    assert script.main(["--trials-over", "--dry-run", "--results", str(results)], paths=day.paths) == 0
    assert "results.json not touched" in capsys.readouterr().out
    dry = replace(day.paths, dry_run=True)  # the folders blind_trial.py --dry-run works in
    entry = script.run(dry, trials_over=True, out=quiet).entry
    assert entry["dry_run"] is True and entry["result"].startswith("DRY RUN on made-up or old hits, not a result: ")
    assert "DRY RUN on made-up hits, not a result." in ss.ladder_svg(entry)
    assert script.main(["--trials-over", "--results", str(results)], paths=dry) == 0
    assert "results.json not touched" in capsys.readouterr().out
    # a trial log whose own lines say dry run, read from the real folders, is refused too
    monkeypatch.setattr(script, "run", lambda *_, **__: script.Scored(entry, day.scored.answers_path, False))
    assert script.main(["--trials-over", "--results", str(results)], paths=day.paths) == 1
    assert "a dry run never goes into results.json" in capsys.readouterr().err
    assert results.read_text(encoding="utf-8") == before
    assert script.main(["--trials-over", "--no-write", "--results", str(results)], paths=day.paths) == 0
    assert results.read_text(encoding="utf-8") == before


def test_the_report_and_the_ladder(day: Day, script: ModuleType, tmp_path: Path,
                                   capsys: pytest.CaptureFixture[str]) -> None:
    svg = tmp_path / "img" / "ladder.svg"
    assert script.main(["--trials-over", "--no-write", "--svg", str(svg)], paths=day.paths) == 0
    out = capsys.readouterr().out
    for words in ("ball only", "ball and skeleton", "ball and watch", "ball, skeleton and watch", "on court (C1)",
                  "adding the watch to the ball and the skeleton", "[the main comparison]",
                  f"the all-three world gave the court's answer on {len(PLAYED)} of {len(PLAYED)} trials",
                  "drew the ladder in", "results.json not touched"):
        assert words in out, words
    assert day.scored.entry["result"] in out and day.scored.entry["reading"] in out
    assert "CHECK FAILED" not in out
    text = svg.read_text(encoding="utf-8")
    assert text.startswith("<svg") and "What each sensor buys" in text and "DRY RUN" not in text

    said: list[str] = []
    odd = {**day.scored.entry, "hit_table_changed_since_decided": True, "answers_not_counted": ["T09"],
           "baseline": {"baseline_reproduces_frozen": False, "tables_copy_exactly": True},
           "code": {"commit": "0" * 40, "changed_files": ["services/coach/rules_fix.py"]}}
    script.report(odd, said.append)
    text = "\n".join(said)
    for words in ("CHECK FAILED: the baseline built again is the frozen one", "hit table has changed since",
                  "T09 has replay answers but C1 doesn't count it as played", "differed from its commit in 1 file"):
        assert words in text, words


def test_the_code_that_decided_is_stamped_with_its_commit(day: Day, script: ModuleType, tmp_path: Path) -> None:
    stamp, saved = script.code_version(), day.answers["code"]
    if stamp is None:  # no git here (the code unpacked from an archive, say): the answers say nothing, and say so
        assert saved is None
    else:
        assert re.fullmatch(r"[0-9a-f]{40}", stamp["commit"]) and saved["commit"] == stamp["commit"]
        assert saved["committed_at"] == stamp["committed_at"] and str(saved["committed_at"])[:2] == "20"
        assert isinstance(saved["changed_files"], list)
        assert all(f.startswith("services/") or f == "scripts/sensor_replay.py" for f in saved["changed_files"])
    assert script.code_version(tmp_path) is None  # not a repo: nothing to say, and no error
    assert day.scored.entry["code"] == saved  # the result carries the stamp of the code that decided
