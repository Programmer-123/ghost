"""A height-slope lock changes no prediction any more (coach/height_lock.py, coach/rules_fix.py, coach/tools.py).

The rule (docs/showcase/CLAIMS.md, C2): the slope fitted on the data days is reported only. The RULES height
model keeps the ASSUMED -0.3 with its AIM_K_SPREAD range: with no lock, with any lock the coach is handed, and
with a lock file left on disk that says it switched. The lock-reading code is left in place until after the
showcase, so the last tests here say what it still does. Everything runs on the MOCK hit table, in temporary
folders.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from coach import height_lock, trial_log
from coach.baseline import Baseline, Noise
from coach.baseline import for_table as baseline_for_table
from coach.baseline import save as save_baseline
from coach.height_lock import HeightLock, HeightLockError
from coach.hits import HitTable, load_mock
from coach.rules_fix import (
    AIM_K_SPREAD, ELEV_MODELS, _height_candidates, ball_model, change_for, hit_prediction, judge, predict_change,
    smallest_fix,
)
from coach.tests.test_blind_trials import LATE, NORMAL, blind_tools, call, clock, real_trial
from coach.tests.test_rules_fix_contact_face import measured, shaped_table
from coach.tools import CONDITION_WORDS, PREDICTIONS_FILE, BlindTrialError, CoachTools, ToolContext

ASSUMED, ASSUMED_BASIS = ELEV_MODELS["forearm_roll_deg"]
DATA_DAYS = ("2026-12-05-data1", "2026-12-06-data2")
QUIET = Noise(0.05, "ASSUMED", "a quiet player, for the test")
ROLL = "forearm_roll_deg"
NO_FILES = dict(vision=False, analysis=False, own_swing=False)  # nothing else a context looks for on disk


def lock(switched: bool = True, slope: float | None = -0.6, interval: tuple[float, float] | None = (-0.8, -0.45),
         **kw: Any) -> HeightLock:
    base = dict(player="player1", sessions=DATA_DAYS, locked_at="2026-12-06T21:10:00+00:00", switched=switched,
                why="its 80% interval excludes the ASSUMED -0.3" if switched else "its 80% interval includes it",
                assumed_slope=ASSUMED, slope=slope, interval80=interval, hits=187, blocks=18, draws=10_000,
                seed=20261206, code_sha12="0123456789ab")
    return HeightLock(**{**base, **kw})


KEPT = lock(switched=False, slope=-0.28, interval=(-0.36, -0.21))
FITTED = lock()  # says it switched to -0.6: under the dropped rule this one changed the height model
UNSURE = lock(slope=-0.05, interval=(-0.2, 0.1))  # says it switched, to an interval that reaches zero
UP = lock(slope=0.2, interval=(0.1, 0.3))  # says it switched, to the other sign
FLAT = lock(slope=0.0, interval=(-0.1, 0.1))  # says it switched, to a slope of exactly nothing
LOCKS = {"a lock that kept -0.3": KEPT, "a lock that says it switched": FITTED, "one that reaches zero": UNSURE,
         "one with the other sign": UP, "one with a slope of nothing": FLAT}
ANY_LOCK = pytest.mark.parametrize("height", list(LOCKS.values()), ids=list(LOCKS))


def plain(x: Any) -> Any:
    """A result with its numpy arrays as tuples, so two results can be compared exactly (==, not about)."""
    if isinstance(x, np.ndarray):
        return tuple(float(v) for v in x.ravel())
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def real_copy(table: HitTable, session: str = "2026-12-07-data9-syn") -> HitTable:
    rows = copy.deepcopy(table.rows)
    for r in rows:
        r["session"] = session
    return HitTable(session=session, rows=rows, source="test", mock=False, geometry=table.geometry,
                    geometry_label="MEASURED", player=table.player)


def frozen(**kw: Any) -> Baseline:
    """The MOCK baseline as a real player's frozen one, so the tools find it (and a lock file) on disk."""
    return Baseline(**{**baseline_for_table(load_mock()).__dict__, "mock": False, "sessions": DATA_DAYS, **kw})


@pytest.fixture(scope="module")
def high() -> HitTable:
    """The MOCK table with every hit on line and 30 cm too high: the height rule's case."""
    return shaped_table(0.0, +0.3)


Ask = Callable[["HeightLock | None"], Any]


@pytest.fixture(scope="module")
def questions(high: HitTable) -> list[tuple[str, Ask, Any]]:
    """(what is asked, the call given a lock, its answer with no lock), worked out once. The fix finder on the
    height rule's case, the MOCK table's late block and an aim error, so the height rule, the fault rules and the
    aim rules are all in play; then the height rule alone, and one change's prediction and judgement."""
    base = baseline_for_table(load_mock())
    aim, mock, rows, change = shaped_table(+3.0, 0.0), load_mock(), high.rows[:8], change_for("close_face", 6)
    asks: dict[str, Ask] = {
        "the fix finder, too high": lambda h: smallest_fix(high, rows, baseline=base, noise=QUIET, height=h),
        "the fix finder, late": lambda h: smallest_fix(mock, mock.rows[8:16], baseline=base, noise=QUIET, height=h),
        "the fix finder, off line": lambda h: smallest_fix(aim, aim.rows[:8], baseline=base, noise=QUIET, height=h),
        "the height rule": lambda h: _height_candidates(high, rows, h),
        "one change's prediction": lambda h: predict_change(high, rows, change, noise=QUIET, height=h),
        "one change's judgement": lambda h: judge(high, rows, change, noise=QUIET, height=h),
    }
    return [(name, ask, plain(ask(None))) for name, ask in asks.items()]


# ---- no lock reaches a prediction -----------------------------------------------------------------------

def test_the_assumed_model_is_still_the_hackathons_number() -> None:
    assert ASSUMED == -0.3 and AIM_K_SPREAD == 0.5
    assert ball_model(ROLL) == (0.0, ASSUMED, ASSUMED_BASIS) and ASSUMED_BASIS.startswith("ASSUMED")
    assert height_lock.COLUMN == ROLL


@ANY_LOCK
def test_no_lock_passes_the_gate_or_changes_the_ball_model(height: HeightLock) -> None:
    for column in (height_lock.COLUMN, "hand_vs_front_foot_m", "elbow_deg"):
        assert height_lock.fitted(height, column) is None
        assert height_lock.fitted(None, column) is None
        assert ball_model(column, height) == ball_model(column)
    assert ball_model(ROLL, height) == (0.0, ASSUMED, ASSUMED_BASIS)


@ANY_LOCK
def test_one_hits_prediction_is_the_old_arithmetic_exactly_whatever_the_lock(high: HitTable,
                                                                             height: HeightLock) -> None:
    row = measured(high)[0]
    elev = row["launch_elev_deg"]
    p = hit_prediction(high, row, change_for("close_face", 10), height=height)
    # the same expressions the code had before any lock existed, compared exactly
    for name, scale in (("low_k", 1 - AIM_K_SPREAD), ("mid_k", 1.0), ("high_k", 1 + AIM_K_SPREAD)):
        assert p[name]["launch_elev_deg"] == elev + ASSUMED * scale * 10.0
        assert p[name]["k"] == ASSUMED * scale
    assert p["basis"] == ASSUMED_BASIS
    for fix in ("close_face", "open_face"):
        change = change_for(fix, 10)
        assert plain(hit_prediction(high, row, change, height=height)) == plain(hit_prediction(high, row, change))


@ANY_LOCK
def test_the_fix_finder_and_the_logged_numbers_are_unchanged_whatever_the_lock(questions: list[tuple[str, Ask, Any]],
                                                                              height: HeightLock) -> None:
    for name, ask, with_no_lock in questions:
        assert plain(ask(height)) == with_no_lock, name


def test_those_questions_offer_roll_changes_so_the_test_above_bites(questions: list[tuple[str, Ask, Any]]) -> None:
    answers = {name: answer for name, _, answer in questions}
    for name in ("the fix finder, too high", "the fix finder, late"):
        roll = [c for c in answers[name]["candidates"] if c["column"] == ROLL]
        assert roll and all(c["basis"] == ASSUMED_BASIS for c in roll), name
    assert [c["fix"] for c in answers["the height rule"]] == ["close_face"]
    assert answers["one change's prediction"]["basis"] == ASSUMED_BASIS


def test_the_height_rule_is_sized_and_ranged_at_the_assumed_slope_whatever_the_lock(high: HitTable) -> None:
    """The tests above bite: a roll change is offered, and its size and words come from -0.3, not from the lock."""
    handed, = _height_candidates(high, high.rows, FITTED)
    assert handed["fix"] == "close_face"  # too high, and more roll lowers the launch
    assert handed["size"] == abs(handed["height_error_deg"] / ASSUMED)  # under the dropped rule: / -0.6, half of it
    found = smallest_fix(high, high.rows, noise=QUIET, height=FITTED)
    c = next(c for c in found["candidates"] if c["column"] == ROLL)
    assert c["basis"] == ASSUMED_BASIS and c["gain"]["low"] < c["gain"]["mid"] < c["gain"]["high"]
    assert found["recommended"] is not None and found["recommended"]["fix"] == "close_face"
    # a lock whose interval reaches zero backed no roll change under the dropped rule; now it changes nothing
    assert plain(smallest_fix(high, high.rows, noise=QUIET, height=UNSURE)) == plain(found)
    # and a lock with a slope of nothing can't remove the height rule's change
    assert plain(_height_candidates(high, high.rows, FLAT)) == plain([handed])


# ---- a lock file left on disk ---------------------------------------------------------------------------

def roll_models(result: dict[str, Any]) -> list[str]:
    return [c["model"] for c in result["candidates"] if c["changes"] == ROLL and c.get("model")]


def test_a_lock_file_on_disk_that_says_switched_changes_no_fix(tmp_path: Path, high: HitTable) -> None:
    """The stray file: a lock written the way `height_lock.save` writes it, saying switched, beside the baseline."""
    base = frozen(miss_sd_m=0.03)
    with_file, without = tmp_path / "with-lock-file", tmp_path / "no-lock-file"
    for d in (with_file, without):
        save_baseline(base, d)
    path = height_lock.save(FITTED, with_file)
    assert json.loads(path.read_text(encoding="utf-8"))["switched"] is True
    on_disk = height_lock.load("player1", with_file)
    assert on_disk == FITTED and on_disk.switched and height_lock.load("player1", without) is None

    # the fix finder, handed the lock read from that file: the same candidates, sizes and ranges
    mock = load_mock()
    offered = []
    for table, rows in ((high, high.rows[:8]), (mock, mock.rows[8:16])):
        none = smallest_fix(table, rows, baseline=base, noise=QUIET)
        read = smallest_fix(table, rows, baseline=base, noise=QUIET, height=on_disk)
        assert plain(read) == plain(none)
        for a, b in zip(read["candidates"], none["candidates"], strict=True):
            assert (a["fix"], a["column"], a["size"], a["backed"]) == (b["fix"], b["column"], b["size"], b["backed"])
            assert a["gain"] == b["gain"] and a["measured_range"] == b["measured_range"] and a["basis"] == b["basis"]
        assert plain(read["recommended"]) == plain(none["recommended"])
        offered += [c for c in read["candidates"] if c["column"] == ROLL]
    assert offered and all(c["basis"] == ASSUMED_BASIS for c in offered), "the test bites: a roll change was offered"

    # the coach's tools, which find the baseline and the lock file by themselves
    table = real_copy(high)
    ids = [r["hit_id"] for r in table.rows[:8]]
    answers = {}
    for name, d in (("file", with_file), ("none", without)):
        ctx = ToolContext(table=table, baselines_dir=d, trials_dir=d / "trials", players_dir=d / "players",
                          blind=False, **NO_FILES)
        assert ctx.height_lock == (FITTED if name == "file" else None)  # the file is still read, and that is all
        tools = CoachTools(ctx)
        answers[name] = {"find_smallest_fix": call(tools, "find_smallest_fix", hit_ids=ids),
                         "simulate": call(tools, "simulate", hit_id=ids[0], change="close_face", size=6.0)}
    assert answers["file"] == answers["none"]
    found = answers["file"]["find_smallest_fix"]
    assert roll_models(found) == [ASSUMED_BASIS] and found["recommended"]["fix"] == "close_face"
    assert answers["file"]["simulate"]["model"] == ASSUMED_BASIS


def a_blind_trial(make: Callable[[str], CoachTools]) -> dict[str, Any]:
    """One trial's fix search, simulation and picture, then a second trial's fix search in its own conversation."""
    tools = make("t01")
    tools.ctx.pin_trial("T01")  # one conversation is one trial; the second trial gets its own below
    out = {"T01": call(tools, "find_smallest_fix", hit_ids=NORMAL)}
    out["simulate"] = call(tools, "simulate", hit_id=NORMAL[0], change="close_face", size=6.0)
    out["show"] = call(tools, "show", view="wall", hit_id=NORMAL[0], caption="Roll the forearm over",
                       fix="close_face", size=6.0)
    out["T02"] = call(make("t02"), "find_smallest_fix", hit_ids=LATE[:5])
    return out


def assumed_throughout(trial: dict[str, Any]) -> None:
    assert trial["simulate"]["model"] == ASSUMED_BASIS
    for name in ("T01", "T02"):
        assert all(m == ASSUMED_BASIS for m in roll_models(trial[name]))
        assert not CONDITION_WORDS.search(json.dumps(trial[name]))
    assert roll_models(trial["T01"]) + roll_models(trial["T02"]), "the test bites: a roll change was offered"


def test_a_blind_trials_predictions_are_the_same_whatever_lock_the_coach_is_handed(tmp_path: Path) -> None:
    """The same trial with no lock, a lock that kept -0.3 and two locks that say they switched."""
    base = baseline_for_table(load_mock())
    results = {}
    for name, height in (("none", None), ("kept", KEPT), ("switched", FITTED), ("the other sign", UP)):
        folder = tmp_path / name.replace(" ", "-")
        results[name] = a_blind_trial(
            lambda sub: blind_tools(folder / sub, base, table=real_trial(), height_lock=height))  # noqa: B023
    for name, out in results.items():
        assert out == results["none"], name
    assumed_throughout(results["none"])


def test_a_blind_trial_predicts_the_same_with_a_switched_lock_file_beside_its_baseline(tmp_path: Path) -> None:
    """The stray file in a blind trial: the tools find the baseline and the lock file by themselves."""
    results = {}
    for name in ("none", "file"):
        folder = tmp_path / name
        save_baseline(frozen(), folder)
        if name == "file":
            height_lock.save(FITTED, folder)

        def make(sub: str, folder: Path = folder) -> CoachTools:
            return CoachTools(ToolContext(table=real_trial(), baselines_dir=folder, trials_dir=folder / sub / "trials",
                                          players_dir=folder / sub / "players", clock=clock, **NO_FILES))
        probe = make("probe")
        assert probe.ctx.blind and probe.height == (FITTED if name == "file" else None)
        results[name] = a_blind_trial(make)
    assert results["file"] == results["none"]
    assumed_throughout(results["file"])


def test_a_logged_prediction_carries_the_assumed_basis_into_the_trial_log_whatever_the_lock(tmp_path: Path,
                                                                                           high: HitTable) -> None:
    table = real_copy(high)
    base = baseline_for_table(load_mock())
    quiet = Baseline(**{**base.__dict__, "miss_sd_m": 0.03})
    ids = [r["hit_id"] for r in table.rows[:8]]
    lines = {}
    for name, height in (("none", None), ("switched", FITTED)):
        ctx = ToolContext(table=table, baseline=quiet, height_lock=height, trials_dir=tmp_path / name / "trials",
                          players_dir=tmp_path / name / "players", blind=False, **NO_FILES)
        tools = CoachTools(ctx)
        rec = call(tools, "find_smallest_fix", hit_ids=ids)["recommended"]
        assert rec is not None and rec["fix"] == "close_face"
        logged = call(tools, "log_prediction", hit_ids=ids, fix=rec["fix"], size=rec["size"]["value"],
                      hypothesis="Rolling the forearm over should bring the ball down to the target")
        line = next(e for e in trial_log.read_log(tmp_path / name / "trials" / PREDICTIONS_FILE)
                    if e["id"] == logged["prediction_id"])
        assert line["model"] == ASSUMED_BASIS and line["basis"] == "RULES, not learned"
        lines[name] = {k: v for k, v in line.items() if k not in ("id", "time", "hash")}  # the line's own stamp
    assert lines["switched"] == lines["none"]  # the fix, its size, the gain and its ranges: all as with no lock


# ---- what is left of the lock: its file, and the two places that still read it --------------------------

def test_the_leftover_locks_own_words_are_as_they_were_and_no_prediction_carries_them(high: HitTable) -> None:
    basis = FITTED.basis()
    assert basis.startswith("FITTED")
    assert "lowers the launch 0.6 degrees" in basis and "187 drives in 18 blocks" in basis
    assert "80% interval -0.8 to -0.45 degrees" in basis and "ASSUMED 0.3 degrees" in basis
    assert "raises the launch 0.2 degrees" in UP.basis()
    assert FITTED.sweep() == (-0.45, -0.6, -0.8) and UNSURE.sweep() == (0.1, -0.05, -0.2)
    with pytest.raises(HeightLockError, match="kept the ASSUMED slope"):
        KEPT.sweep()
    for text in (basis, UP.basis(), UNSURE.basis()):
        assert not CONDITION_WORDS.search(text)
    change = change_for("close_face", 5)
    assert hit_prediction(high, measured(high)[0], change, height=FITTED)["basis"] == ASSUMED_BASIS
    assert predict_change(high, high.rows, change, noise=QUIET, height=FITTED)["basis"] == ASSUMED_BASIS


def test_the_lock_file_is_still_written_once_and_read_back(tmp_path: Path) -> None:
    assert height_lock.load("player1", tmp_path) is None
    path = height_lock.save(FITTED, tmp_path)
    assert path == tmp_path / "player1.height-slope.json" and height_lock.load("player1", tmp_path) == FITTED
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["switched"] is True and saved["interval80"] == [-0.8, -0.45]
    assert saved["deadline"].startswith("2026-12-06T21:30")
    with pytest.raises(HeightLockError, match="written once"):
        height_lock.save(KEPT, tmp_path)
    assert height_lock.load("player1", tmp_path) == FITTED
    other = tmp_path / "kept"
    height_lock.save(KEPT, other)
    assert height_lock.load("player1", other) == KEPT and "kept the ASSUMED slope -0.3" in KEPT.describe()


def test_a_lock_file_that_cannot_be_read_is_still_an_error_never_no_lock(tmp_path: Path) -> None:
    path = height_lock.lock_path("player1", tmp_path)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(HeightLockError, match="not a height-slope lock"):
        height_lock.load("player1", tmp_path)
    path.write_text(json.dumps({**FITTED.to_json(), "format": 99}), encoding="utf-8")
    with pytest.raises(HeightLockError, match="format"):
        height_lock.load("player1", tmp_path)
    path.write_text(json.dumps({**FITTED.to_json(), "player": "ref1"}), encoding="utf-8")
    with pytest.raises(HeightLockError, match="is for ref1"):
        height_lock.load("player1", tmp_path)
    with pytest.raises(HeightLockError):
        lock(switched=True, slope=None, interval=None)
    with pytest.raises(HeightLockError):
        height_lock.lock_path("../elsewhere", tmp_path)


def test_the_dropped_rules_sunday_times_are_left_as_they_were() -> None:
    assert height_lock.DEADLINE == datetime(2026, 12, 6, 21, 30, tzinfo=timezone.utc)
    assert height_lock.LOCK_OPENS == datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc)
    assert height_lock.DEADLINE.strftime("%a") == "Sun"


def test_the_tools_still_find_a_lock_file_only_beside_a_baseline_they_found_themselves(tmp_path: Path) -> None:
    saved = frozen()
    save_baseline(saved, tmp_path)
    height_lock.save(FITTED, tmp_path)
    kw = dict(trials_dir=tmp_path / "t", players_dir=tmp_path / "p", **NO_FILES)
    real = real_copy(load_mock())
    found = ToolContext(table=real, baselines_dir=tmp_path, **kw)
    assert found.height_lock == FITTED and CoachTools(found).height == FITTED
    # handed its baseline (every other test, and a dry run): no lock unless it is handed one too
    assert ToolContext(table=real, baseline=saved, baselines_dir=tmp_path, **kw).height_lock is None
    assert ToolContext(table=real, baseline=saved, height_lock=KEPT, **kw).height_lock == KEPT
    assert ToolContext(table=real, baselines_dir=tmp_path, height_lock=None, **kw).height_lock is None
    # the MOCK table never gets one: its numbers are made up
    assert ToolContext(table=load_mock(), baselines_dir=tmp_path, **kw).height_lock is None
    assert height_lock.for_table(load_mock(), tmp_path) is None and height_lock.for_table(real, tmp_path) == FITTED


def test_a_lock_file_that_cannot_be_read_still_stops_the_coach(tmp_path: Path) -> None:
    """Left from the dropped rule. It can change no prediction, and moving or deleting the file clears it."""
    save_baseline(frozen(), tmp_path)
    path = height_lock.lock_path("player1", tmp_path)
    path.write_text("{not json", encoding="utf-8")
    kw = dict(baselines_dir=tmp_path, trials_dir=tmp_path / "t", players_dir=tmp_path / "p", **NO_FILES)
    with pytest.raises(BlindTrialError, match="not a height-slope lock"):  # the trial runner reports these
        ToolContext(table=real_trial(), **kw)
    with pytest.raises(HeightLockError, match="not a height-slope lock"):
        ToolContext(table=real_copy(load_mock()), blind=False, **kw)
    assert ToolContext(table=load_mock(), blind=False, **kw).height_lock is None  # MOCK never reads it
    path.unlink()
    assert ToolContext(table=real_trial(), **kw).height_lock is None
    assert ToolContext(table=real_copy(load_mock()), blind=False, **kw).height_lock is None


def test_the_trial_runners_ready_check_names_a_stray_lock_file_and_says_no_lock_is_used(tmp_path: Path) -> None:
    from coach import trial_run as tr
    from coach.tests.test_trial_run import SESSION, setup

    paths, _ = setup(tmp_path)
    assert tr.preflight(paths, SESSION, offline=True) == []  # no lock file at all: the normal case
    height_lock.save(FITTED, paths.baselines_dir)
    assert tr.preflight(paths, SESSION, offline=True) == []  # a stray one the coach can start with changes nothing
    path = height_lock.lock_path("player1", paths.baselines_dir)
    clear_it = "No lock is used any more (docs/showcase/CLAIMS.md, C2): move or delete the file"
    path.write_text(json.dumps(lock(sessions=(*DATA_DAYS, SESSION)).to_json()), encoding="utf-8")
    assert [p for p in tr.preflight(paths, SESSION, offline=True) if "lock" in p] == [
        f"a leftover height-slope lock file names {SESSION} itself, and the coach stops a blind trial on that. "
        f"{clear_it}"]
    path.write_text("{not json", encoding="utf-8")
    problem, = [p for p in tr.preflight(paths, SESSION, offline=True) if "lock" in p]
    assert problem.startswith("a leftover height-slope lock file stops the coach: ") and problem.endswith(clear_it)
    assert "not a height-slope lock this code can read" in problem
    path.unlink()
    assert tr.preflight(paths, SESSION, offline=True) == []


def test_a_blind_trial_still_refuses_a_lock_that_names_the_trial_session(tmp_path: Path) -> None:
    base = baseline_for_table(load_mock())
    trial = real_trial()
    with pytest.raises(BlindTrialError, match="names this trial session") as refused:
        blind_tools(tmp_path, base, table=trial, height_lock=lock(sessions=(*DATA_DAYS, trial.session)))
    assert "No lock is used any more" in str(refused.value) and "move or delete the file" in str(refused.value)
    assert blind_tools(tmp_path, base, table=trial, height_lock=FITTED).height == FITTED
