"""The height-slope lock and the switch rule on the RULES fix finder (coach/height_lock.py, coach/rules_fix.py).

The rule: with no lock, or a lock that kept the ASSUMED slope, every prediction is exactly as it was. Only a
lock that switched changes one thing, the forearm-roll height model: its slope becomes the FITTED one and its
range the slope's own 80% interval. The switch is one-sided: scripts/physics_check.py writes a lock that
switched only when the whole interval is steeper than -0.3, and a shallower fit is locked as "kept".
Everything here runs on the MOCK hit table, in temporary folders.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from coach import height_lock
from coach import physics_check as pc
from coach.baseline import Baseline, Noise
from coach.baseline import for_table as baseline_for_table
from coach.baseline import save as save_baseline
from coach.height_lock import HeightLock, HeightLockError
from coach.hits import HitTable, load_mock
from coach.rules_fix import (
    AIM_K_SPREAD, ELEV_MODELS, _height_candidates, ball_model, change_for, hit_prediction, judge, predict_change,
    smallest_fix,
)
from coach.tests.test_blind_trials import LATE, NORMAL, blind_tools, call, real_trial
from coach.tests.test_physics_check import exact
from coach.tests.test_physics_check import table as made_table
from coach.tests.test_rules_fix_contact_face import measured, shaped_table
from coach.tools import CONDITION_WORDS, PREDICTIONS_FILE, BlindTrialError, CoachTools, ToolContext
from coach import trial_log

ASSUMED = ELEV_MODELS["forearm_roll_deg"][0]
DATA_DAYS = ("2026-12-05-data1", "2026-12-06-data2")
QUIET = Noise(0.05, "ASSUMED", "a quiet player, for the test")


def lock(switched: bool = True, slope: float | None = -0.6, interval: tuple[float, float] | None = (-0.8, -0.45),
         **kw: Any) -> HeightLock:
    base = dict(player="player1", sessions=DATA_DAYS, locked_at="2026-12-06T21:10:00+00:00", switched=switched,
                why=("its whole 80% interval is steeper than the ASSUMED -0.3" if switched
                     else "the fitted slope's 80% interval includes it"),
                assumed_slope=ASSUMED, slope=slope, interval80=interval, hits=187, blocks=18, draws=10_000,
                seed=20261206, code_sha12="0123456789ab")
    return HeightLock(**{**base, **kw})


KEPT = lock(switched=False, slope=-0.28, interval=(-0.36, -0.21))
# What the rule locks for a fit shallower than -0.3: the fit stays on record, and the ASSUMED slope stays in use.
KEPT_SHALLOWER = lock(switched=False, slope=-0.12, interval=(-0.18, -0.06), why="the fitted slope is shallower than it")
NOT_SWITCHED = (None, KEPT, KEPT_SHALLOWER)
NOT_SWITCHED_IDS = ["no lock", "a lock that kept -0.3", "a lock that kept -0.3 over a shallower fit"]
FITTED = lock()


def plain(x: Any) -> Any:
    """A result with its numpy arrays as tuples, so two results can be compared exactly (==, not about)."""
    if isinstance(x, np.ndarray):
        return tuple(float(v) for v in x.ravel())
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


@pytest.fixture(scope="module")
def high() -> HitTable:
    """The MOCK table with every hit on line and 30 cm too high: the height rule's case."""
    return shaped_table(0.0, +0.3)


# ---- no lock, or a lock that kept -0.3: exactly unchanged ---------------------------------------------

def test_the_assumed_model_is_still_the_hackathons_number() -> None:
    assert ASSUMED == -0.3 and AIM_K_SPREAD == 0.5
    for height in NOT_SWITCHED:
        k_aim, k_elev, basis = ball_model("forearm_roll_deg", height)
        assert (k_aim, k_elev) == (0.0, ASSUMED) and basis.startswith("ASSUMED")
        assert basis == ELEV_MODELS["forearm_roll_deg"][1]


@pytest.mark.parametrize("height", NOT_SWITCHED, ids=NOT_SWITCHED_IDS)
def test_without_a_switch_one_hits_prediction_is_the_old_arithmetic_exactly(high: HitTable, height) -> None:
    row = measured(high)[0]
    elev = row["launch_elev_deg"]
    p = hit_prediction(high, row, change_for("close_face", 10), height=height)
    # the same expressions the code had before the lock existed, compared exactly
    for name, scale in (("low_k", 1 - AIM_K_SPREAD), ("mid_k", 1.0), ("high_k", 1 + AIM_K_SPREAD)):
        assert p[name]["launch_elev_deg"] == elev + ASSUMED * scale * 10.0
        assert p[name]["k"] == ASSUMED * scale
    assert p["basis"].startswith("ASSUMED")
    assert plain(p) == plain(hit_prediction(high, row, change_for("close_face", 10)))


def test_without_a_switch_the_fix_finder_and_the_logged_prediction_are_unchanged(high: HitTable) -> None:
    base = baseline_for_table(load_mock())
    for table, rows in ((high, high.rows), (load_mock(), load_mock().rows[8:16])):
        before = plain(smallest_fix(table, rows, baseline=base, noise=QUIET))
        for height in NOT_SWITCHED:
            assert plain(smallest_fix(table, rows, baseline=base, noise=QUIET, height=height)) == before
    change = change_for("close_face", 6)
    before = plain(predict_change(high, high.rows, change, noise=QUIET))
    judged = plain(judge(high, high.rows, change, noise=QUIET))
    for height in NOT_SWITCHED:
        assert plain(predict_change(high, high.rows, change, noise=QUIET, height=height)) == before
        assert plain(judge(high, high.rows, change, noise=QUIET, height=height)) == judged


def locked_from(slopes: list[float]) -> HeightLock:
    """The lock `--lock` would write for made-up drives lying exactly on these per-block slopes."""
    sunday = lambda: datetime(2026, 12, 6, 21, 0, tzinfo=timezone.utc)  # noqa: E731
    return pc.lock_from(pc.check([made_table(exact(slopes))], clock=sunday), clock=sunday)


def test_only_a_fit_wholly_steeper_than_the_assumed_slope_makes_a_lock_that_switches() -> None:
    steeper = locked_from([-0.45, -0.55] * 4)
    assert steeper.switched and steeper.sweep() == (-0.475, -0.5, -0.525)  # every slope it flies is below -0.3
    assert all(k < ASSUMED for k in steeper.sweep()) and "is steeper than the ASSUMED -0.3" in steeper.why
    assert ball_model("forearm_roll_deg", steeper)[1] == -0.5
    kept = {"includes -0.3": [-0.25, -0.35] * 4, "shallower": [-0.1, -0.2] * 4, "reaches zero": [-0.05, +0.05] * 4,
            "the other sign": [+0.35, +0.45] * 4}
    for name, slopes in kept.items():
        got = locked_from(slopes)
        assert got.switched is False and got.slope is not None, name  # the fit is on record, and not used
        assert height_lock.fitted(got, "forearm_roll_deg") is None, name
        assert ball_model("forearm_roll_deg", got) == ball_model("forearm_roll_deg"), name
        assert got.why.startswith("keep the ASSUMED -0.3") and not CONDITION_WORDS.search(got.why), name
    assert "shallower than it" in locked_from(kept["shallower"]).why


# ---- a lock that switched ---------------------------------------------------------------------------

def test_a_switched_lock_flies_the_fitted_slope_and_the_ends_of_its_interval(high: HitTable) -> None:
    row = measured(high)[0]
    elev = row["launch_elev_deg"]
    p = hit_prediction(high, row, change_for("close_face", 10), height=FITTED)
    assert [p[k]["k"] for k in ("low_k", "mid_k", "high_k")] == [-0.45, -0.6, -0.8]  # nearer zero, fitted, further
    assert p["mid_k"]["launch_elev_deg"] == pytest.approx(elev - 6.0)
    assert p["low_k"]["launch_elev_deg"] == pytest.approx(elev - 4.5)
    assert p["high_k"]["launch_elev_deg"] == pytest.approx(elev - 8.0)
    assert p["mid_k"]["launch_dir_deg"] == p["launch_dir_now_deg"]  # still height only
    opened = hit_prediction(high, row, change_for("open_face", 10), height=FITTED)
    assert opened["mid_k"]["launch_elev_deg"] == pytest.approx(elev + 6.0)


def test_the_basis_says_fitted_with_its_hits_blocks_and_interval(high: HitTable) -> None:
    basis = ball_model("forearm_roll_deg", FITTED)[2]
    assert basis.startswith("FITTED")
    assert "lowers the launch 0.6 degrees" in basis and "187 drives in 18 blocks" in basis
    assert "80% interval -0.8 to -0.45 degrees" in basis and "ASSUMED 0.3 degrees" in basis
    assert hit_prediction(high, measured(high)[0], change_for("close_face", 5), height=FITTED)["basis"] == basis
    assert predict_change(high, high.rows, change_for("close_face", 5), noise=QUIET, height=FITTED)["basis"] == basis
    # The rule never writes the next two locks (it switches only for a steeper fit). A lock is still only a
    # file, so the reader's wording and arithmetic are checked for any slope one could hold.
    up = lock(slope=0.2, interval=(0.1, 0.3)).basis()
    assert "raises the launch 0.2 degrees" in up
    for text in (basis, up, lock(slope=-0.05, interval=(-0.2, 0.1)).basis()):
        assert not CONDITION_WORDS.search(text), "a blind trial would withhold a tool result with this text"


def test_only_the_forearm_roll_height_model_changes(high: HitTable) -> None:
    table = shaped_table(+3.0, 0.0)  # an aim error, so the aim rules fire
    row = measured(table)[0]
    for fix, size in (("contact_forward", 0.05), ("turn_shoulders_less", 4.0)):
        change = change_for(fix, size)
        assert plain(hit_prediction(table, row, change, height=FITTED)) == plain(hit_prediction(table, row, change))
    assert ball_model("hand_vs_front_foot_m", FITTED) == ball_model("hand_vs_front_foot_m")
    assert ball_model("elbow_deg", FITTED) is None
    aim_only = [c for c in smallest_fix(table, table.rows, noise=QUIET, height=FITTED)["candidates"]
                if c["column"] != "forearm_roll_deg"]
    same = [c for c in smallest_fix(table, table.rows, noise=QUIET)["candidates"] if c["column"] != "forearm_roll_deg"]
    assert plain(aim_only) == plain(same) and aim_only


def test_the_height_rule_sizes_its_change_with_the_fitted_slope(high: HitTable) -> None:
    assumed, = _height_candidates(high, high.rows)
    fitted, = _height_candidates(high, high.rows, FITTED)
    assert assumed["fix"] == fitted["fix"] == "close_face"  # too high, and both slopes say more roll lowers it
    assert fitted["size"] == pytest.approx(assumed["size"] * ASSUMED / -0.6)  # twice the slope, half the change
    found = smallest_fix(high, high.rows, noise=QUIET, height=FITTED)
    c = next(c for c in found["candidates"] if c["column"] == "forearm_roll_deg")
    assert c["basis"].startswith("FITTED") and c["gain"]["low"] < c["gain"]["mid"] < c["gain"]["high"]


def test_a_fitted_interval_that_includes_zero_backs_no_change_in_roll(high: HitTable) -> None:
    """Not a lock the rule writes: a fit this shallow keeps -0.3 (test_only_a_fit_wholly_steeper...). If a lock
    file ever said so anyway, the coach would decline a change in roll, and never divide by zero."""
    unsure = lock(slope=-0.05, interval=(-0.2, 0.1))
    assert unsure.sweep() == (0.1, -0.05, -0.2)
    found = smallest_fix(high, high.rows, noise=QUIET, height=unsure)
    roll = [c for c in found["candidates"] if c["column"] == "forearm_roll_deg"]
    assert roll and all(not c["backed"] and c["gain"]["low"] <= 0 for c in roll)
    assert found["recommended"] is None  # the data can't show roll moves the launch, so the coach declines
    assert _height_candidates(high, high.rows, lock(slope=0.0, interval=(-0.1, 0.1))) == []  # and never divides by zero


# ---- the lock file ---------------------------------------------------------------------------------

def test_the_lock_is_written_once_and_read_back(tmp_path: Path) -> None:
    assert height_lock.load("player1", tmp_path) is None
    path = height_lock.save(FITTED, tmp_path)
    assert path == tmp_path / "player1.height-slope.json" and height_lock.load("player1", tmp_path) == FITTED
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["switched"] is True and saved["interval80"] == [-0.8, -0.45] and saved["deadline"].startswith("2026-12-06T21:30")
    with pytest.raises(HeightLockError, match="written once"):
        height_lock.save(KEPT, tmp_path)
    assert height_lock.load("player1", tmp_path) == FITTED
    other = tmp_path / "kept"
    height_lock.save(KEPT, other)
    assert height_lock.load("player1", other) == KEPT and "kept the ASSUMED slope -0.3" in KEPT.describe()


def test_a_lock_that_cannot_be_read_is_an_error_never_no_lock(tmp_path: Path) -> None:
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


def test_the_lock_opens_and_closes_on_the_sunday() -> None:
    assert height_lock.DEADLINE == datetime(2026, 12, 6, 21, 30, tzinfo=timezone.utc)
    assert height_lock.LOCK_OPENS == datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc)
    assert height_lock.DEADLINE.strftime("%a") == "Sun"


# ---- the coach's tools ------------------------------------------------------------------------------

def real_copy(table: HitTable, session: str = "2026-12-07-data9-syn") -> HitTable:
    rows = copy.deepcopy(table.rows)
    for r in rows:
        r["session"] = session
    return HitTable(session=session, rows=rows, source="test", mock=False, geometry=table.geometry,
                    geometry_label="MEASURED", player=table.player)


def test_the_tools_find_the_lock_only_beside_a_baseline_they_found_themselves(tmp_path: Path) -> None:
    base = baseline_for_table(load_mock())
    saved = Baseline(**{**base.__dict__, "mock": False, "sessions": DATA_DAYS})
    save_baseline(saved, tmp_path)
    height_lock.save(FITTED, tmp_path)
    kw = dict(trials_dir=tmp_path / "t", players_dir=tmp_path / "p", vision=False, analysis=False, own_swing=False)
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


def roll_models(result: dict[str, Any]) -> list[str]:
    return [c["model"] for c in result["candidates"] if c["changes"] == "forearm_roll_deg" and c.get("model")]


def test_a_blind_trials_predictions_change_only_by_the_rule(tmp_path: Path) -> None:
    """The same trial with no lock, a lock that kept -0.3 (twice: the fit included it, the fit was shallower)
    and a lock that switched."""
    base = baseline_for_table(load_mock())
    results = {}
    for name, height in (("none", None), ("kept", KEPT), ("kept-shallower", KEPT_SHALLOWER), ("switched", FITTED)):
        tools = blind_tools(tmp_path / name, base, table=real_trial(), height_lock=height)
        tools.ctx.pin_trial("T01")  # one conversation is one trial; the second trial gets its own below
        out = {"T01": call(tools, "find_smallest_fix", hit_ids=NORMAL)}
        out["simulate"] = call(tools, "simulate", hit_id=NORMAL[0], change="close_face", size=6.0)
        out["show"] = call(tools, "show", view="wall", hit_id=NORMAL[0], caption="Roll the forearm over",
                           fix="close_face", size=6.0)
        other = blind_tools(tmp_path / name / "t02", base, table=real_trial(), height_lock=height)
        out["T02"] = call(other, "find_smallest_fix", hit_ids=LATE[:5])
        results[name] = out
    assert results["kept"] == results["none"]  # a lock that kept the ASSUMED slope changes nothing at all
    assert results["kept-shallower"] == results["none"]  # whatever the fit it kept it over
    switched, none = results["switched"], results["none"]
    assert switched["simulate"]["model"].startswith("FITTED") and none["simulate"]["model"].startswith("ASSUMED")
    assert switched["simulate"]["ball_after"]["wall_y_m"] != none["simulate"]["ball_after"]["wall_y_m"]
    assert switched["show"]["display"]["wall"]["predicted"] != none["show"]["display"]["wall"]["predicted"]
    for trial in ("T01", "T02"):
        a, b = switched[trial], none[trial]
        assert all(m.startswith("FITTED") for m in roll_models(a)) and all(m.startswith("ASSUMED") for m in roll_models(b))
        others = lambda r: sorted((c for c in r["candidates"] if c["changes"] != "forearm_roll_deg"),  # noqa: E731
                                  key=lambda c: c["fix"])
        strip = lambda cs: [{k: v for k, v in c.items() if k != "rank"} for c in cs]  # noqa: E731
        assert strip(others(a)) == strip(others(b))  # every other change's prediction is untouched
        assert not CONDITION_WORDS.search(json.dumps(a))
    assert roll_models(switched["T01"]) + roll_models(switched["T02"]), "the test bites: a roll change was offered"


def test_a_logged_prediction_carries_the_fitted_basis_into_the_trial_log(tmp_path: Path) -> None:
    table = real_copy(shaped_table(0.0, +0.3))
    base = baseline_for_table(load_mock())
    quiet = Baseline(**{**base.__dict__, "miss_sd_m": 0.03})
    ctx = ToolContext(table=table, baseline=quiet, height_lock=FITTED, trials_dir=tmp_path / "trials",
                      players_dir=tmp_path / "players", blind=False, vision=False, analysis=False, own_swing=False)
    tools = CoachTools(ctx)
    ids = [r["hit_id"] for r in table.rows[:8]]
    found = call(tools, "find_smallest_fix", hit_ids=ids)
    rec = found["recommended"]
    assert rec is not None and rec["fix"] == "close_face"
    logged = call(tools, "log_prediction", hit_ids=ids, fix=rec["fix"], size=rec["size"]["value"],
                  hypothesis="Rolling the forearm over should bring the ball down to the target")
    line = next(e for e in trial_log.read_log(tmp_path / "trials" / PREDICTIONS_FILE) if e["id"] == logged["prediction_id"])
    assert line["model"].startswith("FITTED") and "187 drives in 18 blocks" in line["model"]
    assert line["basis"] == "RULES, not learned"


def test_a_lock_that_cannot_be_read_stops_the_coach_instead_of_changing_its_predictions(tmp_path: Path) -> None:
    base = baseline_for_table(load_mock())
    save_baseline(Baseline(**{**base.__dict__, "mock": False, "sessions": DATA_DAYS}), tmp_path)
    height_lock.lock_path("player1", tmp_path).write_text("{not json", encoding="utf-8")
    kw = dict(baselines_dir=tmp_path, trials_dir=tmp_path / "t", players_dir=tmp_path / "p", vision=False,
              analysis=False, own_swing=False)
    with pytest.raises(BlindTrialError, match="not a height-slope lock"):  # the trial runner reports these
        ToolContext(table=real_trial(), **kw)
    with pytest.raises(HeightLockError, match="not a height-slope lock"):
        ToolContext(table=real_copy(load_mock()), blind=False, **kw)
    assert ToolContext(table=load_mock(), blind=False, **kw).height_lock is None  # MOCK never reads it


def test_the_trial_runners_ready_check_names_a_lock_it_cannot_use(tmp_path: Path) -> None:
    from coach import trial_run as tr
    from coach.tests.test_trial_run import SESSION, setup

    paths, _ = setup(tmp_path)
    assert tr.preflight(paths, SESSION, offline=True) == []  # no lock at all is fine
    height_lock.save(FITTED, paths.baselines_dir)
    assert tr.preflight(paths, SESSION, offline=True) == []  # a lock from the data days is fine
    path = height_lock.lock_path("player1", paths.baselines_dir)
    path.write_text(json.dumps(lock(sessions=(*DATA_DAYS, SESSION)).to_json()), encoding="utf-8")
    assert any("fitted on" in p and "never trial data" in p for p in tr.preflight(paths, SESSION, offline=True))
    path.write_text("{not json", encoding="utf-8")
    assert any("height-slope lock can't be used" in p for p in tr.preflight(paths, SESSION, offline=True))


def test_a_blind_trial_refuses_a_lock_fitted_on_the_trial_session(tmp_path: Path) -> None:
    base = baseline_for_table(load_mock())
    trial = real_trial()
    with pytest.raises(BlindTrialError, match="data days only"):
        blind_tools(tmp_path, base, table=trial, height_lock=lock(sessions=(*DATA_DAYS, trial.session)))
    assert blind_tools(tmp_path, base, table=trial, height_lock=FITTED).height == FITTED
