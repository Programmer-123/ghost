"""The player's frozen baseline (audit M8, H5, M7) on the MOCK hit table (no API, no real data)."""

from __future__ import annotations

import copy
import json
import math
import statistics
from pathlib import Path
from typing import Any

import pytest

from coach import baseline as B
from coach.baseline import ASSUMED_MISS_SD_M, NEAR_K, Baseline, BaselineError, Noise, build, noise_for
from coach.hits import HitTable, load_mock
from coach.rules_fix import change_for, judge, own_range, smallest_fix

LATE = [f"mock-2026-12-05-{i:03d}" for i in range(9, 17)]


def real_copy(table: HitTable, session: str = "2026-12-09-trial") -> HitTable:
    """The MOCK rows dressed as a real session, for the paths only real tables take."""
    rows = copy.deepcopy(table.rows)
    for r in rows:
        r["session"] = session
    return HitTable(session=session, rows=rows, source="test", mock=False, geometry=table.geometry,
                    geometry_label="MEASURED", player=table.player)


def row(block: str, miss: float, **kw: Any) -> dict[str, Any]:
    return {"session": "s1", "block": block, "event": "drive", "clean": True, "miss_m": miss, **kw}


@pytest.fixture(scope="module")
def mock() -> HitTable:
    return load_mock()


@pytest.fixture(scope="module")
def base(mock: HitTable) -> Baseline:
    return B.for_table(mock)


# ---- what goes in -------------------------------------------------------------------------------

def test_only_clean_drives_count(mock: HitTable) -> None:
    rows = copy.deepcopy(mock.rows)
    rows[0]["event"] = "shadow"
    rows[1]["clean"] = False
    b = build(rows, player="player1", sessions=["s"], mock=True)
    assert b.drives == sum(1 for r in mock.rows if r["clean"]) - 2
    with pytest.raises(BaselineError, match="no clean drives"):
        build([dict(r, clean=False) for r in rows], player="player1", sessions=["s"], mock=True)


def test_normal_stats_come_from_the_normal_blocks_only(base: Baseline, mock: HitTable) -> None:
    normal = [r["shoulder_turn_deg"] for r in mock.rows if r["block"] == "normal" and r["clean"]]
    n = base.normal["shoulder_turn_deg"]
    assert n["median"] == pytest.approx(statistics.median(normal)) and n["sd"] == pytest.approx(statistics.stdev(normal))
    assert B.is_normal_block("Normal") and B.is_normal_block("normal-2") and not B.is_normal_block("late")


def test_the_miss_spread_is_pooled_inside_each_block() -> None:
    rows = [row("a", m) for m in (0.1, 0.2, 0.3)] + [row("b", m) for m in (1.1, 1.2, 1.3)] + [row("c", 5.0)]
    sd, blocks = B.pooled_within_block_sd(rows)
    assert sd == pytest.approx(0.1) and blocks == 2  # block c has too few balls; the gap between blocks is not noise
    assert statistics.stdev(m["miss_m"] for m in rows[:6]) > 0.5


def test_the_mock_baseline_measures_its_own_spread(base: Baseline) -> None:
    assert base.mock and base.label == "MOCK" and base.miss_blocks == 3
    assert base.miss_sd_m > base.normal_miss_sd_m  # the late block scatters more than the Normal block
    n = noise_for(base)
    assert (n.sd_m, n.label) == (base.miss_sd_m, "MOCK")


# ---- H5: what a retest can see ----------------------------------------------------------------------

def test_five_balls_against_five_can_only_see_gains_above_1_26_spreads() -> None:
    n = Noise(0.30, "ASSUMED", "test")
    assert n.se_cm(5, 5) == pytest.approx(100 * 0.30 * math.sqrt(0.4))  # 0.63 spreads
    assert n.detectable_cm(5, 5) == pytest.approx(2 * 0.632456 * 30, abs=1e-3)  # 38 cm
    assert n.detectable_cm(20, 5) < n.detectable_cm(5, 5)  # more balls before helps a little


def test_without_a_baseline_the_spread_is_the_assumed_30_cm() -> None:
    n = noise_for(None)
    assert (n.sd_m, n.label) == (ASSUMED_MISS_SD_M, "ASSUMED") and ASSUMED_MISS_SD_M == 0.30


def test_the_retest_range_adds_the_noise_of_the_balls_in_quadrature(mock: HitTable, base: Baseline) -> None:
    rows = [mock.row(h) for h in LATE]
    ch = change_for("turn_shoulders_more", 10.0)
    quiet = judge(mock, rows, ch, noise=Noise(1e-6, "ASSUMED", "no noise"))
    g = quiet["gain"]
    assert quiet["measured_range"] == pytest.approx((g["low"], g["high"]), abs=1e-3)
    loud = judge(mock, rows, ch, baseline=base)
    half = B.Z80 * loud["se_cm"]
    assert loud["measured_range"][0] == pytest.approx(g["mid"] - math.hypot(g["mid"] - g["low"], half))
    assert loud["measured_range"][1] == pytest.approx(g["mid"] + math.hypot(g["high"] - g["mid"], half))
    assert loud["detectable_cm"] == pytest.approx(2 * loud["se_cm"]) and loud["balls_after"] == 5


# ---- M8: the own range is frozen ----------------------------------------------------------------------

def test_trial_day_never_widens_the_own_range(mock: HitTable, base: Baseline) -> None:
    trial = real_copy(mock)
    for r in trial.rows:
        r["shoulder_turn_deg"] -= 15.0  # a session full of an injected fault
    today, frozen = own_range(trial, "shoulder_turn_deg"), own_range(trial, "shoulder_turn_deg", base)
    assert today[0] < frozen[0] - 10 and frozen == base.own_range("shoulder_turn_deg")
    out = smallest_fix(trial, [trial.row(h) for h in LATE], baseline=base)
    assert all(c["own_range"] == base.own_range(c["column"]) for c in out["candidates"])


# ---- the change from Normal -----------------------------------------------------------------------------

def test_deviations_put_the_biggest_change_from_normal_first(mock: HitTable, base: Baseline) -> None:
    rows = [mock.row(h) for h in LATE]
    d = B.deviations(base, rows, ["elbow_deg", "shoulder_turn_deg", "hand_vs_front_foot_m"])
    assert d[0]["column"] == "shoulder_turn_deg" and d[0]["z"] < -2  # the late block turned less
    assert abs(d[1]["z"]) < 2 and B.deviations(None, rows, ["elbow_deg"]) == []


def test_a_change_from_normal_is_offered_back_to_the_normal_median(mock: HitTable, base: Baseline) -> None:
    out = smallest_fix(mock, [mock.row(h) for h in LATE], baseline=base)
    top = out["recommended"]
    assert top is out["candidates"][0] and top["fix"] == "turn_shoulders_more" and top["deviation"]
    assert top["size"] == pytest.approx(top["deviation"]["normal"] - top["deviation"]["now"])


# ---- M7: near swings ----------------------------------------------------------------------------------

def test_a_changed_swing_far_from_every_training_drive_is_flagged(mock: HitTable, base: Baseline) -> None:
    rows = [mock.row(h) for h in LATE]
    swing = B.median_swing(rows, base.near_columns)
    assert base.near_count(swing) >= NEAR_K
    far = dict(swing, hand_vs_front_foot_m=swing["hand_vs_front_foot_m"] + 0.3)  # 4.5 spreads in one column
    assert base.near_count(far) < NEAR_K
    j = judge(mock, rows, change_for("contact_forward", 0.3), baseline=base)
    assert j["off_manifold"] and not j["backed"]
    assert base.near_count({c: None for c in base.near_columns}) is None  # nothing to compare


# ---- files ----------------------------------------------------------------------------------------------

def test_a_real_baseline_saves_and_loads_unchanged(mock: HitTable, tmp_path: Path) -> None:
    b = build(real_copy(mock, "2026-12-05-sat").rows, player="player1", sessions=["2026-12-05-sat"], mock=False)
    path = B.save(b, tmp_path)
    assert path == tmp_path / "player1.json"
    assert B.load("player1", tmp_path) == b and B.load("player2", tmp_path) is None


def test_bad_baselines_are_refused(base: Baseline, tmp_path: Path) -> None:
    with pytest.raises(BaselineError, match="never saved"):
        B.save(base, tmp_path)
    with pytest.raises(BaselineError, match="short id"):
        B.path_for("../aryan", tmp_path)
    (tmp_path / "player1.json").write_text(json.dumps({"format": 99}), encoding="utf-8")
    with pytest.raises(BaselineError, match="build it again"):
        B.load("player1", tmp_path)


def test_a_real_table_uses_the_saved_baseline_or_none(mock: HitTable, tmp_path: Path) -> None:
    trial = real_copy(mock)
    assert B.for_table(trial, tmp_path) is None
    b = build(real_copy(mock, "2026-12-05-sat").rows, player="player1", sessions=["2026-12-05-sat"], mock=False)
    B.save(b, tmp_path)
    assert B.for_table(trial, tmp_path) == b


def test_the_command_line_freezes_the_training_sessions(mock: HitTable, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(B, "load_table", lambda session, player=None: real_copy(mock, session))
    assert B.main(["2026-12-05-sat", "2026-12-06-sun", "--out", str(tmp_path)]) == 0
    b = B.load("player1", tmp_path)
    assert b.sessions == ("2026-12-05-sat", "2026-12-06-sun") and b.drives == 2 * base_drives(mock)
    assert b.miss_blocks == 6 and not b.mock


def base_drives(table: HitTable) -> int:
    return sum(1 for r in table.rows if r["clean"] and r.get("event", "drive") == "drive")
