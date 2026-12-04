"""Two RULES rules changed on 3 Dec 2026, before any counted data (coach/rules_fix.py, docs/showcase/DECISIONS.md):

- the low end of a change's PREDICTED gain is the lowest of the three mean gains (GAIN_LOW_END), so the
  scatter of the balls is counted once, by the retest's standard error, and not twice;
- two backed changes that predict the same gain are ordered by how far each one's own column sits from the
  player's usual swing (TIES_BY_USUAL_SWING), never by the order the rules list them in.

MOCK hits and the dry run's made-up court only: no API, no real data. Each rule is one switch, and the tests
check both settings, so the rule as it was coded before 3 Dec stays one line away.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any

import pytest

from coach import rules_fix
from coach import tools as coach_tools
from coach import trial_court as tc
from coach import trial_run as tr
from coach.baseline import DETECT_SE, DEVIATION_Z, Baseline, Noise, median_swing
from coach.hits import HitTable
from coach.rules_fix import (
    CONTACT_AIM_DEG_PER_M, K_NAMES, TIE_DECIMALS, _rank, change_for, contact_point, fly_to_front_wall, gain_summary,
    judge, low_end_of_gain, side_of, smallest_fix,
)
from coach.tests.test_rules_fix_contact_face import measured, shaped_table
from coach.tests.test_trial_run import SESSION, first_trial_with, runner, setup
from coach.trial_design import FAULT_FIXES

OLD, NEW = "hit_k_p10", "k_mean"
CONTACT, SHOULDER = "hand_vs_front_foot_m", "shoulder_turn_deg"


def preds(low: list[float], mid: list[float], high: list[float]) -> list[dict[str, Any]]:
    """One made-up prediction per hit, from its gain (cm) at the low, the middle and the high k."""
    return [{"available": True, "basis": "made up for the test",
             "low_k": {"gain_cm": a}, "mid_k": {"gain_cm": b}, "high_k": {"gain_cm": c}}
            for a, b, c in zip(low, mid, high)]


# Five hits. The mean gain is 30 cm at the low k, 48 at the middle k and 28 at the high k.
HAND = preds([30, 30, 30, 30, 30], [20, 40, 60, 60, 60], [-10, 10, 30, 50, 60])


# ---- the low end of the gain ------------------------------------------------------------------------

def test_the_rules_in_force_are_the_ones_written_down_on_3_dec() -> None:
    assert rules_fix.GAIN_LOW_END == NEW and rules_fix.TIES_BY_USUAL_SWING is True
    assert K_NAMES == ("low_k", "mid_k", "high_k") and TIE_DECIMALS == 1


def test_the_low_end_is_the_lowest_of_the_three_mean_gains() -> None:
    assert gain_summary(HAND) == {"mid": 60, "low": pytest.approx(28.0), "high": pytest.approx(60.0), "hits": 5}
    assert low_end_of_gain(HAND, 60.0) == pytest.approx(min(30.0, 48.0, 28.0))


def test_the_old_low_end_is_one_switch_away_and_changes_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    new = gain_summary(HAND)
    monkeypatch.setattr(rules_fix, "GAIN_LOW_END", OLD)
    old = gain_summary(HAND)
    # 15 single (hit, k) gains: the 10th percentile sits 0.4 of the way from the second lowest (10) to the third (20).
    assert old["low"] == pytest.approx(14.0)
    assert {k: old[k] for k in ("mid", "high", "hits")} == {k: new[k] for k in ("mid", "high", "hits")}
    monkeypatch.setattr(rules_fix, "GAIN_LOW_END", "something else")
    with pytest.raises(ValueError, match="GAIN_LOW_END"):
        gain_summary(HAND)


def test_the_low_end_is_never_above_the_middle() -> None:
    # One ball with a huge gain lifts every mean above the median at the middle k.
    lucky = preds([5, 5, 5, 5, 250], [10, 10, 10, 10, 500], [5, 5, 5, 5, 250])
    g = gain_summary(lucky)
    assert statistics.fmean(p["low_k"]["gain_cm"] for p in lucky) == 54 and g["mid"] == 10
    assert g["low"] == 10 and g["low"] <= g["mid"] <= g["high"]


def test_one_hit_keeps_the_k_sweep_as_its_range(monkeypatch: pytest.MonkeyPatch) -> None:
    one = preds([5], [20], [12])
    assert gain_summary(one) == {"mid": 20, "low": 5, "high": 20, "hits": 1}
    monkeypatch.setattr(rules_fix, "GAIN_LOW_END", OLD)
    assert gain_summary(one) == {"mid": 20, "low": 5, "high": 20, "hits": 1}


def test_hits_with_no_prediction_are_left_out() -> None:
    assert gain_summary([{"available": False, "why": "no wall point"}]) is None
    assert gain_summary(HAND + [{"available": False, "why": "no wall point"}])["hits"] == 5


@pytest.mark.parametrize("scatter", [0.0, 10.0, 40.0])
def test_the_balls_scatter_moves_the_old_low_end_and_not_the_new_one(scatter: float,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """Every hit gains 20, 40 and 20 cm at the three k, plus that ball's own stray, which averages nothing."""
    stray = [scatter * s for s in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    made = preds([20 + e for e in stray], [40 + e for e in stray], [20 + e for e in stray])
    assert gain_summary(made)["low"] == pytest.approx(20.0)  # the mean gain, whatever the scatter
    monkeypatch.setattr(rules_fix, "GAIN_LOW_END", OLD)
    old = gain_summary(made)["low"]
    assert old == pytest.approx(20.0) if scatter == 0 else old < 20.0 - 0.5 * scatter


def scattered_table(aim_error_deg: float, stray_deg: list[float]) -> HitTable:
    """shaped_table's hits, each one launched a little off the shared aim error by its own stray (degrees)."""
    table = shaped_table(aim_error_deg, 0.0)
    g, side = table.geometry, side_of(table)
    for r, e in zip(measured(table), stray_deg * len(table.rows)):
        az = r["launch_dir_deg"] + side * e
        wall = fly_to_front_wall(contact_point(table, r), r["speed_launch_mps"], r["launch_elev_deg"], az)
        r.update(launch_dir_deg=az, wall_x_m=g.forehand_x(wall[0]), wall_y_m=wall[1])
    return table


def test_a_fix_the_scatter_hid_is_backed_once_the_scatter_is_counted_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same hits, the same change and the same noise of the balls. Only the low end's rule differs."""
    table = scattered_table(+4.0, [-2.5, -1.0, 0.0, 1.0, 2.5])
    rows = measured(table)[:5]
    change = change_for("contact_forward", 4.0 / CONTACT_AIM_DEG_PER_M)
    new = judge(table, rows, change, noise=Noise(0.05, "ASSUMED", "for the test"))["gain"]
    monkeypatch.setattr(rules_fix, "GAIN_LOW_END", OLD)
    old = judge(table, rows, change, noise=Noise(0.05, "ASSUMED", "for the test"))["gain"]
    assert (old["mid"], old["high"]) == (new["mid"], new["high"]) and old["low"] < new["low"] - 5.0
    # A retest that can see any gain above a number between the two low ends:
    between = (old["low"] + new["low"]) / 2.0
    assert between > 0
    noise = Noise(between / (100.0 * DETECT_SE * math.sqrt(1 / 5 + 1 / 5)), "ASSUMED", "for the test")
    assert noise.detectable_cm(5, 5) == pytest.approx(between)
    assert judge(table, rows, change, noise=noise)["backed"] is False  # the rule as coded until 3 Dec
    monkeypatch.setattr(rules_fix, "GAIN_LOW_END", NEW)
    assert judge(table, rows, change, noise=noise)["backed"] is True


# ---- changes that predict the same gain ----------------------------------------------------------------

def cand(fix: str, low: float, *, backed: bool = True, back: float | None = 0.0, z: float | None = None) -> dict:
    c: dict[str, Any] = {"fix": fix, "backed": backed,
                         "gain": {"low": low, "mid": low + 10, "high": low + 20, "hits": 5}}
    if back is not None:
        c["back_to_usual_z"] = back
    if z is not None:
        c["deviation"] = {"z": z}
    return c


def order(*cands: dict) -> list[str]:
    return [c["fix"] for c in sorted(cands, key=_rank)]


def test_a_tie_on_predicted_gain_goes_to_the_change_further_from_the_usual_swing() -> None:
    shoulder, contact = cand("turn_shoulders_less", 12.34, back=0.4), cand("contact_forward", 12.34, back=7.9)
    assert order(shoulder, contact) == order(contact, shoulder) == ["contact_forward", "turn_shoulders_less"]
    # A hair's difference in the last digits of the gain is still a tie: the trial log keeps 0.1 cm.
    hair = cand("turn_shoulders_less", 12.34 + 1e-9, back=0.4)
    assert order(hair, contact) == ["contact_forward", "turn_shoulders_less"]
    # A change that would move its column further from the usual swing goes last.
    away = cand("contact_forward", 12.34, back=-3.0)
    assert order(away, cand("turn_shoulders_less", 12.34, back=0.0)) == ["turn_shoulders_less", "contact_forward"]


def test_the_tie_break_never_beats_a_higher_gain_a_change_from_usual_or_a_backed_change() -> None:
    far = cand("contact_forward", 12.0, back=9.0)
    assert order(far, cand("turn_shoulders_less", 12.3, back=0.0)) == ["turn_shoulders_less", "contact_forward"]
    assert order(far, cand("close_face", 3.0, back=0.0, z=-2.5)) == ["close_face", "contact_forward"]
    unbacked = cand("contact_forward", 50.0, backed=False, back=9.0)
    assert order(unbacked, cand("turn_shoulders_less", 12.3, back=0.0)) == ["turn_shoulders_less", "contact_forward"]


def test_with_nothing_to_tell_them_apart_the_rules_own_order_stands() -> None:
    a, b = cand("turn_shoulders_less", 12.34, back=0.0), cand("contact_forward", 12.34, back=0.0)
    assert order(a, b) == ["turn_shoulders_less", "contact_forward"] and order(b, a) == ["contact_forward",
                                                                                         "turn_shoulders_less"]
    # A candidate from a caller that never marked it (no back_to_usual_z) counts as "nothing known".
    assert order(cand("turn_shoulders_less", 12.34, back=None), b) == ["turn_shoulders_less", "contact_forward"]


def test_the_old_order_is_one_switch_away(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rules_fix, "TIES_BY_USUAL_SWING", False)
    shoulder, contact = cand("turn_shoulders_less", 12.34, back=0.4), cand("contact_forward", 12.34, back=7.9)
    assert order(shoulder, contact) == ["turn_shoulders_less", "contact_forward"]  # the order they were listed in
    assert order(contact, shoulder) == ["contact_forward", "turn_shoulders_less"]
    hair = cand("turn_shoulders_less", 12.34 + 1e-9, back=0.4)
    assert order(contact, hair) == ["turn_shoulders_less", "contact_forward"]  # the last digits decided
    assert _rank(contact)[-1] == -12.34 and len(_rank(contact)) == 5


def usual_swing(rows: list[dict], *, contact_z: float, shoulder_z: float, miss_sd_m: float = 0.02) -> Baseline:
    """A made-up frozen baseline. These hits' median contact point sits contact_z of the usual swing's spreads
    from its usual median and their shoulder turn shoulder_z. The own ranges are wide, so no size is capped, and
    there are no near swings to count."""
    now = median_swing(rows, (CONTACT, SHOULDER))
    sd = {CONTACT: 0.02, SHOULDER: 2.0}
    z = {CONTACT: contact_z, SHOULDER: shoulder_z}
    return Baseline(
        player="player1", sessions=("made-up",), mock=True, built="2026-12-03T00:00:00+00:00", drives=40,
        own_ranges={CONTACT: (now[CONTACT] - 0.45, now[CONTACT] + 0.45),
                    SHOULDER: (now[SHOULDER] - 40, now[SHOULDER] + 40)},
        normal={c: {"median": now[c] - z[c] * sd[c], "sd": sd[c], "hits": 12.0} for c in sd},
        miss_sd_m=miss_sd_m, miss_blocks=2, normal_miss_sd_m=miss_sd_m)


def aim_rule(out: dict) -> list[dict]:
    return [c for c in out["candidates"] if c["source"].startswith("aim rule")]


@pytest.fixture(scope="module")
def table() -> HitTable:
    """Every measured hit 3 degrees off line towards the forehand wall, at the target's height. Read only."""
    return shaped_table(+3.0, 0.0)


def test_the_aim_rules_two_changes_predict_the_same_gain(table: HitTable) -> None:
    """Why a tie-break is needed at all: each is sized to cancel the same aim error."""
    shoulder, contact = sorted(aim_rule(smallest_fix(table, table.rows)), key=lambda c: c["column"], reverse=True)
    assert (shoulder["fix"], contact["fix"]) == ("turn_shoulders_less", "contact_forward")
    assert not shoulder["capped_by_own_range"] and not contact["capped_by_own_range"]
    for k in ("low", "mid", "high"):
        assert shoulder["gain"][k] == pytest.approx(contact["gain"][k], abs=1e-6)


@pytest.mark.parametrize("contact_z,shoulder_z,first", [
    (-1.5, +0.3, "contact_forward"),  # the contact point sits behind its usual place: meet the ball further in front
    (-0.3, +1.5, "turn_shoulders_less"),  # the shoulders are turned more than usual: turn less
    (+1.5, 0.0, "turn_shoulders_less"),  # the contact point is already in front of usual: moving it further goes last
    (-1.5, -1.9, "contact_forward"),  # the shoulders are turned less than usual already: turning less goes last
])
def test_the_body_picks_between_the_aim_rules_two_changes(table: HitTable, contact_z: float, shoulder_z: float,
                                                          first: str) -> None:
    assert max(abs(contact_z), abs(shoulder_z)) < DEVIATION_Z  # neither is a change from the usual swing by itself
    out = smallest_fix(table, table.rows, baseline=usual_swing(table.rows, contact_z=contact_z, shoulder_z=shoulder_z))
    aim = aim_rule(out)
    assert len(out["candidates"]) == 2 and all(c["backed"] and not c["capped_by_own_range"] for c in aim)
    assert aim[0]["fix"] == first == out["recommended"]["fix"]
    by_fix = {c["fix"]: c for c in aim}
    assert by_fix["contact_forward"]["back_to_usual_z"] == pytest.approx(-contact_z)
    assert by_fix["turn_shoulders_less"]["back_to_usual_z"] == pytest.approx(shoulder_z)


def test_with_no_usual_swing_to_compare_with_the_rules_own_order_stands(table: HitTable) -> None:
    out = smallest_fix(table, table.rows, noise=Noise(0.02, "ASSUMED", "for the test"))
    assert [c["fix"] for c in aim_rule(out)] == ["turn_shoulders_less", "contact_forward"]
    assert all(c["backed"] and c["back_to_usual_z"] == 0.0 for c in out["candidates"])


def test_a_late_contact_the_change_from_usual_rule_cannot_back_still_names_the_contact_fix(table: HitTable) -> None:
    """The hits' contact point sits 15 cm behind its usual place, but the ball is only 3 degrees off line. Moving
    the contact point all the way back to usual would turn the ball too far, so that change is not backed. The aim
    rule's contact change (5 cm) and shoulder change (3 degrees) are, with the same gain."""
    base = usual_swing(table.rows, contact_z=-0.15 / 0.02, shoulder_z=+0.3)
    out = smallest_fix(table, table.rows, baseline=base)
    back_to_usual = next(c for c in out["candidates"] if c.get("deviation"))
    assert back_to_usual["fix"] == "contact_forward" and back_to_usual["size"] == pytest.approx(0.15)
    assert not back_to_usual["backed"]
    aim = aim_rule(out)
    assert [c["fix"] for c in aim] == ["contact_forward", "turn_shoulders_less"] and all(c["backed"] for c in aim)
    assert out["recommended"] is aim[0] and aim[0]["size"] == pytest.approx(3.0 / CONTACT_AIM_DEG_PER_M, abs=1e-3)
    assert "contact_forward" in FAULT_FIXES["late"]  # the fix C1's map counts as naming a late contact


def test_every_candidate_is_marked_with_its_side_of_the_usual_swing() -> None:
    table = shaped_table(-3.0, +0.3)  # off line the other way and too high: three changes
    base = usual_swing(table.rows, contact_z=+1.0, shoulder_z=-0.5)
    out = smallest_fix(table, table.rows, baseline=base)
    marks = {c["fix"]: c["back_to_usual_z"] for c in out["candidates"]}
    assert marks == {"contact_back": pytest.approx(1.0), "turn_shoulders_more": pytest.approx(0.5), "close_face": 0.0}


# ---- a whole trial on the dry run's made-up court ---------------------------------------------------------

def wide_shoulder_player(monkeypatch: pytest.MonkeyPatch) -> None:
    """A made-up player for the dry-run court (never the coach's own numbers): the shoulder turn wanders by 6
    degrees from ball to ball and does not steer the ball, and the contact point steers it 40 degrees a metre. The
    coach still ASSUMES one degree per degree of shoulder turn and 60 degrees a metre."""
    monkeypatch.setattr(tc, "NORMAL_SD", {**tc.NORMAL_SD, SHOULDER: 6.0})
    monkeypatch.setattr(tc, "AIM_MODELS", {SHOULDER: (0.0, "made-up player"),
                                           CONTACT: (-40.0 / tc.TRUE_SHARE, "made-up player")})


@pytest.mark.parametrize("condition,contact_fix,shoulder_fix", [
    ("late", "contact_forward", "turn_shoulders_less"), ("early", "contact_back", "turn_shoulders_more"),
])
def test_a_contact_trial_on_the_dry_run_court_logs_the_contact_fix(condition: str, contact_fix: str, shoulder_fix: str,
                                                                    tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """The made-up player meets the ball 15 cm late (or early). The aim rule's shoulder change and contact change
    are both backed with the same PREDICTED gain, and the shoulder change is listed first. The trial's logged
    answer is the contact fix, the one C1's map counts as naming the fault."""
    wide_shoulder_player(monkeypatch)
    searches: list[dict[str, Any]] = []
    find = coach_tools.smallest_fix

    def watched(*args: Any, **kwargs: Any) -> dict[str, Any]:
        searches.append(find(*args, **kwargs))
        return searches[-1]

    monkeypatch.setattr(coach_tools, "smallest_fix", watched)
    paths, court = setup(tmp_path, seed=5)  # a seed where neither change is capped by the own range
    trial = first_trial_with(paths, condition)
    runner(paths, court).run([trial])
    decision = tr.read_states(paths.log, SESSION)[trial].decision
    by_fix = {c["fix"]: c for c in aim_rule(searches[-1])}
    shoulder, contact = by_fix[shoulder_fix], by_fix[contact_fix]
    # The tie: both backed, neither capped, the same low end, and nothing but the body to tell them apart.
    assert shoulder["backed"] and contact["backed"]
    assert not shoulder["capped_by_own_range"] and not contact["capped_by_own_range"]
    assert shoulder["gain"]["low"] == pytest.approx(contact["gain"]["low"], abs=1e-6)
    assert contact["gain"]["low"] > contact["detectable_cm"] + 5.0  # well clear of the backing bar
    assert contact["back_to_usual_z"] > DEVIATION_Z > abs(shoulder["back_to_usual_z"])
    assert not any(c["backed"] for c in searches[-1]["candidates"] if c.get("deviation"))
    # The answer in the trial log.
    assert decision["kind"] == "prediction" and decision["fix"] == contact_fix
    assert contact_fix in FAULT_FIXES[condition] and shoulder_fix not in FAULT_FIXES[condition]
