"""The bowling and batting analyses on MOCK sessions: the load ledger walk, NOT MEASURED through the kit, the
target practice hit rate, feed matching, shot selection and the shot gate. Owner: aryan."""

from __future__ import annotations

import copy
import json
import math

import pytest

from cricketpack import batting, bowling, gate, mock, packs, session, targetfiles
from cricketpack.io import CricketError

BOWL = packs.pack("bowling")
BAT = packs.pack("batting")


def checked(s, sport):
    return session.check(json.loads(json.dumps(s)), BOWL if sport == "bowling" else BAT, sport)


def test_the_mock_day_ends_in_a_hard_stop_at_the_ecb_day_limit(bowl) -> None:
    ld = bowling.load_status(checked(bowl, "bowling"), BOWL)
    assert ld["status"] == "hard_stop" and ld["day_deliveries"] == 72 and ld["day_overs"] == 12
    assert [sp["reached"] for sp in ld["spells"]] == [True, True, False]
    assert ld["past_gate"] == [] and ld["caps"]["windows"]["spell"]["max"] == 5
    assert ld["active_days_in_7"] == 3 and ld["days_in_a_row"] == 1


def test_deliveries_past_the_gate_are_listed(bowl) -> None:
    s = copy.deepcopy(bowl)
    extra = copy.deepcopy(s["deliveries"][0])
    s["deliveries"].insert(30, dict(extra, id="d999"))  # a 31st delivery in spell s1
    ld = bowling.load_status(checked(s, "bowling"), BOWL)
    # the 31st in s1 is past the spell limit, and the day's last is now past the day limit of 72
    assert [p["id"] for p in ld["past_gate"]] == ["d999", "d072"]


def test_no_age_asks_first_and_a_plan_stops_sooner(bowl) -> None:
    s = copy.deepcopy(bowl)
    del s["player"]["age"]
    assert bowling.load_status(checked(s, "bowling"), BOWL)["status"] == "ask_age"
    s = copy.deepcopy(bowl)
    s["deliveries"] = s["deliveries"][:12]
    assert bowling.load_status(checked(s, "bowling"), BOWL)["status"] == "ok"
    s["coach_plan"] = {"ecb_overs.spell": 2}
    assert bowling.load_status(checked(s, "bowling"), BOWL)["status"] == "spell_over"


def test_a_measure_outside_the_kit_is_not_measured_even_with_numbers(bowl) -> None:
    s = copy.deepcopy(bowl)
    for d in s["deliveries"]:
        d["measures"]["release_speed"] = 31.0
    c = bowling.consistency(checked(s, "bowling"), BOWL)
    assert "release_speed" not in {r["id"] for r in c["rows"]}
    assert next(m for m in c["missing"] if m["id"] == "release_speed")["why"].startswith("needs the radar kit")
    s["kit"] = ["phone"]
    c = bowling.consistency(checked(s, "bowling"), BOWL)
    assert "ffc_shock" in {m["id"] for m in c["missing"]}  # the watch is gone
    s["kit"] = ["phone", "radar"]
    c = bowling.consistency(checked(s, "bowling"), BOWL)
    assert "release_speed" in {r["id"] for r in c["rows"]}


def test_release_consistency_shows_the_planted_drift(bowl) -> None:
    rows = {r["id"]: r for r in bowling.consistency(checked(bowl, "bowling"), BOWL)["rows"]}
    knee = [b["median"] for b in rows["front_knee_ffc_release"]["by_spell"]]
    assert knee[0] > knee[-1] and all(r["label"] == "MOCK" for r in rows.values())


def test_the_hit_rate_comes_from_the_target_practice_file(tp_file) -> None:
    tp = bowling.hit_rate(str(tp_file))
    assert tp["total_in"] == 17 and tp["total_judged"] == 33 and math.isclose(tp["rate"], 17 / 33)
    assert tp["label"] == "MOCK" and tp["blocks"][0]["rate"] == 11 / 23
    assert bowling.hit_rate(None) is None


def test_mapped_delivery_table_columns_join_by_id(tmp_path, bowl) -> None:
    table = {"kind": "bowl_deliveries", "label": "MOCK", "columns": ["delivery_id", "pace_kph", "trunk_tilt_deg"],
             "column_labels": {"pace_kph": "MOCK"},
             "rows": [{"delivery_id": d["id"], "pace_kph": 108.0} for d in bowl["deliveries"]]}
    f = tmp_path / "deliveries.json"
    f.write_text(json.dumps(table), encoding="utf-8")
    got = targetfiles.delivery_measures(f)
    assert got["unused"] == ["trunk_tilt_deg"] and got["rows"]["d001"]["release_speed"] == (30.0, "MOCK")
    s = dict(copy.deepcopy(bowl), kit=["phone", "watch", "radar"])
    rows = {r["id"]: r for r in bowling.consistency(checked(s, "bowling"), BOWL, got["rows"])["rows"]}
    assert math.isclose(rows["release_speed"]["median"], 30.0)


def test_the_session_check_refuses_bad_files(bowl, bat) -> None:
    for change, sport in ((lambda s: s.update(label="REAL"), "bowling"),
                          (lambda s: s["deliveries"][0]["events"].append({"kind": "impact", "time_s": 1.0}),
                           "bowling"),
                          (lambda s: s["deliveries"][0].update(measures={"elbow_deg": 20}), "bowling"),
                          (lambda s: s["deliveries"][0]["events"].append({"kind": "kick", "time_s": 1.0}), "bowling"),
                          (lambda s: s.update(kit=["phone", "laser"]), "bowling"),
                          (lambda s: s["player"].update(level="pro"), "batting"),
                          (lambda s: s["deliveries"][0].update(events=[{"kind": "impact", "time_s": 1.0}]),
                           "batting")):
        s = copy.deepcopy(bowl if sport == "bowling" else bat)
        change(s)
        with pytest.raises(CricketError):
            checked(s, sport)


# ---- batting ------------------------------------------------------------------------------------------------

def test_zones_from_the_bounce_point_or_a_typed_band() -> None:
    assert batting.zone({"zone": {"length_m": 3.0, "line_m": 0.2}})[:2] == ("full", "off")
    assert batting.zone({"zone": {"length_m": 9.0, "line_m": -0.3}})[:2] == ("short", "leg")
    assert batting.zone({"zone": {"length_band": "good", "line_band": "stumps"}}) == ("good", "stumps",
                                                                                       "typed setting")
    assert batting.zone({"zone": {"length_m": 2.0}})[0] == "full"  # an edge belongs to the band it opens


def test_feed_matching() -> None:
    m110 = {"type": "machine", "ball": "hard", "speed_kph": 110}
    assert batting.match(m110, dict(m110, speed_kph=113))[0]
    assert not batting.match(m110, dict(m110, speed_kph=120))[0]
    assert not batting.match(m110, dict(m110, ball="soft"))[0]
    assert not batting.match(m110, {"type": "throw_down", "ball": "hard"})[0]
    assert not batting.match(m110, {"type": "machine", "ball": "hard"})[0]


def test_feeds_are_never_pooled(bat) -> None:
    rep = batting.analyse(checked(bat, "batting"), BAT)
    assert [g["feed"]["type"] for g in rep["groups"]] == ["machine", "throw_down"]
    assert [g["n"] for g in rep["groups"]] == [60, 20] and rep["hard_ball"] and rep["under_18"]
    for g in rep["groups"]:
        blocks = set(g["blocks"])
        assert sum(r["n"] for r in g["selection"]["length"]) == g["n"]
        assert blocks in ({"m1"}, {"t1"})


def test_shot_selection_counts_add_up(bat) -> None:
    g = batting.analyse(checked(bat, "batting"), BAT)["groups"][0]
    for axis in ("length", "line"):
        for r in g["selection"][axis]:
            assert sum(c["n"] for c in r["cells"].values()) == r["n"]
            assert all(c["good"] <= min(c["safe"], c["scored"]) for c in r["cells"].values())


def test_the_gate() -> None:
    assert gate.per_group_needed(0.5) == 63 and gate.per_group_needed(1.0) == 16
    assert gate.per_group_needed(0.0) == gate.MAX_NEEDED
    few = gate.compare([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    assert not few["called"] and few["need"] >= gate.MIN_PER_GROUP
    flat = gate.compare([1.0] * 10, [1.0] * 10)
    assert flat["d"] is None and not flat["called"]
    big = gate.compare([float(x) for x in range(20)], [float(x) + 15 for x in range(20)])
    assert big["called"] and big["d"] < 0


def test_only_the_planted_gap_is_called_on_the_default_seed(bat) -> None:
    g = batting.analyse(checked(bat, "batting"), BAT)["groups"][0]
    called = {(x["shot"], m["id"]) for x in g["differently"] for m in x["measures"] if m.get("called")}
    assert called == {("front_foot_drive", "stride_to_pitch")}
    drive = next(x for x in g["differently"] if x["shot"] == "front_foot_drive")
    nm = {m["id"]: m for m in drive["measures"]}
    assert not nm["bat_speed_impact"]["measured"] and "bat_sensor" in nm["bat_speed_impact"]["why"]


def test_the_gate_rarely_calls_a_gap_that_is_not_there() -> None:
    """head offset and early commit have no planted difference: across 100 seeds the gate calls few of them."""
    calls = tested = 0
    for seed in range(100):
        g = batting.analyse(mock.batting(seed), BAT)["groups"][0]
        for x in g["differently"]:
            for m in x["measures"]:
                if m["id"] in ("head_offset", "early_commit") and m["measured"]:
                    tested += 1
                    calls += bool(m["called"])
    assert tested >= 200 and calls / tested < 0.05
