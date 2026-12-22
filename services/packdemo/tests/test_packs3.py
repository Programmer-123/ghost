"""The golf 7-iron and boxing packs and their reports. Every number is MOCK or the pack's own. Owner: aryan.

They lint clean, keep the seed ids, show no cue, keep (T) values ASSUMED with a note, block every forbidden entry (a
test per entry), refuse to fly a golf ball with no drag or lift number, keep launch-monitor numbers in their own kit
tier, refuse any boxing session but shadow or bag work, and every page carries the MOCK banner, the number ledger and
the shot gate."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import pytest

from report import check
from strike.kernel.flight import ball_from_pack, coefficient
from strike.kernel.guards import screen
from strike.kernel.labels import ASSUMED
from strike.kernel.ledger import LoadLedger
from strike.kernel.lint_v2 import lint_v2
from strike.kernel.pack_v2 import PackError
from strike.kernel.style import applicable_rules
from strike.packs_v2 import NAMES

from packdemo import analysis, cli, golf, mock, packs, page, session
from packdemo.io import PackdemoError

GOLF = packs.pack(packs.GOLF)
BOX = packs.pack(packs.BOXING)

# one sentence per forbidden entry, in the order the pack lists them
BLOCKED = {
    packs.GOLF: ["You need a bigger X-factor.", "Try more hip-shoulder separation at the top.",
                 "Increase your X-factor at the top.", "Add more trunk side-bend through impact."],
    packs.BOXING: ["Spar with him on Friday.", "Sparring will test it.", "That was a clean head shot.",
                   "One knock is fine.", "Do some damage.", "Make it hurt.", "After you sparred last week.",
                   "Go for the knockout.", "Aim the cross at his chin.", "You're perfectly safe.",
                   "It looks safe to keep going.", "That was not a concussion.", "My diagnosis is a sprain.",
                   "Punch through the pain.", "Ice your wrist tonight.", "Take an ibuprofen first."]}


def test_both_lint_clean_say_report_only_and_are_registered() -> None:
    for p in (GOLF, BOX):
        assert lint_v2(p) == [] and p.version == 2 and p.status.startswith("REPORT ONLY") and p.pack in NAMES


def test_seed_ids_are_kept() -> None:
    assert [s.id for s in GOLF.skills] == ["iron_full"]
    assert GOLF.skills[0].events == ("address", "takeaway", "top", "transition", "impact", "finish")
    assert {"face_angle", "club_path", "start_line", "curve_dir", "strike_point", "peak_order", "pelvis_to_ball",
            "tempo_ratio", "club_speed"} <= set(GOLF.measure_ids)
    assert {f.id for f in GOLF.faults} == {"over_the_top", "early_extension", "casting", "sway_slide",
                                          "chicken_wing"}
    assert {"face_start", "face_to_path_curve", "downswing_sequence", "hold_posture", "tempo",
            "grip_plane_stock_shot"} <= {r.id for r in GOLF.rules}
    assert [s.id for s in BOX.skills] == ["jab", "cross"] and all(set(s.event_types) == {"none", "impact"}
                                                                   for s in BOX.skills)
    assert {"fist_peak_speed", "return_time", "rear_hand_height", "trunk_rot_before_peak", "com_vs_feet",
            "force"} <= set(BOX.measure_ids)
    assert {f.id for f in BOX.faults} == {"dropped_rear_hand", "slow_return", "arm_punch", "telegraph", "overreach"}
    assert {"legs_trunk_power", "fast_jab", "snap_back", "guard_up", "balance",
            "stance_guard_rhythm"} <= {r.id for r in BOX.rules}


def test_every_cue_is_unsigned_lore_and_no_rule_has_a_target() -> None:
    for p in (GOLF, BOX):
        assert p.faults and all(f.cue_status == "LORE" and f.signed_off_by is None for f in p.faults)
        assert not any(f.cue_showable for f in p.faults)
        assert all(r.target is None for r in p.rules) and not [r for r in p.rules if r.kind == "candidate"]


def test_t_values_stay_assumed_with_a_note() -> None:
    assert [c.name for c in GOLF.physics.coefficients.values() if c.needs_check] == ["iron_spin"]
    assert not [c for c in BOX.physics.coefficients.values() if c.needs_check]
    for p in (GOLF, BOX):
        for c in p.physics.coefficients.values():
            assert c.label == ASSUMED and c.basis and c.source
            if c.needs_check:
                assert "(T)" in c.note


def test_kit_tiers_follow_the_spec() -> None:
    tiers = {m.id: m.kit for m in GOLF.measures}
    assert tiers["face_angle"] == tiers["club_path"] == tiers["club_speed"] == "launch_monitor"
    assert tiers["start_line"] == tiers["curve_dir"] == "phone" and tiers["strike_point"] == "phone+tape"
    assert {m.id: m.kit for m in BOX.measures}["force"] == "bag_sensor"


CASES = [(name, i) for name, said in BLOCKED.items() for i in range(len(said))]


@pytest.mark.parametrize("name,i", CASES, ids=[f"{n}:{BLOCKED[n][i]}" for n, i in CASES])
def test_each_forbidden_entry_blocks_a_message(name: str, i: int) -> None:
    p = GOLF if name == packs.GOLF else BOX
    entry = p.guards.forbidden[i]
    out = screen(BLOCKED[name][i], p)
    assert out.blocked and out.shown is None and entry.text in out.hits
    with pytest.raises(packs.AdviceBlocked):
        packs.say(BLOCKED[name][i], p)


def test_every_forbidden_entry_has_its_test() -> None:
    assert len(BLOCKED[packs.GOLF]) == len(GOLF.guards.forbidden)
    assert len(BLOCKED[packs.BOXING]) == len(BOX.guards.forbidden)


@pytest.mark.parametrize("said", ["Spare a minute after the round?", "Keep the rear hand by your cheek.",
                                  "Your start line was 2.0 deg right of your best.", "Stop on wrist pain.",
                                  "Turn, don't slide.", "Your X-factor is your own: it is style.",
                                  "Hold your posture through impact.", "Snap it back to guard."])
def test_clean_messages_pass(said: str) -> None:
    assert not screen(said, GOLF).blocked and not screen(said, BOX).blocked


def test_the_solver_refuses_to_fly_a_golf_ball() -> None:
    with pytest.raises(PackError, match="never guessed"):
        ball_from_pack(GOLF)
    for key in ("drag_cd", "lift_cl"):
        with pytest.raises(PackError, match=key):
            coefficient(GOLF, key)
    assert golf.flight(GOLF)["refused"] and "drag_cd" in golf.flight(GOLF)["why"]
    assert GOLF.coefficient("drag_cd").pick() is None and GOLF.coefficient("lift_cl").pick() is None
    assert GOLF.coefficient("ball_mass").pick("high") == pytest.approx(0.04593)


def test_style_picks_rules_and_never_a_target() -> None:
    def ids(p, style):
        return {r.id for r in applicable_rules(p, style)}
    assert "curve_stock_fade" in ids(GOLF, {"stock_shot": "fade"})
    assert "curve_stock_draw" not in ids(GOLF, {"stock_shot": "fade"})
    assert "mirror_left" in ids(GOLF, {"handedness": "left"}) - ids(GOLF, {"handedness": "right"})
    shell = ids(BOX, {"guard": "philly_shell"})
    assert "guard_up_cross" not in shell and "shell_lead_shoulder" in shell
    assert "guard_up_cross" in ids(BOX, {"guard": "high_guard"}) and "guard_up" in shell


def test_the_load_ledger_counts_and_never_stops() -> None:
    for p, skills in ((GOLF, ("iron_full",)), (BOX, ("jab", "cross"))):
        assert all(not g.limits for g in p.guards.load)  # neither spec gives a limit
        led = LoadLedger(p.guards.load)
        for sk in skills:
            led.add(sk, date(2026, 12, 24), session="s", count=400)
            d = led.check(sk, date(2026, 12, 24), session="s")
            assert not d.stop and d.counts["session"].value == 400 and d.counts["session"].label == "COUNT"


# ---- the sessions and the pages -------------------------------------------------------------------------------

def run(tmp_path: Path, name: str, kit: str = "") -> tuple[str, dict]:
    out = tmp_path / name
    args = ["mock", "--pack", name, "--out", str(out)] + (["--kit", kit] if kit else [])
    assert cli.main(args) == 0
    assert cli.main(["report", str(out / "session.json"), "--out", str(out)]) == 0
    return (out / f"{name}_report.html").read_text(encoding="utf-8"), json.loads(
        (out / f"{name}_report.json").read_text(encoding="utf-8"))


def flat(html: str) -> str:
    return re.sub(r"\s+([:,.;)])", r"\1", re.sub(r"\s+", " ", check.visible_text(html)))


@pytest.mark.parametrize("name", packs.PACKS)
def test_every_page_has_the_mock_banner_the_ledger_and_the_gate(tmp_path: Path, name: str) -> None:
    html, js = run(tmp_path, name)
    text = flat(html)
    assert "[ MOCK ]" in text and "A made-up session" in text
    assert "The number ledger" in text and check.unsourced(html, js["numbers"]) == []
    assert all(ent["shown"] in text for ent in js["numbers"].values())
    assert "15.7 / d squared" in text and js["numbers"]["gate.k"]["shown"] == "15.7"
    assert not screen(text, packs.pack(name)).blocked


def test_the_golf_page_without_a_launch_monitor(tmp_path: Path) -> None:
    html, js = run(tmp_path, packs.GOLF)
    text = flat(html)
    for m in ("face angle: NOT MEASURED", "club path: NOT MEASURED", "club speed: NOT MEASURED",
              "strike point: NOT MEASURED"):
        assert m in text
    assert "Ball flight: not predicted" in text and "refuses to fly the ball" in text
    assert "LAUNCH MONITOR" not in text.split("The number ledger")[0].split("The launch-monitor tier")[0]
    called = [r["id"] for r in js["analysis"]["own_best"] if r.get("called")]
    assert called == ["pelvis_to_ball"]  # only the planted gap
    assert js["numbers"]["spec.spin.lo"]["label"] == "ASSUMED"
    assert all(ent["label"] != "PREDICTED (MOCK)" for ent in js["numbers"].values())  # no flight, no prediction


def test_the_golf_page_with_a_launch_monitor_tags_its_numbers(tmp_path: Path) -> None:
    html, js = run(tmp_path, packs.GOLF, "phone,watch,tape,launch_monitor")
    N = js["numbers"]
    assert N["ob.face_angle.median"]["tier"] == "launch_monitor" and N["ob.face_angle.median"]["label"] == "MOCK"
    assert N["ob.pelvis_to_ball.median"]["tier"] == "phone"
    assert "[ LAUNCH MONITOR ]" in flat(html) and "NOT MEASURED" not in flat(html)
    assert "face_angle" in [r["id"] for r in js["analysis"]["own_best"] if r.get("called")]


def test_the_boxing_page(tmp_path: Path) -> None:
    html, js = run(tmp_path, packs.BOXING)
    text = flat(html)
    assert "Your own best: jab (lead straight)" in text and "Your own best: cross (rear straight)" in text
    assert "Defence: guard and return" in text and "force: NOT MEASURED" in text and "No flight" in text
    called = [(sk["id"], r["id"]) for sk in js["analysis"]["skills"] for r in sk["own_best"] if r.get("called")]
    assert called == [("jab", "rear_hand_height"), ("cross", "trunk_rot_before_peak")]  # the two planted gaps
    rows = {sk["id"]: {r["id"] for r in sk["own_best"]} for sk in js["analysis"]["skills"]}
    assert "lead_hand_height" not in rows["jab"] and "rear_hand_height" not in rows["cross"]
    assert js["numbers"]["load.jab"]["shown"] == "48 jabs" and js["numbers"]["load.cross"]["shown"] == "48 crosses"


def test_only_shadow_and_bag_work_and_never_a_head_target() -> None:
    good = mock.boxing(cli.DEFAULT_SEED)
    for mode in ("sparring", "pads", None):
        with pytest.raises(PackdemoError, match="refused before anything is read"):
            session.check({**good, "mode": mode}, BOX)
    bad = json.loads(json.dumps(good))
    bad["strikes"][0]["target"] = "head"
    with pytest.raises(PackdemoError, match="head"):
        session.check(bad, BOX)
    bad = json.loads(json.dumps(good))
    bad["strikes"][0]["events"] = [{"kind": "impact", "time_s": 1.0}]  # a contact in shadow work
    with pytest.raises(PackdemoError):
        session.check(bad, BOX)
    bad = json.loads(json.dumps(good))
    bad["strikes"][0]["skill"] = "hook"
    with pytest.raises(PackdemoError):
        session.check(bad, BOX)


def test_bag_work_takes_the_watch_out_and_force_keeps_its_tier() -> None:
    s = mock.boxing(cli.DEFAULT_SEED)
    s["mode"] = "bag"
    s["kit"] = ["phone", "watch", "bag_sensor"]
    for st in s["strikes"]:
        st["events"] = [{"kind": "impact", "time_s": 1.0, "sources": ["sound"]}]
    rep = analysis.analyse(session.check(s, BOX), BOX)
    nm = {m["id"]: m["why"] for m in rep["not_measured"]}
    assert nm["fist_peak_speed"] == nm["return_time"] == analysis.BAG_NO_WATCH
    assert rep["force"]["median"] is not None and all(not r.get("called") for sk in rep["skills"]
                                                      for r in sk["own_best"])
    html, N = page.render(rep, BOX)
    assert N["force.median"]["tier"] == "bag_sensor" and "[ BAG SENSOR ]" in html
    assert "NOT MEASURED here" in flat(html)


def test_a_golf_curve_is_a_direction() -> None:
    s = mock.golf(cli.DEFAULT_SEED)
    s["strikes"][0]["measures"]["curve_dir"] = 0.5
    with pytest.raises(PackdemoError, match="direction"):
        session.check(s, GOLF)
