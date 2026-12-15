"""Shot types: targets: entries with a shot, a front-wall box and/or a floor zone; judging both parts; the camera
coverage check; the MOCK five-shot session; the check command. Owner: aryan.

Every number here is MOCK or ASSUMED (presets). placement and shotq run only as commands, in their own process.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest
import yaml

from targetmode import coverage as cv
from targetmode import shotmock, zone
from targetmode import targets as tg
from targetmode.__main__ import check, main
from targetmode.shots import NO_RULES, SHOTS, shot_id

BASE = {"session": "s", "target": {"from_forehand_wall_m": 0.8, "height_m": 1.78},
        "blocks": {"IMG_1": "B1", "IMG_2": "B2", "IMG_3": "B3"}}
RULE = {"tin_top_m": 0.48, "tin_clear_m": 0.15, "wall_x_tol_m": 0.4, "height_tol_m": 0.5}


# ---- session.yaml -------------------------------------------------------------------------------------------

def test_old_entries_load_exactly_as_before():
    raw = dict(BASE, targets={"B1": {"from_forehand_wall_m": 0.4, "height_m": 2.28}})
    p = tg.plan(raw)
    assert p.has_targets and not p.has_shots and p.shot_targets == {}
    assert tg.check_lines(p)[0].startswith("Block B1: 0.40 m from the forehand side wall, 2.28 m high")
    assert not any("shot" in ln or "ASSUMED" in ln for ln in tg.check_lines(p))


def test_a_shot_entry_with_presets_and_one_of_its_own():
    raw = dict(BASE, targets={"B1": {"shot": "Cross court", "wall": "preset", "floor": "preset"},
                              "B2": {"shot": "drop", "floor": {"from_forehand_wall_m": 0.4, "from_front_wall_m": 1.2}},
                              "B3": {"from_forehand_wall_m": 0.5, "height_m": 1.1}})
    p = tg.plan(raw)
    assert p.has_shots and list(p.shot_targets) == ["B1", "B2", "B3"]
    b1, b2, b3 = (p.shot_for(b) for b in ("B1", "B2", "B3"))
    assert b1.shot == "cross-court-drive" and b1.parts == ["wall", "floor"] and b1.presets == ("wall", "floor")
    assert (b1.wall.x_m, b1.wall.y_m) == SHOTS["cross-court-drive"].wall[:2]
    assert (b1.floor.x_m, b1.floor.z_m) == SHOTS["cross-court-drive"].floor[:2]
    assert b2.wall is None and b2.parts == ["floor"] and b2.floor.half_width_m == tg.FLOOR_HALF_M[0]
    assert b3.shot is None and b3.parts == ["wall"] and (b3.wall.x_m, b3.wall.y_m) == (0.5, 1.1)
    assert p.for_block("B2") is None and p.for_block("B1") == b1.wall
    lines = tg.check_lines(p)
    assert lines[0].startswith("Block B1: cross-court drive; front-wall box 3.60 m from the forehand side wall")
    assert "(the cross-court drive's preset)" in lines[0] and "in the zone needs both parts in" in lines[0]
    assert lines[1].startswith("Block B2: drop; floor zone for the first bounce 0.00 m to 0.90 m")
    assert lines[2].startswith("Block B3: shot not named; front-wall box 0.50 m")
    assert lines[-1].startswith("Every target number above is ASSUMED")


def test_a_block_without_an_entry_uses_the_session_target_as_a_wall_box():
    p = tg.plan(dict(BASE, targets={"B1": {"shot": "drop", "floor": "preset"}}))
    st = p.shot_for("B3")
    assert st.shot is None and st.source == tg.FROM_SESSION and (st.wall.x_m, st.wall.y_m) == (0.8, 1.78)


@pytest.mark.parametrize("entry,words", [
    ({"shot": "drop", "from_forehand_wall_m": 1, "height_m": 1}, "put the front-wall box's keys under wall:"),
    ({"shot": "smash", "wall": "preset"}, "is not one Ghost knows"),
    ({"wall": "preset"}, "preset needs a shot:"),
    ({"shot": "boast"}, "give wall: (a front-wall box), floor: (a floor landing zone) or both"),
    ({"shot": "drop", "floor": {"from_forehand_wall_m": 1, "from_front_wall_m": 12}}, "is off the floor"),
    ({"shot": "drop", "floor": {"from_forehand_wall_m": 1}}, "from_front_wall_m is missing"),
    ({"shot": "lob", "wall": {"from_forehand_wall_m": 1, "height_m": 5.2}}, "height_m"),
])
def test_bad_shot_entries_say_what_is_wrong(entry, words):
    with pytest.raises(tg.TargetError) as exc:
        tg.plan(dict(BASE, targets={"B1": entry}))
    assert words in str(exc.value)


def test_shot_names_and_rules():
    assert shot_id("Cross-court drive") == "cross-court-drive" and shot_id("volley_drop") == "volley-drop"
    assert shot_id("straight") == "straight-drive" and shot_id("smash") is None and shot_id(3) is None
    for sid in ("straight-drive", "cross-court-drive"):
        assert SHOTS[sid].skill == "fh_drive" and "fh_drive" in SHOTS[sid].rules_words()
        assert "LORE" in SHOTS[sid].rules_words()
    for sid in ("drop", "boast", "lob", "volley-drive", "volley-drop"):
        assert SHOTS[sid].faults == () and SHOTS[sid].rules_words().startswith(NO_RULES)
    assert SHOTS["boast"].side_wall and not SHOTS["drop"].side_wall


# ---- judging --------------------------------------------------------------------------------------------------

def _shot(hit: str, wall: tuple[float, float] | None = None, bounce: tuple[float, float] | None = None,
          unc: tuple[float, float] = (0.06, 0.15)) -> dict:
    o: dict = {"wall_label": "MOCK", "bounce_label": "MOCK"}
    comps = []
    if wall is not None:
        o.update(wall_x_m=wall[0], wall_y_m=wall[1])
        comps = [{"name": "height", "unc_m": 0.05, "margin_m": 0, "verdict": "pass"},
                 {"name": "aim", "unc_m": 0.05, "margin_m": 0, "verdict": "pass"}]
    else:
        o["wall_why"] = "no front-wall point (MOCK)"
    if bounce is not None:
        o.update(bounce_x_m=bounce[0], bounce_y_m=bounce[1], bounce_unc_x_m=unc[0], bounce_unc_y_m=unc[1])
    else:
        o["bounce_why"] = "ball lost before a bounce (MOCK)"
    return {"hit_id": hit, "outcome": o, "components": comps}


DRIVE = tg.ShotTarget("d", "straight-drive", tg.BlockTarget("d", 0.8, 1.9, 0.4, 0.4), tg.FloorZone(0.5, 7.2, 0.5, 1.0))


def test_the_floor_zone_judges_the_first_bounce_with_its_uncertainty():
    f = DRIVE.floor
    assert zone.judge_floor(_shot("a", bounce=(0.4, 7.0)), f).verdict == zone.IN
    short = zone.judge_floor(_shot("b", bounce=(0.4, 5.5)), f)
    assert short.verdict == zone.MISS and short.ways == ["floor.short"]
    wide = zone.judge_floor(_shot("c", bounce=(1.4, 8.6)), f)
    assert wide.verdict == zone.MISS and wide.ways == ["floor.long", "floor.backhand"]
    assert zone.judge_floor(_shot("d", bounce=(0.4, 8.25)), f).verdict == zone.UNSURE  # 0.05 m in, unc 0.15
    nm = zone.judge_floor(_shot("e"), f)
    assert nm.verdict == zone.NOT_MEASURED and "ball lost" in nm.why
    # the zone's edge on the side wall sets no limit: a bounce on (or just past) the wall counts as on it
    assert zone.floor_margins(-0.02, 7.2, f)[0] == pytest.approx(1.0)


def test_in_needs_both_parts_and_a_part_not_measured_is_never_counted():
    rule = RULE
    both = zone.judge_shot(_shot("a", (0.8, 1.9), (0.4, 7.0)), DRIVE, rule)
    assert both.zone == zone.IN and set(both.parts) == {"wall", "floor"}
    floor_miss = zone.judge_shot(_shot("b", (0.8, 1.9), (0.4, 5.0)), DRIVE, rule)
    assert floor_miss.zone == zone.MISS and floor_miss.ways == ["floor.short"]
    wall_miss = zone.judge_shot(_shot("c", (0.8, 1.0), (0.4, 7.0)), DRIVE, rule)
    assert wall_miss.zone == zone.MISS and wall_miss.ways == ["wall.low"]
    nm = zone.judge_shot(_shot("d", (0.8, 1.0)), DRIVE, rule)  # a wall miss, but no bounce found
    assert nm.zone == zone.NOT_MEASURED
    hidden = zone.judge_shot(_shot("e", (0.8, 1.9), (0.4, 7.0)), DRIVE, rule, {"floor": "out of view (MOCK)"})
    assert hidden.zone == zone.NOT_SCORED and hidden.parts["wall"].verdict == zone.IN
    unsure = zone.judge_shot(_shot("f", (0.8, 1.9), (0.4, 8.25)), DRIVE, rule)
    assert unsure.zone == zone.UNSURE
    n = zone.tally_shots([both, floor_miss, wall_miss, nm, unsure])
    assert (n["in"], n["miss"], n["unsure"], n["not_measured"], n["with_all"], n["nm_missed"]) == (1, 2, 1, 1, 4, 1)
    assert n["ways"] == {"floor.short": 1, "wall.low": 1}
    assert n["parts"]["wall"]["in"] == 3 and n["parts"]["wall"]["miss"] == 2 and n["parts"]["floor"]["with"] == 4


def test_a_floor_only_block_needs_no_front_wall_target():
    st = tg.ShotTarget("drop", "drop", None, tg.FloorZone(0.5, 1.0, 0.5, 0.7))
    labels = {"target": {"from_forehand_wall_m": 9, "height_m": 9}, "rule": RULE,
              "shots": [_shot("a", None, (0.4, 1.2)), _shot("b", None, (0.4, 2.5))]}
    js = zone.judge_shots(labels, st)
    assert [j.zone for j in js] == [zone.IN, zone.MISS] and js[1].ways == ["floor.long"]


# ---- the camera --------------------------------------------------------------------------------------------

def test_camera_spots_parse_and_refuse_with_reasons():
    assert cv.parse_spot(None) is None and cv.parse_spot("Centre back wall") is cv.SPOTS["centre-back-wall"]
    s = cv.parse_spot({"from_forehand_wall_m": 3.2, "from_front_wall_m": 9.6, "height_m": 2.3, "pitch_deg": -35,
                       "frame": "1920x1080"})
    assert (s.id, s.width, s.height, s.yaw_deg) == ("session", 1920, 1080, 0.0)
    for bad, words in (("roof", "not a named spot"), ({"height_m": 2}, "from_forehand_wall_m is missing"),
                       ({"from_forehand_wall_m": 1, "height_m": 2}, "give from_front_wall_m or behind_glass_m"),
                       ({"from_forehand_wall_m": 1, "height_m": 2, "from_front_wall_m": 9, "tilt": 3}, "unknown"),
                       ({"from_forehand_wall_m": 1, "height_m": "high", "from_front_wall_m": 9}, "must be a number")):
        with pytest.raises(tg.TargetError) as exc:
            cv.parse_spot(bad)
        assert words in str(exc.value)


def _presets() -> dict[str, tg.ShotTarget]:
    return {sid: tg.ShotTarget(sid, sid, tg.BlockTarget(sid, *s.wall) if s.wall else None,
                               tg.FloorZone(*s.floor) if s.floor else None) for sid, s in SHOTS.items()}


EXPECTED = {  # (front-wall box, floor zone) points in view of 9, PREDICTED by placement's model
    "centre-back-wall": {"straight-drive": (9, 9), "cross-court-drive": (9, 9), "drop": (9, 9), "boast": (9, 9),
                         "lob": (0, 2), "volley-drive": (9, 9), "volley-drop": (9, 9)},
    "backhand-corner": {"straight-drive": (6, 9), "cross-court-drive": (6, 5), "drop": (9, 9), "boast": (9, 9),
                        "lob": (0, 6), "volley-drive": (6, 9), "volley-drop": (9, 9)},
}


@pytest.mark.parametrize("hand", ["right", "left"])
def test_each_presets_coverage_at_the_two_named_spots(hand):
    sts = _presets()
    covs = cv.check(sts, list(cv.SPOTS.values()), hand)
    assert [c.spot.id for c in covs] == list(cv.SPOTS)
    for c in covs:
        assert c.checked and c.checks["wall_map"] and c.checks["floor_map"] and c.checks["body"]
        got = {sid: (c.get(sid, "wall").n_in, c.get(sid, "floor").n_in) for sid in sts}
        assert got == EXPECTED[c.spot.id], c.spot.id
        for sid in sts:
            for part in ("wall", "floor"):
                pc = c.get(sid, part)
                assert pc.n == 9 and pc.scored == (pc.n_in == 9)
    centre = covs[0]
    lob = cv.verdict_line(centre, sts["lob"], "wall")
    assert lob == ("lob front-wall box: 0 of 9 points in view at the centre back-wall spot (PREDICTED); not scored: "
                   "all of the front-wall box is out of view at the centre back-wall spot, so a front-wall point "
                   "there would never be found and the count would lean")
    assert cv.verdict_line(centre, sts["cross-court-drive"], "floor") == (
        "cross-court drive floor zone: 9 of 9 points in view at the centre back-wall spot (PREDICTED), so it is "
        "scored")
    corner = covs[1]
    assert "part of the front-wall box (its top) is out of view at the old backhand-corner spot" in \
        cv.verdict_line(corner, sts["straight-drive"], "wall")
    assert "part of the floor zone (its deep end)" in cv.verdict_line(corner, sts["cross-court-drive"], "floor")
    assert corner.checks["floor_seen_to_z_m"] < centre.checks["floor_seen_to_z_m"]


def test_not_scored_names_the_parts_and_a_failed_run_checks_nothing():
    sts = _presets()
    cov = cv.check({"lob": sts["lob"], "drop": sts["drop"]}, [cv.SPOTS["centre-back-wall"]])[0]
    ns = cov.not_scored("lob", ["wall", "floor"])
    assert set(ns) == {"wall", "floor"} and "most of the floor zone is out of view" in ns["floor"]
    assert cov.not_scored("drop", ["wall", "floor"]) == {}
    rec = json.loads(json.dumps(cov.record()))
    assert rec["label"] == "PREDICTED" and rec["spot"]["id"] == "centre-back-wall" and len(rec["parts"]) == 4
    blind = cv.Coverage(cv.SPOTS["centre-back-wall"], why="placement stopped (MOCK)")
    assert not blind.checked and blind.not_scored("lob", ["wall"]) == {}


def test_a_spot_that_cannot_solve_the_floor_map_scores_no_floor_zone():
    up = cv.parse_spot({"from_forehand_wall_m": 3.2, "from_front_wall_m": 9.6, "height_m": 2.3, "pitch_deg": 10,
                        "name": "a spot tilted up (MOCK)"})
    cov = cv.check({"drop": _presets()["drop"]}, [up])[0]
    pc = cov.get("drop", "floor")
    assert pc.n_in == pc.n and not pc.map_ok and not pc.scored
    assert pc.why(up) == "the floor map can't be solved from a spot tilted up (MOCK)"


# ---- the MOCK session and the command line ------------------------------------------------------------------

@pytest.fixture(scope="module")
def shot_session(tmp_path_factory):
    return shotmock.write(tmp_path_factory.mktemp("shots") / "data")


def test_the_mock_session_is_mock_everywhere(shot_session):
    import pyarrow.parquet as pq

    proc, raw = shot_session
    info = yaml.safe_load((raw / "session.yaml").read_text())
    assert info["mock"] is True and info["camera_spot"] == "centre-back-wall"
    p = tg.plan(info)
    assert [st.shot for st in p.shot_targets.values()] == ["straight-drive", "cross-court-drive", "drop", "boast",
                                                           "lob"]
    rows = pq.read_table(proc / "hits.parquet").to_pylist()
    assert rows and all("MOCK" in str(r["flags"]) for r in rows)
    assert [r["block"] for r in rows].count("straight") == len(shotmock.PLAN["straight"])
    b = json.loads((proc / "bounces.json").read_text())
    assert b["label"] == "MOCK" and all(x["label"] == "MOCK" for x in b["bounces"] if x["found"])
    assert all(math.isfinite(x["bounce_x_m"]) for x in b["bounces"] if x["found"])


def test_check_prints_each_shot_its_target_and_what_the_spot_can_score(shot_session):
    _, raw = shot_session
    code, text = check(raw)
    assert code == 0, text
    assert "Block drop: drop; floor zone for the first bounce 0.00 m to 1.00 m from the forehand side wall" in text
    assert "Camera (PREDICTED by placement's pinhole model, from ASSUMED spot numbers):" in text
    assert ("Block straight: straight drive front-wall box: 9 of 9 points in view at the centre back-wall spot "
            "(PREDICTED), so it is scored") in text
    assert "Block lob: lob floor zone: 2 of 9 points in view at the centre back-wall spot (PREDICTED); not scored" \
        in text
    assert "the side-wall hit is not measured" in text
    assert "Block boast (boast): no shot-specific rules yet" in text
    assert "Block cross (cross-court drive): the squash spec's forehand drive faults (fh_drive)" in text


def test_without_a_camera_spot_check_shows_both_named_spots(tmp_path, shot_session):
    _, raw = shot_session
    info = yaml.safe_load((raw / "session.yaml").read_text())
    info.pop("camera_spot")
    (tmp_path / "session.yaml").write_text(yaml.safe_dump(info))
    code, text = check(tmp_path)
    assert code == 0, text
    assert "session.yaml has no camera_spot:" in text
    assert "Block straight: straight drive front-wall box: 6 of 9 points in view at the old backhand-corner spot" \
        in text
    assert text.count("Block lob: lob front-wall box: 0 of 9") == 2


def test_check_refuses_a_bad_camera_spot(tmp_path, shot_session):
    _, raw = shot_session
    info = yaml.safe_load((raw / "session.yaml").read_text())
    info["camera_spot"] = "on the roof"
    (tmp_path / "session.yaml").write_text(yaml.safe_dump(info))
    code, text = check(tmp_path)
    assert code == 2 and "not a named spot" in text


def test_mock_shots_command_writes_the_session(tmp_path, capsys):
    assert main(["mock", "--shots", "--out", str(tmp_path / "m")]) == 0
    assert shotmock.NAME in capsys.readouterr().out
    assert (tmp_path / "m" / "processed" / "sessions" / shotmock.NAME / "bounces.json").is_file()


# ---- the web page's copies (app/ghost/target/shots.ts and target.ts) ---------------------------------------------

WEB = Path(__file__).resolve().parents[3] / "app" / "ghost" / "target"


def test_the_web_pages_presets_and_spots_are_this_packages():
    ts = (WEB / "shots.ts").read_text(encoding="utf-8")
    rows = re.findall(r'\{ id: "([\w-]+)", words: "([^"]+)", wall: \[([^\]]+)\], floor: \[([^\]]+)\]', ts)
    assert [r[0] for r in rows] == list(SHOTS)
    for sid, words, wall, floor in rows:
        s = SHOTS[sid]
        assert words == s.words
        assert tuple(map(float, wall.split(","))) == s.wall and tuple(map(float, floor.split(","))) == s.floor, sid
        row = ts.split(f'id: "{sid}"')[1].split("{ id:")[0]
        assert ("rules: NO_RULES" in row) == (not s.faults) and ("rules: FH_DRIVE_RULES" in row) == bool(s.faults), sid
        assert ("sideWall: true" in row) == s.side_wall, sid
    assert 'NO_RULES = "No shot-specific rules yet' in ts
    keys = ("hfov_deg", "from_forehand_wall_m", "from_front_wall_m", "height_m", "yaw_deg", "pitch_deg", "width",
            "height")
    for sid, spot in cv.SPOTS.items():
        m = re.search(r'\{ id: "' + sid + r'".*?' + "".join(rf", {k}: (-?[\d.]+)" for k in keys), ts)
        assert m, sid
        vals = tuple(map(float, m.groups()))
        assert vals == (106.0, spot.from_forehand_wall_m, spot.from_front_wall_m, spot.height_m, spot.yaw_deg,
                        spot.pitch_deg, spot.width, spot.height), sid
        assert spot.words in ts
    assert "MARGIN_PX = 20" in ts and "services/placement" not in ts


def test_the_web_pages_shot_snippet_parses():
    """The snippet shots.test.ts checks toYaml writes (keep the two copies the same)."""
    snippet = ("camera_spot: centre-back-wall\ntargets:\n"
               "  cross:\n    shot: cross-court-drive\n    wall:\n      from_forehand_wall_m: 3.60\n"
               "      height_m: 1.90\n"
               "      half_width_m: 0.50\n      half_height_m: 0.50\n    floor:\n      from_forehand_wall_m: 5.60\n"
               "      from_front_wall_m: 7.20\n      half_width_m: 0.80\n      half_length_m: 1.00\n"
               "  drop:\n    shot: drop\n    floor:\n      from_forehand_wall_m: 0.50\n      from_front_wall_m: 1.00\n"
               "      half_width_m: 0.50\n      half_length_m: 0.70\n"
               "  deep:\n    from_forehand_wall_m: 0.40\n    height_m: 2.28\n    half_width_m: 0.40\n"
               "    half_height_m: 0.50\n")
    raw = yaml.safe_load(yaml.safe_dump(BASE) + snippet)
    p = tg.plan(raw)
    assert [st.shot for st in p.shot_targets.values()] == ["cross-court-drive", "drop", None]
    assert p.shot_targets["drop"].parts == ["floor"] and p.shot_targets["cross"].floor.half_width_m == 0.8
    assert cv.parse_spot(raw["camera_spot"]) is cv.SPOTS["centre-back-wall"]
    assert "toYaml([cross, drop, plain]" in (WEB / "shots.test.ts").read_text(encoding="utf-8")
