"""Tests for --wall-calibration and map_hash: the contracts, the widening, label caps, the CLI, L7. Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from shotq import calibration as cb
from shotq import maphash as mh
from shotq import mock
from shotq import outcomes as oc
from shotq import reel as rl
from shotq import rule as ru
from shotq import validate as va
from shotq import wallcal as wc
from shotq.__main__ import main
from shotq.tests.test_calibration import good as bounce_good
from shotq.tests.test_io_cli import _real, _session

SESSIONS = {mock.SESSION, "sess"}
WALL_A = {"source": "hand-clicked", "clicked_by": "aryan", "tin_left": [100, 800], "tin_right": [1800, 800],
          "service_left": [110, 500], "service_right": [1790, 500]}
FLOOR_A = {"source": "hand-clicked", "clicked_by": "aryan", "lines": {"short": [[100, 900], [1800, 900]]},
           "t_left": [500, 950]}
EYE = {"wall_px": {"A": WALL_A}, "floor_px": {"A": FLOOR_A}}
VECTOR = {"source": "hand-clicked", "clicked_by": "aryan", "frame": 3, "note": "x", "tin_left": [10, 300.5],
          "tin_right": [600.25, 300], "lines": {"short": [[1, 2], [3.5, 4.0004]]}}


def wall_hash(block: dict = WALL_A, spot: str = "A") -> dict:
    return {"of": "wall_px", "spot": spot, "sha256": mh.digest(block, "wall_px")}


def good(**over) -> dict:
    """A wall-calibration.json in the fixed contract wall-calibration-v1 (numbers made up)."""
    data = {"schema": "wall-calibration-v1", "session": mock.SESSION, "made_by": "mapclick.walltest",
            "report_only": True, "created_utc": "2026-12-15T10:00:00Z", "label": "MEASURED", "n_visible": 22,
            "n_found": 20, "n_scored": 19, "cover_k": 2.5, "image_scale": {"across": 1.5, "up": 2.0},
            "coverage_before": {"A": 0.7}, "coverage_after": {"A": 0.95},
            "bars": {"A_coverage": 0.90, "A_found": 0.70}, "verdict": {"A": "FAIL"},
            "note": "scales from at most 19 hits of one session", "map_hash": wall_hash()}
    data.update(over)
    return data


def cal(**over) -> wc.WallCalibration:
    return wc.check(good(**over), SESSIONS)


# ---- map-hash-v1 ---------------------------------------------------------------------------------------------------

def test_map_hash_is_the_contracts_test_vector_and_ignores_provenance():
    assert mh.digest(VECTOR, "floor_px") == "272f3e7e62a62322d80b56f7ee7570113b24019eb3deaff1025b78335840a0e5"
    no_lines = {k: v for k, v in VECTOR.items() if k != "lines"}
    assert mh.digest(no_lines, "wall_px") == "41d740165897d75861f0a496c27cd5879ef80bae36bd8f8e49d29aed82292a2c"
    other = dict(VECTOR, source="someone else", clicked_by="x", note="y", frame=9, date="2026-12-15")
    assert mh.digest(other, "floor_px") == mh.digest(VECTOR, "floor_px")
    assert mh.digest(dict(VECTOR, tin_left=[10.0004, 300.5]), "floor_px") == mh.digest(VECTOR, "floor_px")
    assert mh.digest(dict(VECTOR, tin_left=[10.01, 300.5]), "floor_px") != mh.digest(VECTOR, "floor_px")
    assert mh.digest(VECTOR, "wall_px") != mh.digest(VECTOR, "floor_px") and mh.digest(None, "wall_px") is None


def test_mismatch_says_why_in_plain_words():
    stored = mh.parse(wall_hash(), "wall_px")
    assert mh.mismatch(stored, EYE) == ""
    assert mh.mismatch(dict(stored, spot="a"), {"wall_px": {" a ": WALL_A}}) == ""  # found as measure finds it
    moved = {"wall_px": {"A": dict(WALL_A, tin_left=[101, 800])}}
    assert "different wall_px spot A" in mh.mismatch(stored, moved) and "rerun the court test" in mh.mismatch(
        stored, moved)
    assert "no longer has" in mh.mismatch(stored, {"wall_px": {"B": WALL_A}})
    for bad in (None, {"of": "floor_px", "spot": "A", "sha256": "0" * 64}, {"of": "wall_px", "spot": "A"},
                {"of": "wall_px", "spot": "A", "sha256": "0" * 63}, {"of": "wall_px", "spot": "", "sha256": "0" * 64},
                {"of": "wall_px", "spot": "A", "sha256": "G" * 64, }):
        with pytest.raises(mh.MapHashError, match="map-hash-v1"):
            mh.parse(bad, "wall_px")


# ---- the wall contract ---------------------------------------------------------------------------------------------

def test_a_good_wall_file_keeps_the_contract():
    c = cal()
    assert (c.session, c.label, c.n_scored, c.spot) == (mock.SESSION, "MEASURED", 19, "A")
    assert c.image_scale == (1.5, 2.0)  # (across, up)
    assert c.map_hash == wall_hash() and c.fields["verdict"] == {"A": "FAIL"}
    assert cal(image_scale={"across": 1, "up": 1.0}).image_scale == (1.0, 1.0)


@pytest.mark.parametrize("over, words", [
    ({"schema": "bounce-calibration-v1"}, "schema"),
    ({"session": "another-session"}, "for session 'another-session'"),
    ({"made_by": "bounce.courttest"}, "made_by"),
    ({"report_only": False}, "report_only"),
    ({"label": "GUESSED"}, "label"),
    ({"cover_k": 2.0}, "cover_k"),
    ({"image_scale": {"across": 0.9, "up": 1.2}}, "below 1.0"),
    ({"image_scale": {"across": float("nan"), "up": 1.2}}, "not a finite number"),
    ({"image_scale": {"across": True, "up": 1.2}}, "not a finite number"),
    ({"image_scale": [1.0, 1.0]}, "image_scale"),
    ({"n_scored": 0, "n_found": 0}, "n_scored is 0"),
    ({"n_scored": 21}, "do not add up"),
    ({"n_visible": 1.5}, "not a count"),
    ({"verdict": {"A": "NOT RUN"}}, "NOT RUN"),
    ({"verdict": {"A": "MAYBE"}}, "verdict.A"),
    ({"note": 3}, "note"),
    ({"map_hash": {"of": "floor_px", "spot": "A", "sha256": "0" * 64}}, "map-hash-v1"),
    ({"map_hash": None}, "map-hash-v1"),
])
def test_a_wall_file_that_breaks_the_contract_is_refused_in_plain_words(over, words):
    with pytest.raises(wc.WallCalibrationError, match="wall calibration refused") as e:
        cal(**over)
    assert words in str(e.value)


def test_a_missing_key_or_not_an_object_is_refused():
    for key in wc.KEYS:
        with pytest.raises(wc.WallCalibrationError, match=key):
            wc.check({k: v for k, v in good().items() if k != key}, SESSIONS)
    with pytest.raises(wc.WallCalibrationError, match="not a JSON object"):
        wc.check([good()], SESSIONS)


def test_widen_scales_each_axis_and_never_narrows():
    c = cal()
    w = wc.widen(0.02, c)
    assert (w.unc_x_m, w.unc_y_m, w.stated_m, w.how) == (pytest.approx(0.03), pytest.approx(0.04), 0.02, wc.APPLIED)
    one = wc.widen(0.02, cal(image_scale={"across": 1.0, "up": 1.0}))
    assert (one.unc_x_m, one.unc_y_m) == (0.02, 0.02)
    for bad in (None, float("nan"), -0.01, "x"):
        w = wc.widen(bad, c)
        assert w.how == wc.NOT_APPLIED and w.unc_x_m is None and "unlabelled" in w.why


def test_the_rule_uses_the_axis_it_needs_and_the_map_part_as_before():
    o = ru.Outcome("h", wall_x_m=0.8, wall_y_m=1.78, wall_unc_m=0.02, wall_label="MEASURED")
    t = ru.Target(0.8, 1.78)
    plain = {c.name: c.unc_m for c in ru.components(o, t, "wall")[0]}
    assert plain["aim"] == plain["height"] == pytest.approx(ru.wall_unc(0.02))
    o.wall_unc_x_m, o.wall_unc_y_m = 0.03, 0.05
    got = {c.name: c.unc_m for c in ru.components(o, t, "wall")[0]}
    assert got["aim"] == pytest.approx(ru.wall_unc(0.03)) and got["height"] == pytest.approx(ru.wall_unc(0.05))
    o.wall_unc_x_m, o.wall_unc_y_m = 0.001, 0.001  # never narrower than the stated wall_unc_m
    assert {c.name: c.unc_m for c in ru.components(o, t, "wall")[0]} == plain
    o.wall_label = "PREDICTED"
    o.wall_unc_x_m, o.wall_unc_y_m = 0.03, 0.05
    got = {c.name: c.unc_m for c in ru.components(o, t, "wall")[0]}
    assert got["aim"] == pytest.approx(ru.wall_unc(0.03, True))


def test_the_reel_caption_prints_both_wall_uncertainties_only_when_they_differ():
    t = ru.Target(0.8, 1.78)
    o = ru.Outcome("h", wall_x_m=0.8, wall_y_m=1.78, wall_unc_m=0.02, wall_label="MEASURED")
    line = rl.caption(rl.Pick("best", 1, ru.label_shot(o, t, "wall")), o, t, 1, (None, "PREDICTED"))[1]
    assert line.endswith(f"+/-{ru.wall_unc(0.02):.3f} m with map error") and "across" not in line
    o.wall_unc_x_m, o.wall_unc_y_m = 0.03, 0.05
    line = rl.caption(rl.Pick("best", 1, ru.label_shot(o, t, "wall")), o, t, 1, (None, "PREDICTED"))[1]
    assert f"+/-{ru.wall_unc(0.05):.3f} m high, +/-{ru.wall_unc(0.03):.3f} m across with map error" in line


# ---- outcomes.build ------------------------------------------------------------------------------------------------

def test_build_widens_the_wall_points_of_its_spot_and_caps_their_labels():
    m = _real(mock.make(2, 20, 2))
    eye = {"wall_px": {"A": WALL_A}}
    plain, _, _ = oc.build(m["session"], m["rows"], m["bounces"], eye, False, wall_hand_clicked=True)
    for label, expect in (("MEASURED", "MEASURED"), ("PREDICTED", "PREDICTED"), ("MOCK", "MOCK")):
        outs, infos, note = oc.build(m["session"], m["rows"], m["bounces"], eye, False, wall_hand_clicked=True,
                                     wall_calibration=cal(label=label))
        walls = [o for o in outs if o.wall_x_m is not None]
        assert walls and {o.wall_label for o in walls} == {expect}
        assert {o.bounce_label for o in outs if o.bounce_x_m is not None} == {"MEASURED"}  # the bounce is not touched
        assert note["wall_calibration"]["label"] == label and note["wall_calibration"]["spot"] == "A"
        for o0, o, inf in zip(plain, outs, infos):
            assert (o.wall_x_m, o.wall_y_m, o.wall_unc_m) == (o0.wall_x_m, o0.wall_y_m, o0.wall_unc_m)
            assert o.wall_unc_x_m == pytest.approx(1.5 * o0.wall_unc_m)
            assert o.wall_unc_y_m == pytest.approx(2.0 * o0.wall_unc_m)
            assert inf.wall_calibration["how"] == wc.APPLIED
    assert note["wall_calibration"]["wall_points"] == {"widened": 20, "not_applied": 0, "other_spot": 0}


def test_wall_points_of_another_spot_are_left_as_stated_and_mock_stays_mock():
    m = mock.make(4, 12, 2)
    for r in m["rows"][:5]:
        r["cam_spot"] = "B"
    outs, infos, note = oc.build(m["session"], m["rows"], m["bounces"], {}, True, wall_calibration=cal())
    assert all(o.wall_unc_x_m is None for o in outs[:5]) and all(o.wall_unc_x_m is not None for o in outs[5:])
    assert all(inf.wall_calibration["how"] == wc.NOT_APPLIED for inf in infos[:5])
    assert {o.wall_label for o in outs} == {"MOCK"}  # a MEASURED calibration never lifts a MOCK label
    assert note["wall_calibration"]["wall_points"]["other_spot"] == 5 and "another spot" in note["wall_calibration"][
        "warning"]


# ---- the bounce calibration's optional map_hash -------------------------------------------------------------------

def test_a_bounce_calibration_without_map_hash_reads_as_before_and_one_with_it_is_checked():
    old = cb.check(bounce_good(), SESSIONS)
    assert old.map_hash is None and "map_hash" not in old.fields
    cb.check_map(old, {})  # nothing to check against: accepted
    fh = {"of": "floor_px", "spot": "A", "sha256": mh.digest(FLOOR_A, "floor_px")}
    new = cb.check(bounce_good(map_hash=fh), SESSIONS)
    assert new.map_hash == fh and new.fields["map_hash"] == fh
    cb.check_map(new, EYE)
    with pytest.raises(cb.CalibrationError, match="different floor_px spot A"):
        cb.check_map(new, {"floor_px": {"A": dict(FLOOR_A, t_left=[501, 950])}})
    with pytest.raises(cb.CalibrationError, match="optional"):
        cb.check(bounce_good(map_hash={"of": "wall_px", "spot": "A", "sha256": "0" * 64}), SESSIONS)
    assert cb.describe(new, [])["map_hash"] == fh and "not checked" in cb.describe(old, [])["map_hash_check"]


# ---- the command line ---------------------------------------------------------------------------------------------

def _file(tmp: Path, data: dict, name: str) -> Path:
    p = tmp / name
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_label_with_a_wall_calibration_records_it_and_widens_the_wall(tmp_path, capsys):
    folder, hits, bj = _session(tmp_path, mock.make(1, 30, 2), EYE)
    cf = _file(tmp_path, good(label="MOCK"), "wall-calibration.json")
    out, out2 = tmp_path / "out", tmp_path / "out2"
    args = ["label", "--session", str(folder), "--hits", str(hits), "--rule", "wall"]
    assert main(args + ["--wall-calibration", str(cf), "--out", str(out)]) == 0
    rep = json.loads((out / "labels.json").read_text())
    assert rep["inputs"]["wall_calibration"] == str(cf) and rep["report_only"] is True and rep["label"] == "MOCK"
    used = rep["labels_how"]["wall_calibration"]
    assert used["image_scale"] == {"across": 1.5, "up": 2.0} and used["map_hash"] == wall_hash()
    assert all(s["wall_unc_calibration"]["how"] == wc.APPLIED for s in rep["shots"])
    for s in rep["shots"]:
        stated = s["wall_unc_calibration"]["stated_wall_unc_m"]
        comps = {c["name"]: c["unc_m"] for c in s["components"]}
        assert comps["aim"] == pytest.approx(ru.wall_unc(1.5 * stated), abs=1e-5)  # labels.json rounds
        assert comps["height"] == pytest.approx(ru.wall_unc(2.0 * stated), abs=1e-5)
    assert "Wall calibration" in (out / "labels.md").read_text()
    assert "wall unc widened by" in capsys.readouterr().out
    assert main(args + ["--out", str(out2)]) == 0
    rep2 = json.loads((out2 / "labels.json").read_text())
    assert rep2["labels_how"]["wall_calibration"] is None and "No wall calibration" in (out2 / "labels.md").read_text()
    assert rep["counts"]["uncertain"] >= rep2["counts"]["uncertain"]


@pytest.mark.parametrize("data, eye, words", [
    (good(session="2026-12-11-data1-back"), EYE, "for session"),
    (good(image_scale={"across": 0.9, "up": 1.0}), EYE, "below 1.0"),
    (good(), {"wall_px": {"A": dict(WALL_A, tin_left=[120, 800])}}, "different wall_px spot A"),
    (good(), {"wall_px": {"B": WALL_A}}, "no longer has"),
    (good(), None, "no longer has"),
])
def test_label_refuses_a_bad_wall_calibration_with_exit_2_and_writes_nothing(tmp_path, capsys, data, eye, words):
    folder, hits, bj = _session(tmp_path, mock.make(1, 12, 2), eye)
    out = tmp_path / "out"
    assert main(["label", "--session", str(folder), "--hits", str(hits), "--wall-calibration",
                 str(_file(tmp_path, data, "w.json")), "--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert "wall calibration refused" in err and words in err
    assert not (out / "labels.json").exists()


def test_label_refuses_a_bounce_calibration_made_with_another_floor_map(tmp_path, capsys):
    fh = {"of": "floor_px", "spot": "A", "sha256": mh.digest(FLOOR_A, "floor_px")}
    eye = {"wall_px": {"A": WALL_A}, "floor_px": {"A": dict(FLOOR_A, lines={"short": [[100, 901], [1800, 900]]})}}
    folder, hits, bj = _session(tmp_path, mock.make(1, 12, 2), eye)
    args = ["label", "--session", str(folder), "--hits", str(hits), "--bounces", str(bj), "--bounce-calibration"]
    assert main(args + [str(_file(tmp_path, bounce_good(map_hash=fh), "c.json")), "--out", str(tmp_path / "o")]) == 2
    err = capsys.readouterr().err
    assert "bounce calibration refused" in err and "different floor_px spot A" in err
    assert main(args + [str(_file(tmp_path, bounce_good(), "c0.json")), "--out", str(tmp_path / "o0")]) == 0


def test_validate_real_reports_the_wall_calibration(tmp_path):
    folder, hits, bj = _session(tmp_path, mock.make(1, 30, 2), EYE)
    cf = _file(tmp_path, good(), "w.json")
    rows = {r["id"]: r for r in va.real(folder, hits, bj, False, wall_calibration=cf)}
    assert rows["Q5"]["value"] == [str(cf), "MEASURED", "A", {"across": 1.5, "up": 2.0}, 19]
    assert {r["id"]: r for r in va.real(folder, hits, bj, False)}["Q5"]["value"] is None
    assert va.main(["--real", "--session", str(folder), "--hits", str(hits), "--wall-calibration",
                    str(_file(tmp_path, good(session="x"), "w2.json"))]) == 2


# ---- L7 ------------------------------------------------------------------------------------------------------------

def test_l7_small():
    rows = {r["id"]: r for r in va.check_wall_calibration(0, 3)}
    assert set(rows) == {"L7a", "L7b", "L7c", "L7d", "L7e", "L7f"} and all(r["label"] == "MOCK" for r in rows.values())
    ref, before, after, _ = rows["L7a"]["value"]
    assert after <= before and "not pre-registered" in rows["L7a"]["what"]
    assert rows["L7b"]["verdict"] == "PASS" and rows["L7f"]["verdict"] == "PASS" and rows["L7f"]["value"] == 0
    scales = rows["L7e"]["value"]  # at x0.5, x1, x2, x3: across, up
    assert all(x >= 1.0 for level in scales for x in level) and scales[3][0] > scales[1][0]


def test_l7_bars_and_settings_are_the_ones_committed_before_its_first_run():
    assert (va.BAR_L7A_RECOVERED, va.WALL_CAL_NOISE, va.WALL_CAL_RISING, va.WALL_CAL_LEVELS) == (
        0.75, 2.0, (1.0, 2.0, 3.0), (0.5, 1.0, 2.0, 3.0))
    assert (va.WALL_CAL_MARKS, va.WALL_SESSION_BASE, va.WALL_TEST_BASE) == (20, 70_000, 80_000)
    assert (mock.WALL_MARK_SD_M, mock.WALL_COVER_K) == (0.01, 2.5)


def test_the_simulated_wall_court_test_finds_the_real_noise_and_never_goes_below_1():
    big = mock.wall_courttest(0, 3.0, 4000)
    small = mock.wall_courttest(0, 0.5, 4000)
    assert min(small["image_scale"]) >= 1.0 and big["image_scale"][0] > 3.0 and big["image_scale"][1] > 3.0
    assert mock.wall_courttest(1, 1.0)["n_scored"] == 20 and mock.wall_courttest(1, 1.0)["label"] == "MOCK"


def test_wall_noise_scale_moves_the_wall_noise_only():
    a, b = mock.make(3, 30, 2), mock.make(3, 30, 2, wall_noise_scale=2.0)
    assert a["bounces"] == b["bounces"] and a["truth"] == b["truth"]
    assert [r["wall_unc_m"] for r in a["rows"]] == [r["wall_unc_m"] for r in b["rows"]]
    assert [r["wall_y_m"] for r in a["rows"]] != [r["wall_y_m"] for r in b["rows"]]
    assert mock.make(3, 30, 2, wall_noise_scale=1.0)["rows"] == a["rows"]
