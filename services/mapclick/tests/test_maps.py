"""The live check and the saved blocks, on clicks at a known camera's exact pixels (synthetic). Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from measure.fixes import wall_map
from measure.pilot import KNOWN_WALL_POINTS, apply_h

from mapclick import floormap as fm
from mapclick import maps, synth
from mapclick import points as pt

SIZE = (1920, 1080)


@pytest.fixture(scope="module")
def cam6():
    """A camera that sees all six wall marks and five floor points."""
    return synth.camera(*SIZE, fov_deg=70, position=(3.3, 1.4, 9.6), target=(3.2, 1.2, 0.0))


def _blocks(clicks, lines=None, by="aryan"):
    return maps.blocks(clicks, lines or {}, by=by, clip="clip.mov", frame=10, frames=[10], date="2026-12-14",
                       flagged=[])


def test_names_match_measure_and_bounce():
    assert pt.check_names() == []
    assert {i.id for i in pt.items() if i.kind == "point"} == set(KNOWN_WALL_POINTS) | set(fm.FLOOR_POINTS) | {
        pt.CROSS}


def test_flag_bar_scales_with_the_frame():
    assert maps.flag_px(1920, 1080) == 6.0 and maps.flag_px(3840, 2160) == 12.0 and maps.flag_px(640, 360) == 2.0


def test_true_clicks_make_maps_measure_and_bounce_accept_and_reproject_under_1_px(cam6):
    clicks = synth.true_clicks(cam6)
    assert len([n for n in clicks if n in KNOWN_WALL_POINTS]) == 6
    c = maps.check(clicks, {}, SIZE, by="aryan")
    assert c["can_save"] and c["flagged"] == [] and c["problems"] == []
    assert c["report_only"] is True and "cannot verify" in c["note"]
    assert max(c["wall"]["errors"].values()) < 1.0 and max(c["floor"]["errors"].values()) < 1.0
    assert c["floor"]["label"] == fm.MEASURED_OK and c["floor"]["rms_px"] < 1.0
    wall, floor = _blocks(clicks)
    # measure's own reader, then its map put back on the frame
    wm, why = wall_map({"wall_px": {"A": wall}}, "A")
    assert wm is not None, why
    hi = np.linalg.inv(wm.h)
    for n in KNOWN_WALL_POINTS:
        assert np.hypot(*(apply_h(hi, [KNOWN_WALL_POINTS[n]])[0] - clicks[n])) < 1.0
    # bounce's own reader
    pts, lns = fm.parse(floor)
    m = fm.solve(pts, lns, *SIZE, None, fm.provenance(floor))
    assert m.label == fm.MEASURED_OK and m.rms_px < 1.0
    assert all(fm.point_error(m.cam, n, np.asarray(q)) < 1.0 for n, q in pts.items())
    assert maps.read_blocks(wall, floor, "A", SIZE)["floor_label"] == fm.MEASURED_OK


def test_four_wall_marks_say_they_check_nothing_and_the_camera_still_checks_them():
    cam = synth.camera(*SIZE)
    clicks = synth.true_clicks(cam)
    c = maps.check(clicks, {}, SIZE, by="aryan")
    assert c["wall"]["exact"] and "check nothing" in c["wall"]["note"]
    bad = dict(clicks, service_right=[clicks["service_right"][0], clicks["service_right"][1] + 25.0])
    c = maps.check(bad, {}, SIZE, by="aryan")
    assert c["flagged"] == ["service_right"]  # found by the camera, which the 4-point wall map cannot do
    assert c["floor"]["errors"]["service_right"] == pytest.approx(25.0, abs=1.0)


def test_a_floor_mis_click_is_flagged_and_the_good_clicks_are_not():
    cam = synth.camera(*SIZE)
    clicks = synth.true_clicks(cam)
    bad = dict(clicks, t_point=[clicks["t_point"][0] + 40.0, clicks["t_point"][1]])
    c = maps.check(bad, {}, SIZE, by="aryan")
    assert c["flagged"] == ["t_point"]
    errs = c["floor"]["errors"]
    assert errs["t_point"] == pytest.approx(40.0, abs=1.0)
    assert max(v for k, v in errs.items() if k != "t_point") < 1.0
    assert c["can_save"]  # the maps can be made; the session refuses to save a flagged click unless told to


def test_a_wall_mis_click_is_flagged_by_the_wall_map_too(cam6):
    clicks = synth.true_clicks(cam6)
    bad = dict(clicks, out_left=[clicks["out_left"][0] - 30.0, clicks["out_left"][1] + 10.0])
    c = maps.check(bad, {}, SIZE, by="aryan")
    assert "out_left" in c["wall"]["flagged"] and c["flagged"] == ["out_left"]
    assert c["wall"]["errors"]["out_left"] > 20.0


def test_a_wild_click_that_breaks_the_camera_fit_is_found_and_blocks_the_save():
    cam = synth.camera(*SIZE)
    clicks = synth.true_clicks(cam)
    bad = dict(clicks, front_left=[clicks["front_left"][0] + 300.0, clicks["front_left"][1] + 200.0])
    c = maps.check(bad, {}, SIZE, by="aryan")
    assert c["flagged"] == ["front_left"] and not c["can_save"]
    assert "front_left" in c["floor"]["why"] or "one camera" in c["floor"]["why"]


def test_too_few_points_are_refused_with_the_missing_names():
    cam = synth.camera(*SIZE)
    clicks = synth.true_clicks(cam)
    few = {k: clicks[k] for k in ("tin_left", "service_left", "tin_right", "front_left", "front_right", "t_point")}
    c = maps.check(few, {}, SIZE, by="aryan")
    assert not c["can_save"]
    text = " ".join(c["problems"])
    assert "right side has 1" in text and "service_right" in text and "out_right" in text
    assert "needs 4 floor points and has 3" in text and "short_left" in text
    assert maps.wall_missing(clicks) == "" and maps.floor_missing(clicks, {}) == ""


def test_line_clicks_count_and_an_off_line_click_is_flagged():
    cam = synth.camera(*SIZE)
    clicks = synth.true_clicks(cam)
    lines = {"short": synth.line_clicks(cam, "short", (0.2, 0.8))}
    c = maps.check(clicks, lines, SIZE, by="aryan")
    assert c["flagged"] == [] and c["floor"]["errors"]["line:short:0"] < 1.0
    off = {"short": [lines["short"][0], [lines["short"][1][0], lines["short"][1][1] - 35.0]]}
    c = maps.check(clicks, off, SIZE, by="aryan")
    assert c["flagged"] == ["line:short:1"]
    wall, floor = _blocks(clicks, lines)
    assert fm.parse(floor)[1]["short"][0].shape == (2,)


def test_provenance_hand_clicked_is_measured_and_an_agent_by_is_predicted_by_bounces_own_rule():
    cam = synth.camera(*SIZE)
    clicks = synth.true_clicks(cam)
    raw = {"phone": {"from_forehand_wall_m": 3.0, "height_m": 1.4, "from_front_wall_m": 9.5}}
    for by, label, numbers in (("aryan", fm.MEASURED_OK, "MEASURED"), ("Claude (agent)", "PREDICTED", "PREDICTED")):
        _, floor = _blocks(clicks, by=by)
        assert floor["source"] == "hand-clicked" and floor["clicked_by"] == by
        pts, lns = fm.parse(floor)
        m = fm.solve(pts, lns, *SIZE, fm.start_from(raw), fm.provenance(floor))
        assert m.label == label and fm.bounce_label(raw, m) == numbers
    assert maps.check(clicks, {}, SIZE, by="Claude (agent)")["machine_words"]
    _, floor = _blocks(clicks)
    pts, lns = fm.parse(floor)
    assert fm.bounce_label({**raw, "mock": True}, fm.solve(pts, lns, *SIZE, None, fm.provenance(floor))) == "MOCK"


def test_saved_words_name_no_machine():
    """The block's own words (source, clicked_by, note) must not trip bounce's machine words, nor shotq's broader
    list (read from its source text, not imported, so shotq stays apart)."""
    import ast
    from pathlib import Path

    tree = ast.parse((Path(__file__).resolve().parents[2] / "shotq" / "outcomes.py").read_text(encoding="utf-8"))
    shotq_words = next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
                       and any(getattr(t, "id", "") == "MACHINE_WORDS" for t in n.targets))
    clicks = synth.true_clicks(synth.camera(*SIZE))
    wall, floor = maps.blocks(clicks, {}, by="aryan", clip="IMG_2557.MOV", frame=10, frames=[10, 40],
                              date="2026-12-14T10:00:00+00:00", flagged=["t_point"])
    for block in (wall, floor):
        for key in ("source", "clicked_by", "note"):
            text = str(block[key]).lower()
            assert not any(w in text for w in (*fm.MACHINE_WORDS, *shotq_words)), (key, text)
