"""courtunit place on drawn court frames (MOCK): a good camera A view, an 11 Dec-like view, camera B. Owner: aryan."""

from __future__ import annotations

import numpy as np

from courtunit import court as ct
from courtunit import place


def _items(res):
    return {i.id: i for i in res.items}


def test_good_view_is_go_and_every_point_is_seen(good_a):
    res, _ = good_a
    assert res.verdict == place.GO
    it = _items(res)
    for k in ("front_left", "front_right", "out_left", "out_right", "short_left", "short_right", "t_point"):
        assert it[k].status == "ok" and it[k].seen and it[k].label.startswith("MEASURED"), (k, it[k].message)
    assert it["bounce_zone"].status == "ok" and it["bounce_zone"].label == "PREDICTED"
    assert res.advice == [] and res.report_only


def test_good_view_camera_is_close_to_the_truth(good_a):
    res, cam = good_a
    lens = np.array(res.fit["camera"]["lens_m"])
    assert np.linalg.norm(lens - cam.C) < 0.5
    assert res.fit["camera"]["label"] == "PREDICTED"


def test_dec11_view_says_move_the_phone_and_why(dec11_a):
    res, cam = dec11_a
    assert res.verdict == place.MOVE
    it = _items(res)
    true_u = float(cam.project(np.array([ct.POINTS["front_left"]]))[0, 0])
    assert -25 < true_u < -5  # the drawn view itself: the corner just off the left edge
    fl = it["front_left"]
    assert fl.status == "out" and not fl.seen and fl.side == "left"
    assert -45 < fl.inside_px < 0 and "outside the left edge" in fl.message and "pan left" in fl.message
    for k in ("out_left", "out_right"):
        assert it[k].status == "out" and "outside the top edge" in it[k].message
    assert it["t_point"].status == "out" and "bottom" in it["t_point"].message
    assert it["bounce_zone"].status == "out" and it["bounce_zone"].value == 0.0
    assert it["front_right"].status == "ok" and it["front_right"].seen
    assert any("step back" in a for a in res.advice)
    assert any("left front corner" in r and "px outside the left edge" in r for r in res.reasons)


def test_dec11_report_text_names_the_items(dec11_a):
    txt = place.report_text(dec11_a[0])
    assert "VERDICT: MOVE THE PHONE" in txt and "[MOVE] left front corner" in txt and "PREDICTED" in txt


def test_optional_out_line_does_not_rescue_the_dec11_view(dec11_a):
    res, _ = dec11_a
    assert {i.id for i in res.items if i.status == "out"} - {"out_left", "out_right"}


def test_camera_b_at_twoviews_spot_is_go(view_b):
    res, _ = view_b
    assert res.verdict == place.GO, res.reasons
    it = _items(res)
    assert it["landmarks"].value >= 6 and it["t_point"].seen and it["level"].status == "ok"


def test_advice_turn_is_found_for_a_small_miss():
    from courtunit import synth

    cam = synth.good_view_a()
    turned = place._turned(cam, 12.0, 0.0)  # panned 12 deg too far right
    margin = 20.0
    assert not place.requirements_met_batch(turned.R[None], turned.C, turned.f, 1920, 1080, "A", margin)[0]
    dy, dp = place._best_turn(turned, "A", margin)
    assert dy < 0 and abs(dy) <= 14
    assert "pan left" in place.advise(turned, "A", margin)[0]


def test_placements_1x_spot_is_go_only_without_the_out_line(placement_1x):
    f, feat = placement_1x
    strict = place.judge(f, feat, "A", 1920, 1080, {})
    loose = place.judge(f, feat, "A", 1920, 1080, {}, optional=frozenset({"out_left", "out_right"}))
    assert strict.verdict == place.MOVE
    assert {i.id for i in strict.items if i.status != "ok"} == {"out_left", "out_right"}
    assert loose.verdict == place.GO and "not counted in the verdict" in _items(loose)["out_left"].message
