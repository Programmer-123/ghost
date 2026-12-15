"""The 11 Dec check: a behind-the-player 1x placement reproduces that frame, and the planner fails it. Owner: aryan."""

from __future__ import annotations

from placement import reality


def test_the_11_dec_frame_is_reproduced_by_a_behind_the_player_1x_placement():
    out = reality.check()
    assert out["report_only"] and out["label"] == "PREDICTED"
    assert [f["hfov_deg"] for f in out["fits"]] == [69.0, 64.0]
    for f in out["fits"]:
        ch = {c["id"]: c for c in f["checks"]}
        assert all(c["ok"] for c in f["checks"]), f["checks"]
        assert -60.0 <= ch["O1"]["model"] < 0.0  # the front-left floor corner just outside the left edge
        assert ch["O2"]["model"] < 0.0  # the out line above the top
        assert abs(ch["O3"]["model"] - 3.8) <= 0.2  # floor seen only to about 3.8 m
        assert abs(ch["O5"]["model"] - 7.4) <= 1.0  # the ball's width, out of the fit
        assert f["rms_sd"] <= 1.0
        assert 0.3 <= f["from_forehand_wall_m"] <= 2.0 and 6.5 <= f["from_front_wall_m"] <= 9.75  # behind him
        v = f["planner_verdict"]
        assert not v["passes_all"] and not v["wall_solvable"] and not v["floor_solvable"]
        assert "left side has 0" in v["wall_missing"] and v["zone_in_view"] == "0 of 25"


def test_the_fit_is_not_proof_the_lens_is_not_fixed():
    out = reality.check()
    a, b = out["fits"]
    assert abs(a["from_front_wall_m"] - b["from_front_wall_m"]) > 0.3  # both fit, at different distances
    assert "not proof" in out["note"]
