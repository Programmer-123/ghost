"""A court with no glass back wall: on-court spots, the forehand half zone, the wide aim, the 4K page. Owner: aryan.

The defaults are pinned first: without the new options the plan gives the same placements as before.
"""

from __future__ import annotations

import json
from html import escape

import numpy as np
import pytest

from placement import court, search
from placement.__main__ import main
from placement.camera import aim_many, focal_from_hfov, insets
from placement.evaluate import PlacementError, evaluate, make, margins, sets
from placement.render import SEARCH_META, SEARCH_META_ON_COURT

# The quick grid's top 4 before the on-court options existed: lens, x, z, height, yaw, pitch, margin, ball px, score.
QUICK_TOP_BEFORE = [("1x", 3.2, 13.75, 2.1, 0.0, -18.0, 74.3, 4.18, 4.93),
                    ("ipad", 1.2, 13.75, 2.1, 16.0, -18.0, 11.9, 4.58, 4.7),
                    ("0.5x", 3.2, 12.0, 1.5, 0.0, -16.0, 237.4, 2.49, 3.49),
                    ("1x", 5.2, 13.75, 2.1, -16.0, -16.0, 127.4, 4.33, 4.03)]
# aryan's chosen setup on his court (iPhone 0.5x, 4K, on court), as the wide search found it.
CHOSEN = dict(from_forehand_m=5.2, from_front_m=8.5, height_m=2.2, yaw_deg=38.0, pitch_deg=-36.0, width=3840,
              height=2160)


def test_defaults_are_unchanged():
    g = search.Grid()
    assert g.glass and g.zone == "full" and g.chosen is None
    assert g.yaws == search.YAWS and g.pitches == search.PITCHES
    assert (g.yaws[0], g.yaws[-1], g.pitches[0], g.pitches[-1]) == (-40.0, 40.0, -35.0, 10.0)
    assert g.zs() == [8.5, 9.0, 9.5] + [court.L + b for b in search.BEHIND_M]
    p = search.plan(search.small_grid(), 4)
    got = [(r["placement"]["lens"], r["placement"]["x"], r["placement"]["z"], r["placement"]["height_m"],
            r["placement"]["yaw_deg"], r["placement"]["pitch_deg"], r["margin_px"], r["ball"]["px_at_target"],
            r["score"]) for r in p["top"]]
    assert got == QUICK_TOP_BEFORE and (p["n_passing"], p["n_spots"]) == (33, 108)
    assert p["chosen"] is None and p["forehand_half"] is not None
    assert all(r["zone"]["requirement"] == "full width" for r in p["top"])


def test_the_published_top_placement_is_found_again_at_its_spot():
    # The published plan's first placement (iPad, 0.40 m from the right wall, 3.25 m behind the glass, 2.20 m high,
    # turned 26 deg left, tilted down 17 deg, 58.1 px spare, 5.45 px ball), searched again with the default aims.
    g = search.Grid(lenses=("ipad",), xs=(6.0,), on_court_z=(), behind_m=(3.25,), heights=(2.2,))
    r = search.run(g)[0]
    assert (r["yaw_deg"], r["pitch_deg"], r["passes"]) == (-26.0, -17.0, True)
    rep = evaluate(search.placement_of(r, g))
    assert rep["margin_px"] == 58.1 and rep["ball"]["px_at_target"] == 5.45


def test_the_forehand_half_requirement():
    pl = make("0.5x", **CHOSEN)
    half, full = evaluate(pl, zone="forehand-half"), evaluate(pl)
    assert half["passes_all"] and not full["passes_all"]
    assert half["zone"]["requirement"] == "forehand half" and full["zone"]["requirement"] == "full width"
    z = half["zone"]
    assert z["forehand_half_in_view"] and z["required_in_view"] and not z["all_in_view"]
    assert z["n_half_in_view"] == z["n_half_points"] == 15 and z["n_in_view"] < z["n_points"]
    want = min(half["wall"]["margin_px"], half["floor"]["margin_px"], z["forehand_half_margin_px"],
               half["body"]["margin_px"])
    assert half["margin_px"] == pytest.approx(want, abs=0.11)
    assert half["ball"]["px_at_target"] >= 6.0  # good, by the ASSUMED bar
    with pytest.raises(PlacementError, match="landing zone requirement"):
        evaluate(pl, zone="half")
    # the half is a subset of the full width, so its margin is never smaller, for any aim
    yy, pp = np.meshgrid(np.arange(-40.0, 41.0, 10.0), np.arange(-40.0, 1.0, 10.0), indexing="ij")
    R = aim_many(yy.ravel(), pp.ravel())
    C = np.array([1.2, 2.2, 8.5])
    f = focal_from_hfov(3840, 2160, 106.0)
    mg = margins({k: insets(v - C, R, f, 3840, 2160) for k, v in sets().items() if k != "target"})
    assert np.all(mg["all_half"] >= mg["all"])


def test_no_glass_searches_on_court_only_and_the_full_width_cannot_be_seen():
    g = search.small_grid(glass=False, width=3840, height=2160, **search.QUICK_WIDE_AIM)
    assert g.zs() == list(g.on_court_z)
    assert search.plan(g, 4)["n_passing"] == 0  # the full width: nothing on court
    p = search.plan(search.small_grid(glass=False, zone="forehand-half", width=3840, height=2160, chosen="0.5x",
                                      **search.QUICK_WIDE_AIM), 4)
    assert p["n_passing"] >= 1 and p["n_passing_full_width"] == 0 and p["forehand_half"] is None
    assert p["grid"]["glass"] is False and p["grid"]["zone"] == "forehand-half" and p["grid"]["max_behind_glass_m"] == 0
    for r in p["top"]:
        assert r["placement"]["where"] == "on court" and r["passes_all"] and not r["zone"]["all_in_view"]
        assert any("forehand half of the landing zone is required" in t for t in r["gives_up"])
        assert any("not 240 fps Slo-mo" in t for t in r["gives_up"])


def test_the_chosen_lens_leads_with_on_court_steps():
    p = search.plan(search.small_grid(glass=False, zone="forehand-half", width=3840, height=2160, chosen="0.5x",
                                      **search.QUICK_WIDE_AIM), 4)
    ch = p["chosen"]
    assert ch["lens"] == "0.5x" and ch["passes"] and ch["report"]["placement"]["lens"] == "0.5x"
    steps = " ".join(ch["report"]["setup_steps"])
    assert "from the left side wall (your backhand wall" in steps and "in front of the back wall, on court" in steps
    assert "4K" in steps and "Lens Correction: on" in steps and "put a ball on the floor" in steps
    assert "--zone forehand-half --frame 3840x2160" in steps and "--from-backhand-wall 1.20" in steps
    assert "mapclick" in steps and "PASSES" in steps
    none = search.plan(search.small_grid(glass=False, zone="forehand-half", chosen="1x", lenses=("1x",)), 4)["chosen"]
    assert none["passes"] is False and none["report"] is None and none["closest_miss_margin_px"] < 0


def test_the_steeper_tilt_finds_a_better_aim_at_the_chosen_spot():
    kw = dict(lenses=("0.5x",), xs=(1.2,), on_court_z=(8.5,), heights=(2.2,), glass=False, zone="forehand-half",
              width=3840, height=2160)
    narrow = search.Grid(**kw)
    wide = search.Grid(**kw, yaws=search.YAWS_WIDE, pitches=search.PITCHES_STEEP)
    a, b = search.run(narrow)[0], search.run(wide)[0]
    assert a["pitch_deg"] == -35.0 and search._edge(a, narrow) == ["pitch -35 deg"]  # the default grid's edge
    assert b["pitch_deg"] < -35.0 and search._edge(b, wide) == [] and b["margin_px"] > a["margin_px"]
    rep = search._report(a, narrow, 1)
    assert rep["aim_at_grid_edge"] and "edge of the searched grid" in rep["gives_up"][-1]


def test_check_takes_the_zone_and_the_backhand_wall(capsys):
    cmd = ["check", "--lens", "0.5x", "--from-backhand-wall", "1.2", "--from-front-wall", "8.5", "--height", "2.2",
           "--yaw", "38", "--pitch", "-36", "--frame", "3840x2160"]
    assert main(cmd + ["--zone", "forehand-half"]) == 0
    text = capsys.readouterr().out
    assert "PASSES" in text and "forehand half (required): yes" in text
    assert main(cmd) == 1  # the full width is not in view from there
    with pytest.raises(SystemExit):
        main(cmd + ["--from-forehand-wall", "5.2"])


def test_the_on_court_page_and_its_guards(tmp_path, capsys):
    out = tmp_path / "oncourt"
    assert main(["plan", "--quick", "--no-glass", "--zone", "forehand-half", "--frame", "3840x2160", "--chosen", "0.5x",
                 "--compare-frame", "1920x1080", "--out", str(out)]) == 0
    html = (out / "index.html").read_text()
    rec = json.loads((out / "placement.json").read_text())
    assert html.startswith("<!DOCTYPE html>") and "<script" not in html.lower() and "http" not in html
    assert "#5be7f0" not in html.lower() and chr(0x2014) not in html and chr(0x2013) not in html
    assert SEARCH_META_ON_COURT in html and SEARCH_META not in html and "no glass back wall" in html
    assert "landing zone requirement is the forehand half only" in html and "not the full width" in html
    assert ("60 fps (120 on some iPhones, ASSUMED; check the Camera app), not 240 fps Slo-mo" in html
            and "Wall point and bounce both work at 60 fps (as on 11 Dec)" in html
            and "the 240 fps contact timing does not" in html)
    assert html.index("Your setup") < html.index("The top placements") and "On court, step by step" in html
    assert "back wall (no glass)" in html and "behind the glass (up to" not in html
    assert "The same search at 1920 x 1080" in html and rec["compare"]["frame"] == [1920, 1080]
    for a in rec["assumptions"]:
        assert a["label"] == "ASSUMED" and a["id"] in html
    by_id = {a["id"]: a for a in rec["assumptions"]}
    assert "no glass" in by_id["A12"]["what"] and "forehand half" in by_id["A8"]["what"]
    assert "4K" in by_id["A14"]["what"] and "2*atan(1536/P)" in by_id["A1"]["check"]
    ch = rec["plan"]["chosen"]["report"]
    assert ch["instructions"].split(";")[0] in html and f"{ch['ball']['px_at_target']} px wide" in html
    for step in ch["setup_steps"]:
        assert escape(step) in html
    assert all(r["placement"]["where"] == "on court" for r in rec["plan"]["top"])
    capsys.readouterr()
    bad = [["--chosen", "2x"], ["--chosen", "ipad", "--lenses", "1x"], ["--compare-frame", "1080x1920"]]
    for extra in bad:
        assert main(["plan", "--quick", "--no-glass", "--out", str(tmp_path / "never")] + extra) == 2
    assert not (tmp_path / "never").exists() and "placement:" in capsys.readouterr().err


def test_a_new_folder_beside_the_published_page_leaves_it_alone(tmp_path):
    top = tmp_path / "ghost-placement"
    assert main(["plan", "--quick", "--out", str(top)]) == 0
    before = {p.name: p.read_bytes() for p in top.iterdir() if p.is_file()}
    assert main(["plan", "--quick", "--no-glass", "--zone", "forehand-half", "--out", str(top / "oncourt")]) == 0
    assert {p.name: p.read_bytes() for p in top.iterdir() if p.is_file()} == before
    assert sorted(p.name for p in (top / "oncourt").iterdir()) == ["index.html", "placement.json"]
