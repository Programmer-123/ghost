"""`place`: the frame and map checks for where to put the phone (PREDICTED). Owner: aryan."""

from __future__ import annotations

import math

import pytest

from rallytrack import __main__ as cli
from rallytrack import camera as cm
from rallytrack import place as pl
from rallytrack.core import RallyError


def test_spec2_camera_gives_spec2_map_table():
    ev = pl.evaluate(pl.placement(2.8, 5.5, 1.0, "1x", "1920x1080", cm.HFOV_DEG, 15.0))
    want = cm.map_table(cm.design_map())
    assert [r["place"] for r in ev["map_table"]] == [r["place"] for r in want]
    for a, b in zip(ev["map_table"], want):
        for k in ("ball_px", "along_cm_per_px", "map_sd_along_cm", "map_sd_across_cm"):
            assert a[k] == pytest.approx(b[k], rel=1e-6), (a["place"], k)
    ends = ev["frame"]["ends"]
    assert all(e["in_frame"] and e["rule_40px"] for e in ends.values())
    balls = {r["place"]: r for r in ev["balls"]}
    assert balls["far baseline"]["ball_px"] < balls["net"]["ball_px"] < balls["near service line"]["ball_px"]


def test_lens_table_and_notes():
    p = pl.placement(2.0, 3.0, 0.0, "0.5x", "3840x2160")
    assert p.hfov_deg == 106.0 and p.size == (3840, 2160)
    text = "\n".join(pl.report_lines(pl.evaluate(p)))
    assert "PREDICTED" in text and "ASSUMED" in text
    assert "1080p only" in text and "60 fps at most" in text


def test_small_grid_ranks_by_far_half_sd():
    g = pl.grid(side_m=1.0, lenses=("1x",), frames=("1920x1080",), heights=(2.0, 3.5), behind=(0.0, 4.0))
    assert len(g["rows"]) == 4 and g["kept"]
    sds = [r["far_half_sd_cm"] for r in g["kept"]]
    assert sds == sorted(sds) and all(math.isfinite(s) for s in sds)
    assert all(r["far_ok"] and r["near_ok"] for r in g["kept"])
    text = "\n".join(pl.grid_lines(g))
    assert "best at 1920x1080" in text and "1080p only" in text


@pytest.mark.parametrize("args", [["place"], ["place", "--height-m", "12", "--behind-m", "3"],
                                  ["place", "--height-m", "2", "--behind-m", "-1"],
                                  ["place", "--grid", "--hfov-deg", "70"],
                                  ["place", "--height-m", "2", "--behind-m", "3", "--hfov-deg", "5"]])
def test_bad_arguments_exit_2(args):
    assert cli.main(args) == 2


def test_place_prints(capsys):
    assert cli.main(["place", "--height-m", "2.8", "--behind-m", "5.5"]) == 0
    out = capsys.readouterr().out
    assert "PREDICTED" in out and "far baseline" in out and "map SD" in out


def test_placement_errors_are_plain():
    with pytest.raises(RallyError, match="--lens"):
        pl.placement(2.0, 3.0, 0.0, "2x")
