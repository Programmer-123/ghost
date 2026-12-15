"""python -m placement cover: another package's court points, in or out of view, by command. Owner: aryan."""

from __future__ import annotations

import io
import json

import pytest

from placement import cover as cv
from placement.__main__ import main
from placement.evaluate import PlacementError

CENTRE = {"lens": "0.5x", "from_forehand_wall_m": 3.2, "from_front_wall_m": 9.6, "height_m": 2.3, "yaw_deg": 0,
          "pitch_deg": -35, "width": 3840, "height": 2160, "hand": "right"}
CORNER = dict(CENTRE, from_forehand_wall_m=5.2, from_front_wall_m=8.5, height_m=2.2, yaw_deg=38, pitch_deg=-36)
POINTS = {"wall": [[0.4, 1.28, 0.0], [0.8, 1.78, 0.0], [1.2, 2.28, 0.0]],
          "deep floor": [[0.5, 0.0, 7.2], [3.2, 0.0, 8.5], [6.0, 0.0, 9.6]], "high wall": [[1.0, 4.1, 0.0]]}


def test_cover_counts_each_sets_points_per_placement():
    out = cv.cover({"placements": {"centre": CENTRE, "corner": CORNER}, "points": POINTS})
    assert out["tool"] == "placement" and out["report_only"] is True and out["label"] == "PREDICTED"
    c, k = out["placements"]["centre"], out["placements"]["corner"]
    assert c["sets"]["wall"]["in_view"] == [True, True, True] and c["sets"]["wall"]["n_points"] == 3
    assert k["sets"]["wall"]["in_view"] == [True, True, False]  # the corner spot loses the top of the box
    assert c["sets"]["deep floor"]["in_view"][:2] == [True, True] and not c["sets"]["deep floor"]["in_view"][2]
    assert c["sets"]["high wall"]["n_in_view"] == 0 and k["sets"]["high wall"]["n_in_view"] == 0
    for rec in (c, k):
        assert rec["checks"]["wall_map"] and rec["checks"]["floor_map"] and rec["checks"]["body"]
    assert c["checks"]["floor_seen_to_z_m"] > k["checks"]["floor_seen_to_z_m"]


def test_a_left_hander_sees_the_mirror():
    right = cv.cover({"placements": {"c": CORNER}, "points": POINTS})["placements"]["c"]["sets"]
    left = cv.cover({"placements": {"c": dict(CORNER, hand="left", yaw_deg=-38)}, "points": POINTS})
    assert left["placements"]["c"]["sets"]["wall"]["in_view"] == right["wall"]["in_view"]


@pytest.mark.parametrize("req,words", [
    ({"placements": {}, "points": POINTS}, "placements:"),
    ({"placements": {"a": dict(CENTRE, tilt=3)}, "points": POINTS}, "unknown key"),
    ({"placements": {"a": dict(CENTRE, hand="both")}, "points": POINTS}, "hand must be"),
    ({"placements": {"a": CENTRE}, "points": {"x": [[1, 2]]}}, "each point is"),
    ({"placements": {"a": CENTRE}, "points": {"x": [[0, 0, 1]] * (cv.MAX_POINTS + 1)}}, "coarser grid"),
])
def test_bad_requests_say_what_is_wrong(req, words):
    with pytest.raises(PlacementError) as exc:
        cv.cover(req)
    assert words in str(exc.value)


def test_the_command_reads_a_file_or_standard_input(tmp_path, capsys, monkeypatch):
    f = tmp_path / "req.json"
    f.write_text(json.dumps({"placements": {"centre": CENTRE}, "points": POINTS}))
    assert main(["cover", "--points", str(f)]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["placements"]["centre"]["sets"]["wall"]["n_in_view"] == 3
    monkeypatch.setattr("sys.stdin", io.StringIO(f.read_text()))
    assert main(["cover", "--points", "-"]) == 0
    assert json.loads(capsys.readouterr().out)["margin_px"] == 20
    assert main(["cover", "--points", str(tmp_path / "missing.json")]) == 2
    monkeypatch.setattr("sys.stdin", io.StringIO("not json"))
    assert main(["cover", "--points", "-"]) == 2
    assert "placement:" in capsys.readouterr().err
