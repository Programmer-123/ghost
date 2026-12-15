"""The wearer's shots, their pools and measures, and the MOCK in rallytrack's own row shape. Owner: aryan."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from groundtarget import io, mock, shots as sh
from groundtarget import targets as tg

SERVICES = Path(__file__).resolve().parents[2]


def test_the_mock_has_rallytracks_columns():
    tree = ast.parse((SERVICES / "rallytrack" / "table.py").read_text(encoding="utf-8"))
    cols = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(getattr(t, "id", "") == "COLUMNS" for t in n.targets))
    assert tuple(cols) == mock.COLUMNS
    assert set(io.NEEDED) <= set(cols)
    rows = mock.rows()
    assert all(set(r) == set(cols) and r["label"] == "MOCK" for r in rows)
    assert {r["hitter"] for r in rows} == {"wearer", "other", "unknown"}
    assert mock.rows() == rows  # seeded


def test_clip_and_pool():
    assert sh.clip_of("fh-cross:r3:s5") == "fh-cross"
    assert sh.clip_of("my:rally:r1:s0") == "my:rally"
    assert sh.pool({"label": "MEASURED"}) == sh.MEASURED
    assert sh.pool({"label": "PREDICTED"}) == sh.PREDICTED
    assert sh.pool({"label": "MOCK", "bounce_method": "cusp"}) == sh.MEASURED
    assert sh.pool({"label": "MOCK", "bounce_method": "arc"}) == sh.PREDICTED
    assert sh.pool({"label": "MOCK", "bounce_method": None}) == sh.PREDICTED


def _r(clip, ri, k, hitter, end, t_hit, x=None, y=None, t_b=None, label="MEASURED"):
    return {"shot_id": f"{clip}:r{ri}:s{k}", "rally_id": ri, "shot_in_rally": k, "hitter": hitter, "hit_end": end,
            "t_hit_s": t_hit, "t_bounce_s": t_b, "landing_x_m": x, "landing_y_m": y, "landing_sd_x_m": 0.02,
            "landing_sd_y_m": 0.1, "in_out": "in", "bounce_method": "cusp", "label": label}


def test_select_keeps_only_the_wearers_shots_and_measures_from_the_previous_shot():
    p = tg.plan({"groundstrokes": {"hand": "left", "blocks": {"a": {"stroke": "forehand", "aim": "cross",
                                                                    "length": "deep"}}}})
    rows = [_r("a", 0, 0, "other", "far", 1.0, x=1.0, y=3.0, t_b=2.0),
            _r("a", 0, 1, "wearer", "near", 2.6, x=-2.0, y=20.0, t_b=3.6),
            _r("a", 0, 2, "unknown", "far", 4.5),
            _r("b", 0, 1, "wearer", "near", 2.0),
            _r("a", 1, 0, "other", "far", 9.0, x=1.0, y=3.0, t_b=10.0, label="PREDICTED"),
            _r("a", 1, 1, "wearer", "near", 10.5, x=-2.0, y=20.0, t_b=11.5, label="PREDICTED")]
    got = sh.select({"rows": rows}, p)
    assert got["counts"] == {"rows": 6, "wearer": 3, "other": 2, "unknown": 1, "no_block": 1}
    assert got["no_block_clips"] == {"b": 1}
    first, second = got["blocks"]["a"]
    m = first.measures
    assert m["flight_s"] == pytest.approx(1.0) and m["gap_s"] == pytest.approx(1.6)
    assert m["ball_time_s"] == pytest.approx(0.6) and m["incoming_depth_m"] == pytest.approx(3.0)
    assert m["incoming_fh_m"] == pytest.approx(-1.0)  # a left-hander's forehand side is to the left
    assert second.pool == sh.PREDICTED and second.measures["ball_time_s"] is None  # the feed is not measured


def test_rallytrack_files_are_checked(tmp_path):
    bad = tmp_path / "x.json"
    bad.write_text('{"rows": []}', encoding="utf-8")
    with pytest.raises(io.GroundError, match="report_only"):
        io.read_rallytrack(bad)
    bad.write_text('{"report_only": true, "rows": [{"shot_id": "a"}]}', encoding="utf-8")
    with pytest.raises(io.GroundError, match="not a rallytrack shot row"):
        io.read_rallytrack(bad)
    with pytest.raises(io.GroundError, match="not found"):
        io.find_rallytrack("nope-not-here.json", tmp_path)
    with pytest.raises(io.UnsafePathError):
        io.check_read(io.REPO / "data" / "processed" / "trials" / "x.json")
