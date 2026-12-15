"""Patterns from rallytrack's table and a SwingVision import, read as files, with classes never pooled.
Owner: aryan."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tactics import analysis, features as ft, mock, points
from tactics.io import TacticsError

from .conftest import row, write_csv, write_rt

SERVICES = Path(__file__).resolve().parents[2]
REPO = SERVICES.parent
W, O = "wearer", "other"


def test_the_rallytrack_columns_copy_matches_its_table_as_text():
    text = (SERVICES / "rallytrack" / "table.py").read_text(encoding="utf-8")
    block = re.search(r"^COLUMNS = \((.*?)\n\)", text, re.S | re.M).group(1)
    assert tuple(re.findall(r'"(\w+)"', block)) == mock.RT_COLUMNS
    assert set(ft.RT_NEEDED) <= set(mock.RT_COLUMNS)
    assert '"wearer"' in (SERVICES / "rallytrack" / "events.py").read_text(encoding="utf-8")


def test_svimport_still_names_the_columns_read():
    doc = (REPO / "docs" / "frontier" / "SVIMPORT.md").read_text(encoding="utf-8")
    for c in set(ft.SV_SHOTS + ft.SV_POINTS) - {"label"}:
        assert c in doc, c


def test_bands_zones_and_direction():
    assert ft.length_band(0) == "0-4" and ft.length_band(5) == "5-8" and ft.length_band(12) == "9+"
    assert ft.depth_band(3.0) == "short" and ft.depth_band(7.0) == "mid" and ft.depth_band(10.0) == "deep"
    assert ft.serve_zone(0.5) == "T" and ft.serve_zone(2.0) == "body" and ft.serve_zone(3.5) == "wide"
    assert ft.direction(2.0, -2.0) == "cross" and ft.direction(-2.0, -3.0) == "line"
    assert ft.direction(0.3, 3.0) == "middle" and ft.direction(2.0, 0.5) == "middle"


def _point(winner: str, rally: str | None, serve: str = "first") -> dict:
    return {"rally": rally, "server": W, "winner": winner, "serve": serve}


def _scored(lines: list[dict]) -> list[dict]:
    sh, err = points.parse({"points": lines})
    assert err == []
    out, _, err = points.score(sh)
    assert err == []
    return out


def test_a_rally_gives_serve_last_shot_and_length(tmp_path):
    # the wearer serves from the near end out wide, the other returns, the wearer goes cross-court deep
    rows = [row(0, 0, W, "near", -3.5, 15.0, side=3.5), row(0, 1, O, "far", 2.5, 4.0),
            row(0, 2, "unknown", "near", -2.5, 22.0)]
    rt = ft.read_rallytrack(write_rt(tmp_path, rows))
    pts, notes = ft.from_rallytrack(_scored([_point(W, "s1:r0")]), rt)
    f = pts[0]["features"]
    assert f["serve_place"] == ("wide", "MEASURED") and f["serve_in"] == ("first", "COUNT")
    assert f["length"] == ("0-4", "COUNT")
    assert f["last_dir"] == ("cross", "MEASURED") and f["last_depth"] == ("deep", "MEASURED")
    assert f["last_combo"] == ("cross deep", "MEASURED")
    assert notes["rallies_used"] == 1 and notes["hitter_clash"] == 0


def test_predicted_rows_are_their_own_class_never_pooled(tmp_path):
    rows = [row(0, 0, W, "near", -3.5, 15.0, side=3.5), row(0, 1, O, "far", 2.5, 4.0, label="PREDICTED"),
            row(0, 2, W, "near", -2.5, 22.0)]
    rows += [row(1, 0, W, "near", 1.0, 15.0, side=1.0), row(1, 1, O, "far", 2.5, 4.0), row(1, 2, W, "near", 2.5, 22.0)]
    rt = ft.read_rallytrack(write_rt(tmp_path, rows))
    lines = [_point(W, "s1:r0"), {"rally": "s1:r1", "server": W, "winner": O, "serve": "first"}]
    pts, _ = ft.from_rallytrack(_scored(lines), rt)
    assert pts[0]["features"]["last_dir"][1] == "PREDICTED"  # the bounce before it was placed
    assert pts[0]["features"]["last_depth"][1] == "MEASURED"
    groups = analysis.ev_groups("rallytrack", pts)
    dirs = [g for g in groups if g["family"] == "last_dir"]
    assert {g["cls"] for g in dirs} == {"MEASURED", "PREDICTED"}
    for g in dirs:  # each class is compared only within itself
        assert g["n"] + g["rest"]["n"] == 1


def test_a_hitter_clash_or_no_serve_gives_no_shot_patterns(tmp_path):
    rows = [row(0, 0, W, "near", -3.5, 15.0, side=3.5), row(0, 1, W, "far", 2.5, 4.0)]
    rows += [row(1, 0, W, "near", -3.5, 15.0, side=3.5)]
    rows[-1]["is_serve"] = False
    rt = ft.read_rallytrack(write_rt(tmp_path, rows))
    pts, notes = ft.from_rallytrack(_scored([_point(W, "s1:r0"), _point(O, "1")]), rt)
    assert notes["hitter_clash"] == 1 and "last_dir" not in pts[0]["features"]
    assert pts[1]["features"].get("length") == ("0-4", "COUNT") and "serve_place" not in pts[1]["features"]
    assert pts[1]["rally"] == "1" or pts[1]["rally"] == 1  # matched by rally_id


def test_read_rallytrack_refuses_what_it_is_not(tmp_path):
    p = tmp_path / "x.json"
    p.write_text('{"rows": []}', encoding="utf-8")
    with pytest.raises(TacticsError, match="report_only"):
        ft.read_rallytrack(p)
    r = row(0, 0, W, "near", 0, 15)
    del r["hit_end"]
    with pytest.raises(TacticsError, match="hit_end"):
        ft.read_rallytrack(write_rt(tmp_path, [r], "y.json"))
    with pytest.raises(TacticsError, match="label"):
        ft.read_rallytrack(write_rt(tmp_path, [row(0, 0, W, "near", 0, 15, label="GUESS")], "z.json"))


def sv_folder(tmp_path: Path) -> Path:
    d = tmp_path / "sv"
    d.mkdir()
    shots, pts = [], []
    for i in range(30):
        on_serve = i % 2 == 0
        won = i % 3 != 0
        srv = "player" if on_serve else "opponent"
        rcv = "opponent" if on_serve else "player"
        seq = [srv, rcv, srv, rcv]
        for k, h in enumerate(seq):
            shots.append({"point": i, "shot_in_point": k + 1, "hitter": h, "stroke": "serve" if k == 0 else "forehand",
                          "serve": "first" if k == 0 else "", "in_out": "in", "landing_x_m": 1.0,
                          "landing_depth_m": 10.0 if won else 5.0, "landing_side_m": 3.5 if k == 0 else "",
                          "direction": "cross" if won else "line", "label": "IMPORTED (MOCK)"})
        pts.append({"point": i, "server": srv, "winner": "player" if won else "opponent",
                    "break_point": "for" if i == 5 else "", "deuce": "False", "set_point": "",
                    "score_before": "30-30" if i == 7 else "0-0", "first_serve_in": "True",
                    "label": "IMPORTED (MOCK)"})
    write_csv(d / "shots.csv", shots)
    write_csv(d / "points.csv", pts)
    return d


def test_svimport_points_have_their_own_imported_class(tmp_path):
    sv = ft.read_svimport(sv_folder(tmp_path))
    assert sv["mock"] and sv["label"] == "IMPORTED (MOCK)" and len(sv["points"]) == 30
    p = sv["points"][1]
    assert p["features"]["last_combo"] == ("cross deep", "IMPORTED (MOCK)")
    assert p["features"]["return_depth"][1] == "IMPORTED (MOCK)"
    assert sv["points"][0]["features"]["serve_place"] == ("wide", "IMPORTED (MOCK)")
    assert sv["points"][5]["pressure"] and sv["points"][7]["thirty_all"]
    (tmp_path / "empty").mkdir()
    with pytest.raises(TacticsError, match="points.csv"):
        ft.read_svimport(tmp_path / "empty")
