"""The MOCK export end to end: xlsx written and read back, tables written and read back, the score rebuilt, and
the bounce table's shape. Owner: aryan."""

from __future__ import annotations

import json

import pytest

from svimport import mock, xlsx
from svimport import table as tb
from svimport.__main__ import load_tables, main, write_tables


def test_xlsx_round_trip(tmp_path):
    sheets = {"A": [["h1", "h2", "h3"], ["x", 1.5, None], [None, None, "z & <y>"]], "B b": [["only"]]}
    back = xlsx.read(xlsx.write(tmp_path / "t.xlsx", sheets))
    assert back["A"] == [["h1", "h2", "h3"], ["x", 1.5], [None, None, "z & <y>"]]
    assert back["B b"] == [["only"]]
    (tmp_path / "bad.xlsx").write_text("not a zip")
    with pytest.raises(xlsx.XlsxError):
        xlsx.read(tmp_path / "bad.xlsx")


def test_mock_is_labelled_mock_and_never_measured(imported):
    assert imported.meta["mock"] and imported.meta["label"] == "IMPORTED (MOCK)"
    assert imported.meta["sv_player"] == mock.PLAYER
    rows = imported.shots + imported.bounces + imported.points
    assert {r["label"] for r in rows} == {"IMPORTED (MOCK)"} and {r["source"] for r in rows} == {"swingvision"}
    assert imported.meta["counts"]["player_shots"] > 200 and imported.points


def test_tables_round_trip(imported, tmp_path):
    got = write_tables(imported, tmp_path)
    shots, points, meta = load_tables(got["shots"])
    assert len(shots) == len(imported.shots) and len(points) == len(imported.points)
    for a, b in zip(shots, imported.shots):
        for k in tb.SHOT_COLUMNS:
            want = b[k]
            assert (a[k] if a[k] is not None else "") == (want if want is not None else ""), k
    assert meta["sha256"] == imported.meta["sha256"]
    assert points[0]["tiebreak"] is False and isinstance(points[0]["deuce"], bool)


def test_bounce_table_shape(imported, tmp_path):
    got = write_tables(imported, tmp_path)
    head = got["bounces"].read_text().splitlines()[0].split(",")
    assert head == tb.BOUNCE_COLUMNS
    assert {"t_bounce_s", "landing_x_m", "landing_y_m", "sv_call", "shot_id", "stroke"} <= set(head)
    rows = tb.read_csv(got["bounces"])
    assert len(rows) == sum(s["court_x_m"] is not None for s in imported.shots)
    assert {r["sv_call"] for r in rows} <= {"in", "out", "unknown"}
    by_id = {s["shot_id"]: s for s in imported.shots}
    for r in rows:
        s = by_id[r["shot_id"]]
        assert (r["landing_x_m"], r["landing_y_m"]) == (s["landing_x_m"], s["landing_y_m"])
        assert r["t_bounce_s"] is None and "no bounce time" in r["missing"]
        assert r["sv_call"] == (s["in_out"] if s["in_out"] in ("in", "out") else "unknown")


def test_every_mock_landing_is_on_the_far_half_when_in(imported):
    for s in imported.shots:
        if s["in_out"] == "in" and s["landing_y_m"] is not None:
            assert 11.885 <= s["landing_y_m"] <= 23.77 + 1e-6
            if s["stroke"] == "serve":
                assert 0 <= s["landing_side_m"] <= 4.115 + 1e-6 and 0 <= s["landing_depth_m"] <= 6.4 + 1e-6


def _pt(i, game, server, winner, set_=1):
    return {"point_id": i, "set": set_, "game": game, "point": i, "server": server, "winner": winner}


def test_score_marks_break_deuce_and_set_points():
    pts = []
    # game 1, opponent serving: 0-15, 0-30, 0-40 (break points for you at 0-40), you win
    for i, w in enumerate(["player", "player", "player", "player"]):
        pts.append(_pt(i, 1, "opponent", w))
    tb.score(pts)
    assert [p["score_before"] for p in pts] == ["0-0", "0-15", "0-30", "0-40"]
    assert [p["break_point"] for p in pts] == ["", "", "", "for"]
    pts = []
    seq = ["player", "opponent"] * 3 + ["player", "player"]  # to deuce, then advantage in, game
    for i, w in enumerate(seq):
        pts.append(_pt(i, 1, "player", w))
    tb.score(pts)
    assert pts[6]["deuce"] and pts[6]["score_before"] == "deuce" and pts[7]["score_before"] == "ad in"
    assert pts[5]["score_before"] == "40-30" and pts[5]["break_point"] == ""
    pts = [_pt(i, 1, "player", "opponent") for i in range(4)]
    tb.score(pts)
    assert pts[3]["score_before"] == "0-40" and pts[3]["break_point"] == "against"
    # set points: you lead 5-0 in games, serving at 40-0
    pts = []
    i = 0
    for g in range(1, 6):
        for _ in range(4):
            pts.append(_pt(i, g, "player", "player"))
            i += 1
    for _ in range(4):
        pts.append(_pt(i, 6, "player", "player"))
        i += 1
    tb.score(pts)
    assert pts[-1]["games_before"] == "5-0" and pts[-1]["set_point"] == "for"
    assert pts[-5]["set_point"] == ""


def test_tiebreak_at_six_all():
    pts, i = [], 0
    for g in range(1, 13):
        w = "player" if g % 2 else "opponent"
        for _ in range(4):
            pts.append(_pt(i, g, w, w))
            i += 1
    pts.append(_pt(i, 13, "player", "player"))
    tb.score(pts)
    assert pts[-1]["tiebreak"] and pts[-1]["games_before"] == "6-6" and pts[-1]["set_point"] == ""


def test_mock_command_runs_end_to_end(tmp_path, capsys):
    assert main(["mock", "--out", str(tmp_path), "--run"]) == 0
    doc = json.loads((tmp_path / "insights.json").read_text())
    assert doc["mock"] and doc["label"] == "IMPORTED (MOCK)" and doc["report_only"]
    assert any(f["kind"] == "called" for f in doc["findings"])
    assert "MOCK" in capsys.readouterr().out
