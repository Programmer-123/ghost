"""The column map: aliases, unknown columns refused with their names, values refused, a user's map. Owner: aryan."""

from __future__ import annotations

import pytest

from svimport import columns as cols
from svimport import table as tb
from svimport.__main__ import main
from svimport.tests.conftest import write_csv_export

HEAD = ["Player", "Stroke", "Result", "Speed (MPH)", "Bounce (x)", "Bounce (y)", "Hit Side", "Video Time"]
ROW = ["Me", "Forehand", "In", 60, 1.0, 20.0, "near", 12.5]


def test_aliases_match_ignoring_case_and_spaces():
    cmap = cols.load()
    res = cols.resolve("shots", ["  player ", "STROKE", "Result", "speed  (mph)", "Point #?"], cmap,
                       allow_extra=True)
    assert res.index == {"player": 0, "stroke": 1, "result": 2, "speed_mph": 3}
    assert res.source["speed_mph"] == "RALLY" and "Point #?" in res.ignored


def test_every_alias_has_a_source_and_no_alias_is_listed_twice():
    cmap = cols.load()
    for table in ("shots", "points", "settings"):
        seen = set()
        for f, spec in cmap[table].items():
            for alias, src in spec["aliases"].items():
                key = " ".join(alias.split()).lower()
                assert key not in seen, (table, alias)
                seen.add(key)
                assert src, (table, f, alias)


def test_unknown_columns_are_refused_with_their_names(tmp_path):
    cmap = cols.load()
    with pytest.raises(cols.ImportRefused) as exc:
        cols.resolve("shots", HEAD + ["Racket Face", "Mood"], cmap)
    msg = str(exc.value)
    assert "'Racket Face'" in msg and "'Mood'" in msg and "--allow-extra" in msg


def test_cli_refuses_unknown_columns_with_exit_2(tmp_path, capsys):
    p = write_csv_export(tmp_path / "export.csv", HEAD + ["Racket Face"], [ROW + ["open"]])
    assert main(["read", str(p), "--player", "P00", "--out", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert "unknown column" in err and "'Racket Face'" in err
    assert not (tmp_path / "out" / "shots.csv").exists()
    assert main(["read", str(p), "--player", "P00", "--allow-extra", "--out", str(tmp_path / "out")]) == 0


def test_missing_required_and_twice_listed_fields_are_refused():
    cmap = cols.load()
    with pytest.raises(cols.ImportRefused, match="required field.*stroke"):
        cols.resolve("shots", ["Player", "Result"], cmap)
    with pytest.raises(cols.ImportRefused, match="two headers for one field"):
        cols.resolve("points", ["Set", "Set #", "Game", "Point", "Server", "Winner"], cmap)


def test_unknown_values_are_refused(tmp_path):
    p = write_csv_export(tmp_path / "e.csv", HEAD, [ROW, ["Me", "Tweener", "Maybe", 50, 0, 20, "near", 13.0]])
    with pytest.raises(cols.ImportRefused) as exc:
        tb.read_export(p, "P00", cols.load())
    assert "'Tweener'" in str(exc.value) and "'Maybe'" in str(exc.value)


def test_a_users_map_adds_an_alias(tmp_path):
    m = tmp_path / "map.yaml"
    m.write_text('shots:\n  stroke: {aliases: {"Shot Kind": mine}}\nvalues:\n  stroke: {tweener: forehand}\n')
    cmap = cols.load(m)
    assert {"Stroke", "Shot Kind"} <= set(cmap["shots"]["stroke"]["aliases"])
    head = ["Player", "Shot Kind", "Result"]
    p = write_csv_export(tmp_path / "e.csv", head, [["Me", "Tweener", "In"]])
    imp = tb.read_export(p, "P00", cmap)
    assert imp.shots[0]["stroke"] == "forehand" and imp.meta["columns"]["shots"]["stroke"]["source"] == "mine"


def test_which_player_is_you(tmp_path):
    p = write_csv_export(tmp_path / "e.csv", HEAD, [ROW, ["Them", "Backhand", "Out", 50, 0, 25, "far", 14.0]])
    with pytest.raises(cols.ImportRefused, match="--sv-player"):
        tb.read_export(p, "P00", cols.load())
    imp = tb.read_export(p, "P00", cols.load(), sv_player="me")
    assert [s["hitter"] for s in imp.shots] == ["player", "opponent"]
    assert [s["player_id"] for s in imp.shots] == ["P00", "opponent"]
    with pytest.raises(cols.ImportRefused, match="no shot is by"):
        tb.read_export(p, "P00", cols.load(), sv_player="Nobody")
