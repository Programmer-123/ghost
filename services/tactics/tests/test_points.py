"""The points sheet: checks, the score rules, the serve order and the pressure flags. Owner: aryan."""

from __future__ import annotations

from pathlib import Path

import pytest

from tactics import points
from tactics.cli import main
from tactics.io import TacticsError


def sheet(winners: list[str], fmt: dict | None = None, first: str = "wearer") -> list[dict]:
    """Points with the server the score says, so the sheet always checks."""
    sc = points.Scorer({**points.FORMAT, **(fmt or {})}, first)
    out = []
    for w in winners:
        out.append({"server": sc.peek()["server_by_score"], "winner": w})
        sc.add(w)
    return out


def scored(winners: list[str], fmt: dict | None = None) -> tuple[list[dict], dict]:
    sh, err = points.parse({"format": fmt or {}, "first_server": "wearer", "points": sheet(winners, fmt)})
    assert err == []
    out, res, err = points.score(sh)
    assert err == []
    return out, res


W, O = "wearer", "other"


def test_a_love_game_and_serve_changes_each_game():
    out, res = scored([W] * 4 + [O])
    assert res["games_now"] == {"wearer": 1, "other": 0}
    assert [p["server_by_score"] for p in out] == [W] * 4 + [O]
    assert out[3]["set_point"] == "" and out[3]["break_point"] == ""


def test_thirty_all_deuce_advantage_and_break_points():
    # the wearer serves: 15-0, 15-15, 30-15, 30-30, 40-30, deuce, ad out, deuce, ...
    out, res = scored([W, O, W, O, W, O, O, W, W, W])
    assert out[4]["thirty_all"] and not out[3]["thirty_all"]
    assert out[6]["deuce"] and out[6]["break_point"] == ""
    assert out[7]["break_point"] == "against"  # 40-ad to the receiver
    assert out[8]["deuce"]
    assert res["games_now"] == {"wearer": 1, "other": 0}
    assert all(p["pressure"] == bool(p["pressure_kinds"]) for p in out)


def test_no_ad_deciding_point():
    out, res = scored([W, W, W, O, O, O, O], {"no_ad": True})
    assert out[6]["deuce"] and out[6]["break_point"] == "against"
    assert res["games_now"] == {"wearer": 0, "other": 1}


def test_a_set_with_a_tiebreak_its_serve_order_and_set_points():
    winners = []
    for g in range(12):  # each holds serve: 6-6
        winners += [W] * 4 if g % 2 == 0 else [O] * 4
    tb = [W, W, O, W, O, W, W, W, W]  # 7-2 to the wearer
    out, res = scored(winners + tb)
    tbs = out[48:]
    assert all(p["tiebreak"] for p in tbs)
    # the wearer served game 1, so game 13 (the tiebreak) starts with the wearer, then two each
    assert [p["server_by_score"] for p in tbs] == [W, O, O, W, W, O, O, W, W]
    assert res["finished"] and res["set_scores"] == [{"wearer": 7, "other": 6}]
    assert tbs[-1]["set_point"] == "for" and tbs[-1]["match_point"] == "for"
    assert out[40]["set_point"] == ""  # 5-5 on games: nobody one game from the set
    # at 5-4 on games, 0-40 on the other's serve: a break point and a set point for the wearer
    out2, _ = scored([W] * 4 + [O] * 4 + [W] * 4 + [O] * 4 + [W] * 4 + [O] * 4 + [W] * 4 + [O] * 4 + [W] * 4 + [W] * 4)
    assert out2[-1]["set_point"] == "for" and out2[-1]["break_point"] == "for"


def test_the_sheets_server_is_checked_and_a_match_cannot_go_on():
    sh, err = points.parse({"points": [{"server": "wearer", "winner": "wearer"}] * 5})
    _, _, err = points.score(sh)
    assert any("by the score other serves" in m for m in err)
    sh, _ = points.parse({"points": sheet([W] * 24) + [{"server": "other", "winner": "other"}]})
    _, res, err = points.score(sh)
    assert res["finished"] and any("already over" in m for m in err)


def test_parse_lists_every_problem():
    _, err = points.parse({"points": [{"server": "me", "winner": "other", "how": "lucky", "serve": "third",
                                       "colour": 1},
                                      {"rally": "a", "server": "wearer", "winner": "wearer", "how": "double fault"},
                                      {"rally": "a", "server": "wearer", "winner": "other", "how": "double fault",
                                       "serve": "first"}],
                           "format": {"best_of": 2, "sets": 3}, "extra": 1})
    text = "\n".join(err)
    for bit in ("server must be", "how must be", "serve must be", "unknown key 'colour'", "won by the receiver",
                "ends on the second serve", "already point 2", "best_of", "unknown key 'sets'", "unknown key 'extra'"):
        assert bit in text, bit


def test_check_command(tmp_path: Path, capsys, mock_files):
    assert main(["check", str(mock_files["points"])]) == 0
    assert "points sheet OK (MOCK)" in capsys.readouterr().out
    bad = tmp_path / "bad.yaml"
    bad.write_text("points:\n  - {server: wearer, winner: nobody}\n", encoding="utf-8")
    assert main(["check", str(bad)]) == 2
    assert "winner must be" in capsys.readouterr().err
    with pytest.raises(TacticsError):
        points.load(str(bad))
