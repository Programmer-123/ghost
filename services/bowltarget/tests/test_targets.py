"""bowling: in session.yaml: presets, checks, plain words, both bowlers and batters, the web snippet. Owner: aryan."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from bowltarget import pitch as pt
from bowltarget import targets as tg
from bowltarget.cli import main

REPO = Path(__file__).resolve().parents[3]
WEB = REPO / "app" / "ghost" / "target" / "bowling" / "bowl.ts"
BASE = {"bowler_arm": "right", "bowling_side": "over", "batter": "right"}


def plan(targets, **top):
    return tg.plan({"bowling": dict(BASE, targets=targets, **top)})


def test_presets_and_numbers():
    p = plan({"a": {"length": "good", "line": "off"},
              "b": {"length_from_m": 3.0, "length_to_m": 5.5, "line_from_m": -0.2, "line_to_m": 0.1}})
    a, b = p.targets["a"], p.targets["b"]
    assert (a.length_from_m, a.length_to_m, a.line_from_m, a.line_to_m) == (6.0, 8.0, 0.1, 0.4)
    assert a.length_name == "good" and a.line_name == "off" and a.batter == "right"
    assert b.length_name == "" and b.line_name == "" and b.area_m2 == pytest.approx(2.5 * 0.3)
    assert list(p.targets) == ["a", "b"]


@pytest.mark.parametrize("name, key", [("Good length", "good"), ("yorker", "yorker"), ("SHORT", "short"),
                                       ("full", "full")])
def test_preset_names_as_people_write_them(name, key):
    assert plan({"a": {"length": name, "line": "off-stump channel"}}).targets["a"].length_name == key


def test_the_off_side_follows_the_batter():
    p = plan({"r": {"length": "good", "line": "off"}, "l": {"length": "good", "line": "off", "batter": "left"}})
    r, left = p.targets["r"], p.targets["l"]
    assert r.x_range() == pytest.approx((-0.4, -0.1))  # a right-hand batter's off side is on the bowler's left
    assert left.x_range() == pytest.approx((0.1, 0.4))
    assert pt.off_m(-0.3, "right") == pytest.approx(0.3) and pt.off_m(-0.3, "left") == pytest.approx(-0.3)


@pytest.mark.parametrize("arm, side, batter, words", [
    ("right", "over", "right", "Right-arm over the wicket to a right-hand batter: the off side is on your left"),
    ("left", "round", "right", "Left-arm round the wicket to a right-hand batter: the off side is on your left"),
    ("right", "round", "left", "Right-arm round the wicket to a left-hand batter: the off side is on your right"),
])
def test_bowler_words(arm, side, batter, words):
    assert pt.bowler_words(arm, side, batter).startswith(words)


def test_release_side_follows_arm_and_side():
    assert pt.release_xy("right", "over")[0] < 0 < pt.release_xy("right", "round")[0]
    assert pt.release_xy("left", "over")[0] > 0 > pt.release_xy("left", "round")[0]


@pytest.mark.parametrize("entry, words", [
    ({"length": "good"}, "line_from_m and line_to_m are both needed"),
    ({"length": "medium", "line": "off"}, "not a preset"),
    ({"length": "good", "line": "wide"}, "not a preset"),
    ({"length": "good", "length_from_m": 1, "line": "off"}, "not both"),
    ({"length_from_m": 8, "length_to_m": 6, "line": "off"}, "must be less than"),
    ({"length_from_m": 6, "length_to_m": 25, "line": "off"}, "must lie within"),
    ({"length": "good", "line_from_m": -2, "line_to_m": 0}, "must lie within"),
    ({"length_from_m": "six", "length_to_m": 8, "line": "off"}, "must be a number"),
    ({"length": "good", "line": "off", "batter": "both"}, "batter: right or left"),
    ({"length": "good", "line": "off", "width": 1}, "unknown key"),
    ("good", "expected a length and a line"),
])
def test_bad_targets_are_refused_with_the_reason(entry, words):
    with pytest.raises(tg.TargetError, match=words):
        plan({"B1": entry})


@pytest.mark.parametrize("top, words", [
    ({"bowler_arm": "both"}, "bowler_arm"), ({"bowling_side": "under"}, "bowling_side"),
    ({"batter": "ambi"}, "batter must be right or left"), ({"speed": 1}, "unknown key"),
])
def test_bad_bowling_maps_are_refused(top, words):
    raw = {"bowling": dict(BASE, targets={"a": {"length": "good", "line": "off"}}, **top)}
    with pytest.raises(tg.TargetError, match=words):
        tg.plan(raw)


def test_no_bowling_map_or_no_targets():
    with pytest.raises(tg.TargetError, match="no bowling: map"):
        tg.plan({"session": "s"})
    for bad in ({}, [1], "a"):
        with pytest.raises(tg.TargetError, match="targets"):
            tg.plan({"bowling": dict(BASE, targets=bad)})


def test_check_lines_say_every_block_and_that_targets_are_assumed():
    p = plan({"a": {"length": "good", "line": "off"}, "b": {"length": "yorker", "line": "middle", "batter": "left"}})
    lines = tg.check_lines(p)
    assert lines[0].startswith("Right-arm over the wicket to a right-hand batter")
    assert lines[1] == ("Block a: good length, 6.00 m to 8.00 m from the batter's stumps; off-stump channel, from "
                        "0.10 m off side to 0.40 m off side (to a right-hand batter).")
    assert lines[2].startswith("Block b: yorker, 0.40 m to 2.00 m from the batter's stumps; middle (at the stumps), "
                               "from 0.11 m leg side to 0.11 m off side (to a left-hand batter). (Right-arm over")
    assert lines[-1] == "Every number here is your setting: ASSUMED, not measured."


def test_check_command(tmp_path, capsys):
    raw = {"session": "s", "bowling": dict(BASE, targets={"good": {"length": "good", "line": "off"}})}
    (tmp_path / "session.yaml").write_text(yaml.safe_dump(raw))
    assert main(["check", str(tmp_path)]) == 0
    assert "Block good: good length, 6.00 m to 8.00 m" in capsys.readouterr().out
    (tmp_path / "session.yaml").write_text(yaml.safe_dump({"bowling": dict(BASE, targets={"x": {"length": "x"}})}))
    assert main(["check", str(tmp_path)]) == 2
    assert "not a preset" in capsys.readouterr().err
    assert main(["check", str(tmp_path / "nowhere")]) == 2
    assert "no session.yaml" in capsys.readouterr().err


def test_the_web_pages_snippet_parses():
    """The snippet /ghost/target/bowling writes (bowl.ts toYaml), pasted at the end of a session.yaml."""
    snippet = ("bowling:\n  bowler_arm: left\n  bowling_side: round\n  batter: right\n  targets:\n"
               "    good:\n      length_from_m: 6.00\n      length_to_m: 8.00\n      line_from_m: 0.10\n"
               "      line_to_m: 0.40\n    \"slower ones\":\n      length_from_m: 4.50\n      length_to_m: 6.00\n"
               "      line_from_m: -0.11\n      line_to_m: 0.11\n      batter: left\n")
    p = tg.plan(yaml.safe_load("session: nets-1\n" + snippet))
    assert (p.bowler_arm, p.bowling_side, p.batter) == ("left", "round", "right")
    assert p.targets["good"].length_name == "good" and p.targets["slower ones"].batter == "left"


def _web_presets(kind: str) -> dict[str, tuple[float, float]]:
    text = WEB.read_text(encoding="utf-8")
    block = re.search(rf"export const {kind}_PRESETS[^=]*=\s*\[(.*?)\]", text, re.S)
    assert block, f"{kind}_PRESETS not found in bowl.ts"
    rows = re.findall(r'id:\s*"(\w+)"[^}]*?from:\s*(-?[\d.]+),\s*to:\s*(-?[\d.]+)', block.group(1))
    return {i: (float(a), float(b)) for i, a, b in rows}


def test_the_web_presets_match():
    assert _web_presets("LENGTH") == tg.LENGTHS
    assert _web_presets("LINE") == tg.LINES


def test_the_web_pitch_matches():
    text = WEB.read_text(encoding="utf-8")
    val = lambda name: float(re.search(rf"\b{name}\s*=\s*([\d.]+)", text).group(1))  # noqa: E731
    assert val("PITCH_LENGTH_M") == pt.PITCH_LENGTH_M
    assert val("PITCH_HALF_WIDTH_M") == pt.PITCH_HALF_WIDTH_M
    assert val("WICKET_HALF_M") == pt.WICKET_HALF_M
    assert val("POPPING_M") == pt.POPPING_M
    assert val("RETURN_HALF_M") == pt.RETURN_HALF_M
