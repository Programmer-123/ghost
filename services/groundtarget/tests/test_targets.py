"""The groundstrokes: map: presets, the hand, refusals, the words, and the web page's copy of all of it.
Owner: aryan."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from groundtarget import cli
from groundtarget import targets as tg

REPO = Path(__file__).resolve().parents[3]
WEB = REPO / "app" / "ghost" / "target" / "groundstrokes" / "ground.ts"
WEB_TEST = WEB.with_name("ground.test.ts")


def _plan(blocks: dict, hand: str = "right", **top) -> tg.Plan:
    return tg.plan({"groundstrokes": {"hand": hand, "blocks": blocks, **top}})


def test_presets_follow_stroke_and_hand():
    z = tg.preset_zone("forehand", "right", "cross", "deep")
    assert z == pytest.approx((-4.115, -0.5, 6.40, 11.885))
    assert tg.preset_zone("forehand", "right", "line", "deep") == pytest.approx((0.5, 4.115, 6.40, 11.885))
    assert tg.preset_zone("backhand", "right", "cross", "short") == pytest.approx((2.0, 4.115, 1.5, 5.0))
    assert tg.preset_zone("forehand", "left", "cross", "back") == pytest.approx((0.5, 4.115, 8.885, 11.885))
    assert tg.cross_sign("backhand", "left") == -1.0


def test_a_depth_band_and_your_own_rectangle():
    p = _plan({"a": {"stroke": "forehand", "aim": "cross", "length": "deep", "depth_from_m": 9.0,
                     "depth_to_m": 11.885, "clips": ["a1", "a2"]},
               "b": {"stroke": "backhand", "side_from_m": -5.0, "side_to_m": 1.0, "depth_from_m": 9.0,
                     "depth_to_m": 13.0}})
    a, b = p.zones["a"], p.zones["b"]
    assert (a.depth_lo, a.clips) == (9.0, ("a1", "a2"))
    assert "your own depth band" in a.kind_words()
    assert (b.side_lo, b.depth_hi, b.clips) == (-4.115, 11.885, ("b",))
    assert any("cut off" in w for w in tg.warnings(b))
    assert p.block_of_clip() == {"a1": "a", "a2": "a", "b": "b"}


@pytest.mark.parametrize("entry, words", [
    ({"aim": "cross", "length": "deep"}, "stroke must be forehand or backhand"),
    ({"stroke": "forehand", "aim": "cross"}, "give aim"),
    ({"stroke": "forehand", "aim": "middle", "length": "deep"}, "aim 'middle'"),
    ({"stroke": "forehand", "aim": "cross", "length": "huge"}, "length 'huge'"),
    ({"stroke": "forehand", "aim": "cross", "length": "deep", "depth_from_m": 9}, "both depth_from_m"),
    ({"stroke": "forehand", "side_from_m": 0, "side_to_m": 1, "depth_from_m": 9}, "both depth_from_m"),
    ({"stroke": "forehand", "side_from_m": 0, "side_to_m": 1}, "all four"),
    ({"stroke": "forehand", "aim": "cross", "length": "deep", "side_from_m": 0, "side_to_m": 1,
      "depth_from_m": 1, "depth_to_m": 2}, "not both"),
    ({"stroke": "forehand", "side_from_m": 1, "side_to_m": 0, "depth_from_m": 1, "depth_to_m": 2}, "less than"),
    ({"stroke": "forehand", "side_from_m": 0, "side_to_m": 1, "depth_from_m": 12, "depth_to_m": 14}, "outside"),
    ({"stroke": "forehand", "side_from_m": 0, "side_to_m": 0.2, "depth_from_m": 1, "depth_to_m": 2}, "at least"),
    ({"stroke": "forehand", "side_from_m": "x", "side_to_m": 1, "depth_from_m": 1, "depth_to_m": 2}, "a number"),
    ({"stroke": "forehand", "aim": "cross", "length": "deep", "colour": "red"}, "unknown key"),
    ({"stroke": "forehand", "aim": "cross", "length": "deep", "clips": []}, "clips:"),
])
def test_bad_blocks_are_refused_with_the_reason(entry, words):
    with pytest.raises(tg.TargetError, match=re.escape(words)):
        _plan({"x": entry})


def test_bad_maps_are_refused():
    ok = {"stroke": "forehand", "aim": "cross", "length": "deep"}
    for raw, words in (({}, "no groundstrokes"), ({"groundstrokes": {"blocks": {"a": ok}}}, "hand must be"),
                       ({"groundstrokes": {"hand": "right", "blocks": {}}}, "blocks:"),
                       ({"groundstrokes": {"hand": "right", "blocks": {"a": ok}, "x": 1}}, "unknown key"),
                       ({"groundstrokes": {"hand": "right", "blocks": {"a:b": ok}}}, "plain characters"),
                       ({"groundstrokes": {"hand": "right", "blocks": {"a": ok, "b": dict(ok, clips=["a"])}}},
                        "a clip belongs to one block")):
        with pytest.raises(tg.TargetError, match=words):
            tg.plan(raw)


def test_check_lines_and_the_warning_on_a_thin_zone():
    p = _plan({"thin": {"stroke": "forehand", "side_from_m": 0, "side_to_m": 0.5, "depth_from_m": 9,
                        "depth_to_m": 11.885}})
    lines = tg.check_lines(p)
    assert lines[0].startswith("Right-handed: cross-court with the forehand is to your left")
    assert any("0.50 m wide" in ln and "0.92 m" in ln for ln in lines)
    assert lines[-1] == "Every number here is your setting: ASSUMED, not measured."


def test_check_command(tmp_path, capsys):
    (tmp_path / "session.yaml").write_text("groundstrokes:\n  hand: left\n  blocks:\n    a:\n      stroke: backhand\n"
                                           "      aim: line\n      length: short\n", encoding="utf-8")
    code, text = cli.check(tmp_path)
    assert code == 0 and "Block a (clips: a): backhand down the line, short angle" in text
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "session.yaml").write_text("groundstrokes: {hand: up}\n", encoding="utf-8")
    assert cli.main(["check", str(tmp_path / "bad")]) == 2
    assert "hand must be right or left" in capsys.readouterr().err


def _snippet() -> str:
    m = re.search(r"const SNIPPET =\n((?:\s*\".*\"(?: \+|;)?\n)+)", WEB_TEST.read_text(encoding="utf-8"))
    assert m, "SNIPPET not found in ground.test.ts"
    return "".join(re.findall(r"\"(.*?)\"", m.group(1))).encode().decode("unicode_escape")


def test_the_web_pages_snippet_parses_and_says_the_same_words():
    p = tg.plan(yaml.safe_load(_snippet()))
    assert list(p.zones) == ["fh-cross", "bh-line", "my-zone"]
    words = WEB_TEST.read_text(encoding="utf-8")
    for z in p.zones.values():
        assert f'"{z.words()}"' in words, z.words()
    assert p.zones["my-zone"].depth_hi == 11.885


def test_the_web_presets_match():
    text = WEB.read_text(encoding="utf-8")
    for name, (d0, d1) in tg.LENGTHS.items():
        m = re.search(rf"{name}: {{ from_m: ([\d.]+), to_m: ([\d.]+), side_from_m: ([\d.]+),", text)
        assert m, name
        assert (float(m.group(1)), float(m.group(2)), float(m.group(3))) == pytest.approx((d0, d1,
                                                                                          tg.SIDE_FROM_M[name]))
    assert "half_width_m: 4.115" in text and "service_m: 6.4" in text and "baseline_m: 11.885" in text
    assert "MIN_SIZE_M = 0.3;" in text and "WARN_SIZE_M = 0.92;" in text
    assert tg.MIN_SIZE_M == 0.3 and tg.WARN_SIZE_M == pytest.approx(0.92)
