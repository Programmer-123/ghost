"""targets: in session.yaml: parsed, checked, said in plain words; the command line. Owner: aryan."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from targetmode import targets as tg
from targetmode.__main__ import main

SERVICES = Path(__file__).resolve().parents[2]
BASE = {"session": "s", "target": {"from_forehand_wall_m": 0.8, "height_m": 1.78},
        "blocks": {"IMG_1": "B1", "IMG_2": "B2", "IMG_3": "B3"}}


def test_no_targets_means_nothing_changes():
    p = tg.plan(dict(BASE))
    assert p.has_targets is False and p.targets == {}
    t = p.for_block("B1")
    assert t is not None and t.source == tg.FROM_SESSION and (t.x_m, t.y_m) == (0.8, 1.78) and t.standard_box


def test_targets_per_block_with_defaults_and_fallback():
    raw = dict(BASE, targets={"B1": {"from_forehand_wall_m": 0.4, "height_m": 2.28},
                              "B2": {"from_forehand_wall_m": 0.5, "height_m": 1.1, "half_width_m": 0.3,
                                     "half_height_m": 0.35}})
    p = tg.plan(raw)
    assert p.has_targets and p.unknown == []
    b1, b2, b3 = (p.for_block(b) for b in ("B1", "B2", "B3"))
    assert (b1.x_m, b1.y_m, b1.half_width_m, b1.half_height_m) == (0.4, 2.28, 0.4, 0.5) and b1.standard_box
    assert (b2.half_width_m, b2.half_height_m) == (0.3, 0.35) and not b2.standard_box
    assert b3.source == tg.FROM_SESSION and (b3.x_m, b3.y_m) == (0.8, 1.78)
    assert b2.bottom_m == pytest.approx(0.75) and b2.top_m == pytest.approx(1.45)


def test_a_block_without_any_target_is_none():
    raw = {"blocks": {"a": "B1", "b": "B2"}, "targets": {"B1": {"from_forehand_wall_m": 1, "height_m": 2}}}
    p = tg.plan(raw)
    assert p.for_block("B1") is not None and p.for_block("B2") is None
    lines = tg.check_lines(p)
    assert any("B2: no target of its own and no session target" in ln for ln in lines)


def test_the_box_is_cut_off_above_the_tin():
    t = tg.parse_entry("B", {"from_forehand_wall_m": 0.5, "height_m": 0.9}, "x")
    assert t.bottom_m == pytest.approx(0.63)
    assert "cut off 0.15 m above the tin" in t.words()


@pytest.mark.parametrize("entry, words", [
    ({"from_forehand_wall_m": 7, "height_m": 2}, "off the front wall"),
    ({"from_forehand_wall_m": 1, "height_m": 5}, "out line"),
    ({"from_forehand_wall_m": 1, "height_m": 0}, "above 0"),
    ({"from_forehand_wall_m": 1}, "height_m is missing"),
    ({"from_forehand_wall_m": "near", "height_m": 2}, "must be a number"),
    ({"from_forehand_wall_m": 1, "height_m": 2, "half_width_m": 0}, "half_width_m"),
    ({"from_forehand_wall_m": 1, "height_m": 2, "half_height_m": 3}, "half_height_m"),
    ({"from_forehand_wall_m": 1, "height_m": 2, "radius": 1}, "unknown key"),
    ({"from_forehand_wall_m": 1, "height_m": 0.2, "half_height_m": 0.3}, "below 0.63"),
    ("high", "expected"),
])
def test_bad_targets_are_refused_with_the_reason(entry, words):
    with pytest.raises(tg.TargetError, match=words):
        tg.plan(dict(BASE, targets={"B1": entry}))


def test_targets_must_be_a_map():
    for bad in ([1, 2], {}, "B1"):
        with pytest.raises(tg.TargetError):
            tg.plan(dict(BASE, targets=bad))


def test_a_target_for_a_block_not_in_blocks_is_flagged():
    p = tg.plan(dict(BASE, targets={"B9": {"from_forehand_wall_m": 1, "height_m": 2}}))
    assert p.unknown == ["B9"]


def test_numeric_block_names_are_read_as_text():
    p = tg.plan({"blocks": {"IMG_1": 1}, "targets": {1: {"from_forehand_wall_m": 1, "height_m": 2}}})
    assert p.blocks == ["1"] and "1" in p.targets and p.unknown == []


def test_the_default_box_is_still_shotqs():
    """Copied, never imported: shotq/rule.py's own text must still say the same."""
    text = (SERVICES / "shotq" / "rule.py").read_text()
    val = lambda name: float(re.search(rf"^{name} = ([\d.]+)", text, re.M).group(1))  # noqa: E731
    assert val("WALL_X_TOL_M") == tg.HALF_WIDTH_M
    assert val("HEIGHT_TOL_M") == tg.HALF_HEIGHT_M
    assert val("TIN_CLEAR_M") == tg.TIN_CLEAR_M


def test_the_web_pages_snippet_parses(tmp_path):
    """The snippet /ghost/target writes (app/ghost/target/target.ts toYaml), pasted under a session.yaml."""
    snippet = ("targets:\n  deep:\n    from_forehand_wall_m: 0.40\n    height_m: 2.28\n    half_width_m: 0.40\n"
               "    half_height_m: 0.50\n  \"low hard\":\n    from_forehand_wall_m: 0.50\n    height_m: 1.10\n"
               "    half_width_m: 0.30\n    half_height_m: 0.35\n")
    raw = yaml.safe_load(yaml.safe_dump(BASE) + snippet)
    p = tg.plan(raw)
    assert set(p.targets) == {"deep", "low hard"} and p.targets["low hard"].half_width_m == 0.3


def test_check_command_prints_each_block(tmp_path, capsys):
    raw = dict(BASE, targets={"B1": {"from_forehand_wall_m": 0.4, "height_m": 2.28}})
    (tmp_path / "session.yaml").write_text(yaml.safe_dump(raw))
    assert main(["check", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Block B1: 0.40 m from the forehand side wall, 2.28 m high (0.50 m above the service line)" in out
    assert "Block B2: no target of its own, uses the session's: 0.80 m from the forehand side wall, 1.78 m high " \
           "(on the service line)" in out


def test_check_command_refuses_bad_files(tmp_path, capsys):
    assert main(["check", str(tmp_path)]) == 2
    (tmp_path / "session.yaml").write_text(yaml.safe_dump(dict(BASE, targets={"B1": {"height_m": 2}})))
    assert main(["check", str(tmp_path)]) == 2
    assert "from_forehand_wall_m is missing" in capsys.readouterr().err
    (tmp_path / "session.yaml").write_text(yaml.safe_dump(dict(BASE, targets={"B7": {"from_forehand_wall_m": 1,
                                                                                    "height_m": 2}})))
    assert main(["check", str(tmp_path)]) == 2
    assert "B7 under targets: is not a block" in capsys.readouterr().err


def test_check_without_targets(tmp_path, capsys):
    (tmp_path / "session.yaml").write_text(yaml.safe_dump(BASE))
    assert main(["check", str(tmp_path)]) == 0
    assert "No targets: in session.yaml" in capsys.readouterr().out


def test_mock_command_writes_a_two_block_session(tmp_path, capsys):
    assert main(["mock", "--out", str(tmp_path / "m")]) == 0
    raw = next((tmp_path / "m" / "raw" / "sessions").iterdir())
    p = tg.plan(yaml.safe_load((raw / "session.yaml").read_text()))
    assert p.has_targets and p.blocks == ["deep", "low"]
    assert (p.targets["deep"].x_m, p.targets["deep"].y_m) != (p.targets["low"].x_m, p.targets["low"].y_m)
    assert main(["mock", "--out", str(tmp_path / "m")]) == 2


def test_owner_lines_no_dashes_short_lines():
    pkg = Path(__file__).resolve().parents[1]
    for p in list(pkg.glob("*.py")) + list((pkg / "tests").glob("*.py")):
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, p.name
        assert all(len(line) <= 120 for line in text.splitlines()), p.name
        assert "Owner: aryan." in text.split('"""')[1], p.name
