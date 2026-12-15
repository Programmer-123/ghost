"""The court, the hitter's frame and the 2 SD rule: serve's, copied, and checked against serve's text.
Owner: aryan."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from groundtarget import court as ct
from groundtarget import targets as tg
from groundtarget import zone as zn

SERVICES = Path(__file__).resolve().parents[2]
SERVE = SERVICES / "serve"


def _funcs(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    return {n.name: ast.get_source_segment(text, n) for n in ast.walk(ast.parse(text))
            if isinstance(n, ast.FunctionDef)}


def test_the_rule_is_serves_word_for_word():
    ours, theirs = _funcs(SERVICES / "groundtarget" / "zone.py"), _funcs(SERVE / "zone.py")
    for name in ("verdict", "margins"):
        assert ours[name] == theirs[name], name
    text = (SERVE / "zone.py").read_text(encoding="utf-8")
    assert "CLOSE_K = 2.0" in text and zn.CLOSE_K == 2.0 == tg.CLOSE_K


def test_the_sizes_are_serves():
    text = (SERVE / "court.py").read_text(encoding="utf-8")
    for line in ("LENGTH_M = 23.77", "SINGLES_WIDTH_M = 8.23", "DOUBLES_WIDTH_M = 10.97", "NET_Y_M = LENGTH_M / 2.0",
                 "SERVICE_FROM_NET_M = 6.40", "CENTRE_LINE_HALF_M = 0.025", "BOX_WIDTH_M = SINGLES_WIDTH_M / 2.0"):
        assert line in text, line
    assert (ct.LENGTH_M, ct.SINGLES_WIDTH_M, ct.DOUBLES_WIDTH_M, ct.SERVICE_FROM_NET_M) == (23.77, 8.23, 10.97, 6.40)


def test_the_frame_is_serves_box_frame_turned_to_the_hitter():
    text = (SERVE / "court.py").read_text(encoding="utf-8")
    # serve: side = wide_sign * x, depth = y - NET; the ad box's wide_sign is +1, so a near-end shot's frame is it
    assert "np.column_stack([wide_sign(side) * p[:, 0], p[:, 1] - NET_Y_M])" in text
    assert 'return -1.0 if check_side(side) == "deuce" else 1.0' in text
    assert ct.to_frame(1.5, 20.0, "near") == pytest.approx((1.5, 20.0 - 11.885))
    assert ct.to_frame(1.5, 3.0, "far") == pytest.approx((-1.5, 11.885 - 3.0))
    for end in ct.ENDS:
        assert ct.from_frame(*ct.to_frame(-2.0, 17.0, end), end) == pytest.approx((-2.0, 17.0))
    assert ct.own_half(1.0, 2.0, "near") == (1.0, 2.0)
    assert ct.own_half(1.0, 21.0, "far") == pytest.approx((-1.0, 23.77 - 21.0))
    with pytest.raises(ValueError):
        ct.end_sign("middle")


def _zone() -> tg.Zone:
    return tg.parse_entry("fh", {"stroke": "forehand", "side_from_m": -3.0, "side_to_m": -1.0,
                                 "depth_from_m": 8.0, "depth_to_m": 11.0}, "t", "right")


def _row(side: float, depth: float, end: str = "near", sx: float = 0.05, sy: float = 0.15, **kw) -> dict:
    x, y = ct.from_frame(side, depth, end)
    r = {"shot_id": "c:r0:s1", "landing_x_m": x, "landing_y_m": y, "landing_sd_x_m": sx, "landing_sd_y_m": sy,
         "hit_end": end, "in_out": "in"}
    r.update(kw)
    return r


def test_judging_in_unsure_and_miss_ways():
    z = _zone()
    assert zn.judge(_row(-2.0, 9.5), z).zone == zn.IN
    assert zn.judge(_row(-2.0, 9.5, "far"), z).zone == zn.IN  # the far end's frame turns round
    assert zn.judge(_row(-2.0, 10.8), z).zone == zn.UNSURE  # 0.20 inside, 2 SD is 0.30
    j = zn.judge(_row(-3.6, 11.6, in_out="out"), z)
    assert j.zone == zn.MISS and j.directions == ["long", "wide"] and j.out
    assert zn.judge(_row(-0.5, 7.0), z).directions == ["short", "inside"]
    assert zn.judge({"shot_id": "x", "in_out": "net"}, z).directions == ["net"]
    nb = zn.judge({"shot_id": "x", "in_out": None, "landing_x_m": None, "landing_y_m": None}, z)
    assert nb.zone == zn.NO_BOUNCE
    assert zn.judge(_row(-2.0, 9.5, hit_end=None), z).zone == zn.NO_BOUNCE
    mid = tg.parse_entry("m", {"stroke": "forehand", "side_from_m": -1.0, "side_to_m": 1.0,
                               "depth_from_m": 8.0, "depth_to_m": 11.0}, "t", "right")
    assert zn.judge(_row(2.0, 9.5), mid).directions == ["right"]
    t = zn.tally([zn.judge(_row(-2.0, 9.5), z), zn.judge(_row(-2.0, 10.8), z), zn.judge(_row(-0.5, 7.0), z)])
    assert (t["in"], t["unsure"], t["miss"], t["judged"]) == (1, 1, 1, 3)
    assert t["ways"] == {"short": 1, "inside": 1}
