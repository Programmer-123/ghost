"""The MOCK session end to end: clicks to pitching points, judged, tested and written as an honest page.
Owner: aryan."""

from __future__ import annotations

import html
import re

import numpy as np
import pytest

from bowltarget import mock
from bowltarget import report as rp
from bowltarget import stats
from bowltarget import zone

WANT = {"in": (zone.IN, []), "full": (zone.MISS, ["full"]), "short": (zone.MISS, ["short"]),
        "off": (zone.MISS, ["wide_off"]), "leg": (zone.MISS, ["down_leg"]), "edge": (zone.UNSURE, []),
        "toss": (zone.NO_PITCH, [])}


def test_the_table_finds_the_true_pitching_points(mock_run):
    rows = {r["delivery_id"]: r for r in mock_run["table"]["rows"]}
    assert mock_run["table"]["label"] == "MOCK" and mock_run["table"]["report_only"] is True
    errs = []
    for t in mock_run["truth"]:
        r = rows[t["delivery_id"]]
        if t["pitch_xy_m"] is None:
            assert r["pitch_x_m"] is None and r["result"] == "full_toss"
            continue
        d = np.array([r["pitch_x_m"], r["pitch_y_m"]]) - np.array(t["pitch_xy_m"])
        errs.append(np.abs(d) / np.array([r["sd_x_m"], r["sd_y_m"]]))
    errs = np.array(errs)
    assert len(errs) == 48 and (errs < 4).all() and np.median(errs) < 1.5


def test_every_delivery_is_judged_as_the_mock_planned_it(mock_run):
    by_id = {d["delivery_id"]: d for b in mock_run["rep"]["blocks"] for d in b.get("judged", [])}
    for t in mock_run["truth"]:
        j = by_id[t["delivery_id"]]
        assert (j["zone"], j["directions"]) == WANT[t["kind"]], t


def test_the_counts_per_block(mock_run):
    n = mock_run["rep"]["numbers"]
    got = {b["block"]: (n[b["key"] + ".in"]["value"], n[b["key"] + ".of"]["value"]) for b in mock_run["rep"]["blocks"]}
    want = {b: (k.count("in"), len(k) - k.count("toss")) for b, k in mock.KINDS.items()}
    assert got == want == {"good-length": (11, 23), "yorkers": (6, 15), "short": (6, 10)}


def test_the_test_uses_targetmodes_minimum_and_finds_the_planted_knee(mock_run):
    assert stats.MIN_PER_GROUP == 8
    b1, b2, b3 = mock_run["rep"]["blocks"]
    assert b1["test"]["status"] == "ok" and [s["measure"] for s in b1["separates"]] == ["front_knee_deg"]
    assert b2["test"]["status"] != "ok" and b3["test"]["status"] != "ok"
    assert b2["separates"] == [] and b3["separates"] == []


def test_the_most_reliable_target_is_said_honestly(mock_run):
    best = mock_run["rep"]["best"]
    assert best["top_name"] == "short" and best["next_name"] == "good-length"
    assert best["beats_chance"] is False and 0.05 < best["p_fisher"] <= 1.0
    text = _visible(mock_run["html"])
    assert "Fisher’s exact test (two-sided) gives p 0.708 [ MOCK ]" in text
    assert "the gap is small enough to be chance with this many deliveries" in text


def _visible(page: str) -> str:
    body = page.split("<body", 1)[1]
    body = re.sub(r"<style.*?</style>", " ", body, flags=re.S)
    body = re.sub(r"<svg.*?</svg>", " ", body, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", body))).replace(" .", ".")


def test_the_page_says_mock_and_the_wording(mock_run):
    text = _visible(mock_run["html"])
    assert "[ MOCK ] Made-up demo data: no number here measures a real bowler." in text
    assert "Target practice" in text and "11 of 23 in the zone [ MOCK ]" in text
    assert "Misses went 3 too full, 3 too short, 2 wide of off and 2 down leg [ COUNT ]" in text
    assert "2 too close to call, never counted in." in text
    assert ("Not enough deliveries to tell what your in-zone deliveries did differently: the test needs at least 8 "
            "[ ASSUMED (MOCK) ] in the zone and as many misses; this block had 6 and 8 [ COUNT ]") in text
    assert text.count("[ Ghost's coaching text ]") == 4
    assert "[ MEASURED ]" not in text.split("worked out by code")[0].rsplit("The detail", 1)[0]


def test_every_number_on_the_page_comes_from_the_ledger(mock_run):
    """Every <span class="num"> holds a ledger value's shown text; no other digit appears in the visible text
    except in names (the session, block names, the mock's module name) and the key's fixed words."""
    page, n = mock_run["html"], mock_run["rep"]["numbers"]
    shown = {v["shown"] for v in n.values()}
    nums = re.findall(r'<span class="num">([^<]*)</span>', page)
    assert nums and all(html.unescape(x) in shown for x in nums)
    rest = re.sub(r'<span class="num">[^<]*</span>', " ", page)
    text = _visible(rest)
    for name in [mock.NAME, *mock.KINDS, "bowltarget/mock.py"]:
        text = text.replace(name, " ")
    assert re.findall(r"\d", text) == []


def test_every_number_has_a_label_and_a_source(mock_run):
    for k, v in mock_run["rep"]["numbers"].items():
        assert v["label"] in ("MOCK", "PREDICTED (MOCK)", "ASSUMED (MOCK)", "COUNT"), k
        assert v["source"], k


def test_the_pitch_map_colours():
    t = mock.make_plan({"bowling": mock.BOWLING}).targets["good-length"]
    svg = rp.pitch_svg(t, [(-0.25, 7.0, zone.IN), (-0.25, 9.5, zone.MISS), (-0.25, 7.95, zone.UNSURE)])
    assert 'fill="#5BE7F0"' in svg and svg.count('stroke="#FF8A3D"') == 3 and svg.count('fill="none"') == 1
    assert "OFF" in svg and "LEG" in svg


def test_a_session_without_measures_says_so(mock_run, tmp_path):
    from bowltarget import cli

    p = mock_run["paths"]
    out = cli.build(p["session"], p["labels"], out=tmp_path / "o")
    text = _visible(out["html"].read_text(encoding="utf-8"))
    assert "No body, watch or radar numbers came with this session" not in text  # the radar came with the labels
    assert "Not given for this session: front knee angle at release" in text


@pytest.mark.parametrize("seed", [1, 2])
def test_other_seeds_still_judge_as_planned(seed, tmp_path):
    from bowltarget import cli
    from bowltarget import io

    p = mock.write(tmp_path / "m", seed=seed)
    out = cli.build(p["session"], p["labels"], measures=p["measures"], out=tmp_path / "o")
    rep, truth = io.read_json(out["json"]), io.read_json(p["truth"])["deliveries"]
    by_id = {d["delivery_id"]: d for b in rep["blocks"] for d in b.get("judged", [])}
    wrong = [t for t in truth if (by_id[t["delivery_id"]]["zone"], by_id[t["delivery_id"]]["directions"])
             != WANT[t["kind"]]]
    assert len(wrong) <= 2, wrong
