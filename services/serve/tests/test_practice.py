"""Target practice for the serve: the MOCK target session end to end, its exact words, every number in the ledger
with a label, the most reliable target, and no Target practice without zones. Owner: aryan."""

from __future__ import annotations

import json
import re

import pytest

from serve import mock
from serve import practice as pr
from serve import targets as tg
from serve import zone as zn
from serve.cli import main


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """`python -m serve mock --targets --run`: the MOCK target session through every command."""
    out = tmp_path_factory.mktemp("serve_targets")
    assert main(["mock", "--targets", "--out", str(out), "--run"]) == 0
    folder = out / "mock_targets_seed0"
    res = folder / "out"
    return {"folder": folder, "md": (res / "reports.md").read_text(encoding="utf-8"),
            "json": json.loads((res / "reports.json").read_text(encoding="utf-8")),
            "html": (res / "target_practice.html").read_text(encoding="utf-8"),
            "table": json.loads((res / "table.json").read_text(encoding="utf-8"))}


def test_the_constants_are_target_modes():
    from report import practice as rprac
    from targetmode import stats

    assert pr.MIN_PER_GROUP == stats.MIN_PER_GROUP
    assert pr.BEST_MIN == rprac.BEST_MIN


def test_the_mock_session_has_three_blocks_and_writes_its_zones(chain):
    cfg = tg.read(chain["folder"] / "session.yaml")
    assert tg.is_mock(cfg) and list(tg.plan(cfg)) == ["wide", "T", "body"]
    t = chain["table"]
    assert t["label"] == "MOCK" and t["assumed"]["target_zones"] == {k: dict(v) for k, v in mock.TARGET_ZONES.items()}
    # each zone's middle became its target's spot
    assert t["assumed"]["targets_box_m"]["T"] == [0.4, 5.4]


def test_the_report_says_each_block_in_these_words(chain):
    md = chain["md"]
    assert ("Session mock-serve-targets, deuce side. In the zone: the bounce is inside the zone by more than 2.0 sd of "
            "its own landing uncertainty along both axes; too close to call is never counted in.") in md
    assert ("- **Block wide**, target 3.60 m from the centre line, 5.40 m beyond the net (1.00 m short of the service "
            "line) [ASSUMED (MOCK)]: 10 of 40 in the zone [MOCK]. 11 missed the zone: 9 long (deeper than the zone), "
            "1 too wide (towards the sideline), 1 into the net and 1 too far in (towards the centre line). Some missed "
            "two ways at once, so these add up to more than the misses. 1 of the misses still landed in the service "
            "box. 19 too close to call. Your in-zone serves had a smaller toss offset towards your hitting arm: 23 cm "
            "against 48 cm on your misses [MOCK]. The test says this is more than chance in this block: a lead to "
            "try, not a proven cause. [Ghost's coaching text]") in md
    assert ("2 of 20 in the zone [MOCK]. 6 missed the zone: 3 too wide (towards the sideline), 2 into the wrong box "
            "(past the centre line), 1 short (nearer the net than the zone) and 1 long (deeper than the zone).") in md
    assert ("Not enough serves to tell what your in-zone serves did differently: the test needs at least 8 in the zone "
            "and 8 misses; this block had 2 and 6. [Ghost's coaching text]") in md
    assert ("Most reliable: body, 5 of 18, against 10 of 40 for wide. The gap is small enough to be chance with this "
            "many serves (Fisher's exact test, two-sided). [Ghost's coaching text]") in md


def test_every_number_on_the_page_is_in_the_ledger_with_a_label(chain):
    tp = chain["json"]["target_practice"]
    N = tp["numbers"]
    assert pr.check_page(chain["html"], N) == []
    assert pr.check_page(chain["html"].replace("</main>", "<p>42 serves</p></main>"), N)
    for key, n in N.items():
        assert n["label"] in ("MOCK", "ASSUMED", "ASSUMED (MOCK)", "COUNT"), key
        if n["label"] == "COUNT" and "of_label" in n:
            assert n["of_label"] == "MOCK", key
    assert {N[f"tp.{i}.x"]["label"] for i in (1, 2, 3)} == {"ASSUMED (MOCK)"}
    # the counts add up: in, missed and too close to call are the judged serves
    for i in (1, 2, 3):
        p = f"tp.{i}"
        assert N[p + ".in"]["value"] + N[p + ".miss"]["value"] + N[p + ".unsure"]["value"] == N[p + ".of"]["value"]


def test_the_page_is_labelled_mock_and_draws_in_the_colour_rule(chain):
    page = chain["html"]
    assert "[ MOCK ]</strong> Made-up demo data" in page and page.count("Ghost&#x27;s coaching text") >= 4
    assert pr.GHOST in page and pr.YOU in page and 'fill="none"' in page  # zones cyan, dots orange, hollow unsure
    assert not re.search(r"(?i)<(script|link|img)\b", page)
    # page 2 names a gap that was tested and is not clear as that, and one the test never ran on as untested
    text = re.sub(r"<[^>]+>", "", page)
    assert "Largest gap, tested and not clear: peak arm speed (watch)" in text
    assert "Untested gap: shock at contact (watch)" in text


def test_most_reliable_uses_fishers_exact_test():
    from report.ledger import Ledger

    def block(name, n_in, judged, area=1.5):
        z = tg.Zone(name, "deuce", 1.0, 5.0) if area == 1.5 else tg.Zone(name, "deuce", 1.0, 5.0, 0.3, 0.5)
        return {"key": f"tp.{name}", "block": name, "ok": True, "zone": z,
                "tally": {"in": n_in, "judged": judged}}

    clear = pr.best(Ledger(mock=True), "tp", [block("wide", 18, 20), block("T", 2, 20)])
    assert clear["top_name"] == "wide" and clear["beats_chance"] and clear["p_fisher"] < 0.001
    close = pr.best(Ledger(mock=True), "tp", [block("body", 5, 18), block("wide", 10, 40, area=0.3)])
    assert close["top_name"] == "body" and not close["beats_chance"] and close["zones_differ"]
    L = Ledger(mock=True)
    few = pr.best(L, "tp", [block("wide", 3, 4), block("T", 1, 20)])
    assert "fewer than two blocks" in few["why"] and L.get("tp.best_min")["value"] == pr.BEST_MIN
    assert pr.best(Ledger(mock=True), "tp", [block("wide", 3, 20)]) == {"why": "one block"}


def test_no_zones_no_target_practice(small, tmp_path):
    assert pr.build([small["table"]]) is None
    path = tmp_path / "table.json"
    path.write_text(json.dumps(small["table"]), encoding="utf-8")
    assert main(["report", "--table", str(path), "--out", str(tmp_path), "--n-boot", "50"]) == 0
    assert not list(tmp_path.glob("target_practice*.html"))
    assert "Target practice" not in (tmp_path / "reports.md").read_text(encoding="utf-8")


def test_a_box_drawing_shows_unsure_hollow_and_net_serves_not_at_all():
    z = tg.Zone("wide", "deuce", 3.6, 5.4)
    b = {"zone": z, "points": [(3.6, 5.4, zn.IN), (3.6, 6.1, zn.UNSURE), (4.6, 5.4, zn.MISS)]}
    svg = pr.box_svg(b, "deuce")
    assert svg.count("<circle") == 3 and svg.count('fill="none" stroke="#FF8A3D"') == 1
    assert f'stroke="{pr.GHOST}"' in svg and "deuce" in svg
