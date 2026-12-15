"""Consent: the copy of the report's ghost-consent-v1 still matches it, and the board and card gates hold.
Owner: aryan."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from combine import board as bd
from combine import consent as cs
from combine.tests.conftest import make_run

REPORT = Path(__file__).resolve().parents[2] / "report" / "consent.py"


def _report_constants() -> dict[str, object]:
    out = {}
    for node in ast.parse(REPORT.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def test_the_copy_matches_the_report_consent_record():
    r = _report_constants()
    assert r["SCHEMA"] == cs.SCHEMA and r["KEYS"] == cs.KEYS and r["DEFAULT_OWNER"] == cs.DEFAULT_OWNER
    assert list(r["TIERS"]) == list(cs.TIERS)  # same boxes, same order
    assert r["REQUIRED_TIER"] == cs.CARD_TIER and cs.BOARD_TIER in r["TIERS"]


def _rec(player: str = "P07", tiers=("report",), day: str = "2026-12-20", **kw):
    return {"schema": cs.SCHEMA, "player": player, "date": day, "tiers": list(tiers), "taken_by": "aryan",
            "kit_version": "v1", **kw}


@pytest.mark.parametrize("bad, msg", [({"name": "Sam"}, "never a name"), ({"player": "Sam"}, "a code such as"),
                                      ({"date": "20 Dec"}, "YYYY-MM-DD"), ({"tiers": ["fame"]}, "unknown tier"),
                                      ({"taken_by": " "}, "who took"), ({"schema": "v0"}, "schema")])
def test_records_that_do_not_hold(bad, msg):
    with pytest.raises(cs.ConsentError, match=msg):
        cs.validate({**_rec(), **bad}, "x")


def test_the_latest_record_wins_and_the_gates(tmp_path, drills):
    (tmp_path / "a.json").write_text(json.dumps(_rec(tiers=("report", "show_others"), day="2026-12-01")))
    (tmp_path / "b.json").write_text(json.dumps(_rec(tiers=("report",), day="2026-12-10")))  # took show_others away
    recs = cs.read_folder(tmp_path)
    assert recs["P07"]["date"] == "2026-12-10"
    assert cs.allows("P07", cs.BOARD_TIER, recs, set()) == (False, "P07's consent record does not tick show_others")
    assert cs.allows("P07", cs.CARD_TIER, recs, set())[0] and cs.allows("P00", "research", {}, {"P00"})[0]
    d = drills["squash.drive_box"]
    runs = [make_run(d, "P07"), make_run(d, "P08")]
    b = bd.build(runs, drills, recs, owners=set(), drill_ids=[d.id])
    assert b["drills"][0]["groups"] == [] and {x["player"] for x in b["not_shown"]} == {"P07", "P08"}
    bd.card("P07", runs, drills, b, recs, set())
    with pytest.raises(cs.ConsentError, match="no consent record for P08"):
        bd.card("P08", runs, drills, b, recs, set())
    with pytest.raises(cs.ConsentError, match="not a folder"):
        cs.read_folder(tmp_path / "nope")
