"""The drill cards: every card loads and passes lint, and lint catches what it must. Owner: aryan."""

from __future__ import annotations

import copy
import json

import pytest

from combine import drills as dr
from combine import guards


def _card(sport: str) -> dict:
    return json.loads((dr.CARDS / f"{sport}.json").read_text(encoding="utf-8"))


def test_every_card_loads_clean_and_every_sport_has_a_drill(drills):
    assert set(guards.SPORTS) == {d.sport for d in drills.values()}
    for f in dr.CARDS.glob("*.json"):
        assert dr.lint(json.loads(f.read_text(encoding="utf-8"))) == [], f.name
    for d in drills.values():
        assert sum(m.main for m in d.measures) == 1
        assert d.max_reps_per_day >= d.reps >= 5


def test_ready_drills_are_exactly_the_ones_a_reader_makes(drills):
    assert {k for k, d in drills.items() if d.status == "ready"} == {"squash.drive_box", "tennis.serve_box",
                                                                      "cricket.bowling_spell"}


def test_no_cricket_drill_carries_an_elbow_measure(drills):
    for d in drills.values():
        if d.sport == "cricket":
            assert not any("elbow" in m.id.lower() or "elbow" in m.name.lower() for m in d.measures)


@pytest.mark.parametrize("break_it,expect", [
    (lambda d: d["measures"][0].pop("main"), "exactly one measure must be main"),
    (lambda d: d["measures"][0].update(kind="mean"), "kind must be one of"),
    (lambda d: d["measures"][0].update(kit=["phone", "radar"]) or d.update(kit=["phone"]), "kit must list items"),
    (lambda d: d.update(reps=3), "reps must be a whole number"),
    (lambda d: d.update(max_reps_per_day=5), "max_reps_per_day"),
    (lambda d: d.update(status="soon"), "status must be one of"),
    (lambda d: d.update(what="Swing harder every time."), "may never be shown"),
    (lambda d: d["measures"][0].update(mock={"mean": 1}), "mock must give exactly"),
    (lambda d: d.update(colour="red"), "unknown field"),
])
def test_lint_catches_a_broken_card(break_it, expect):
    card = _card("squash")
    break_it(card["drills"][0])
    assert any(expect in p for p in dr.lint(card)), dr.lint(card)


def test_lint_refuses_an_elbow_measure_for_cricket():
    card = _card("cricket")
    m = copy.deepcopy(card["drills"][0]["measures"][1])
    m.update(id="elbow_at_release_deg", name="Arm angle", main=False)
    card["drills"][0]["measures"].append(m)
    assert any("may never carry the measure" in p for p in dr.lint(card))


def test_load_refuses_a_bad_card_and_an_unknown_drill(tmp_path, drills):
    card = _card("tennis")
    card["drills"][0]["what"] = "Add more layback."
    (tmp_path / "tennis.json").write_text(json.dumps(card))
    with pytest.raises(dr.DrillError, match="may never be shown"):
        dr.load(tmp_path)
    with pytest.raises(dr.DrillError, match="no drill"):
        dr.get("tennis.lob", drills)
