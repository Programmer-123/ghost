"""The scout board: consent, fairness, repeatability gates, tiers that never overclaim, and coachability that
never ranks. All on MOCK players (sim.py). Owner: aryan."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from combine import board as bd
from combine import consent as cs
from combine import sim
from combine.tests.conftest import make_run


def _show(codes):
    return sim.consent_records(sorted(codes), without=0)


def _group(b, drill_id, i=0):
    return next(d for d in b["drills"] if d["id"] == drill_id)["groups"][i]


def _m(group, mid):
    return next(m for m in group["measures"] if m["id"] == mid)


@pytest.fixture(scope="module")
def serve_world():
    from combine import drills as dr
    return sim.make(dr.load()["tennis.serve_box"], players=40, retest=30, learn=20, seed=5)


def test_measured_and_mock_never_share_a_board(drills):
    d = drills["golf.seven_iron_start"]
    runs = [make_run(d, "P01"), make_run(d, "P02", label="MEASURED")]
    with pytest.raises(bd.BoardError, match="can't share a board"):
        bd.build(runs, drills, _show(["P01", "P02"]))


def test_consent_decides_who_is_shown_and_the_owner_needs_none(drills):
    d = drills["golf.seven_iron_start"]
    runs = [make_run(d, p) for p in ("P00", "P01", "P02", "P03")]
    recs = {**_show(["P01"]), **sim.consent_records(["P02"], without=1)}
    b = bd.build(runs, drills, recs, drill_ids=[d.id])
    assert {p["player"] for p in _group(b, d.id)["players"]} == {"P00", "P01"}
    why = {x["player"]: x["why"] for x in b["not_shown"]}
    assert "does not tick show_others" in why["P02"] and "no consent record" in why["P03"]
    with pytest.raises(cs.ConsentError):
        bd.card("P03", runs, drills, b, recs)


def test_split_by_keeps_feeds_apart(drills):
    d = drills["cricket.batting_feed"]
    a = make_run(d, "P01")
    b_ = make_run(d, "P02")
    b_["capture"]["conditions"]["feed"] = "machine"
    b = bd.build([a, b_], drills, _show(["P01", "P02"]), drill_ids=[d.id])
    groups = next(x for x in b["drills"] if x["id"] == d.id)["groups"]
    assert len(groups) == 2 and all(len(g["players"]) == 1 for g in groups)


def test_every_counted_run_is_pooled_not_the_best(drills):
    d = drills["golf.seven_iron_start"]
    good, bad = make_run(d, "P01", 1, value=1.0), make_run(d, "P01", 2, value=9.0)
    b = bd.build([good, bad], drills, {}, owners={"P01"}, drill_ids=[d.id])
    cell = _group(b, d.id)["players"][0]["measures"]["start_line_deg"]
    assert cell["n"] == 2 * d.reps and 1.0 < cell["value"] < 9.0


def test_repeated_run_numbers_and_the_day_cap_across_runs(drills):
    d = drills["baseball.pitch_zone"]
    runs = [make_run(d, "P01", 1), make_run(d, "P01", 1), make_run(d, "P01", 2), make_run(d, "P01", 3)]
    b = bd.build(runs, drills, {}, owners={"P01"}, drill_ids=[d.id])
    out = {(x["run"], r) for x in b["left_out"] for r in x["reasons"]}
    assert any(n == 1 and "is given twice" in r for n, r in out)  # the copy doesn't count toward the cap
    assert any(n == 3 and "over the combine's day cap" in r for n, r in out)  # 3 x 20 pitches in a day, cap 40
    assert _group(b, d.id)["players"][0]["runs"] == [1, 2]


def test_run_number_gaps_are_flagged(drills):
    d = drills["golf.seven_iron_start"]
    b = bd.build([make_run(d, "P01", 1), make_run(d, "P01", 3)], drills, {}, owners={"P01"}, drill_ids=[d.id])
    assert any("gaps" in n for n in _group(b, d.id)["players"][0]["notes"])


def test_untested_measures_never_rank_unless_asked_and_the_board_says_so(drills):
    d = drills["tennis.serve_box"]
    w = sim.make(d, players=12, retest=5, seed=1)
    b = bd.build(w.runs, drills, _show(w.truth), drill_ids=[d.id])
    m = _m(_group(b, d.id), "in_rate")
    assert m["reliability"]["status"] == bd.UNTESTED and not m["ranked"] and "5 of 20" in m["why_not_ranked"]
    b2 = bd.build(w.runs, drills, _show(w.truth), drill_ids=[d.id], allow_untested=True)
    assert _m(_group(b2, d.id), "in_rate")["ranked"]
    assert any("UNTESTED" in h for h in b2["honesty"])


def test_a_noisy_drill_is_not_repeatable_and_a_steady_one_is_scout_grade(drills):
    d = drills["boxing.shadow_jab_cross"]
    steady = sim.make(d, players=40, retest=40, seed=2)
    noisy = sim.make(d, players=40, retest=40, seed=2, rep_noise=8.0)
    b1 = bd.build(steady.runs, drills, _show(steady.truth), drill_ids=[d.id])
    b2 = bd.build(noisy.runs, drills, _show(noisy.truth), drill_ids=[d.id])
    assert _m(_group(b1, d.id), "jab_return_s")["reliability"]["status"] == bd.SCOUT
    m2 = _m(_group(b2, d.id), "jab_return_s")
    assert m2["reliability"]["status"] == bd.NOT_REPEATABLE and not m2["ranked"]
    assert m2["reliability"]["reps_for_scout_grade"] > d.reps
    # a not-repeatable measure never ranks, even when untested ones may
    b3 = bd.build(noisy.runs, drills, _show(noisy.truth), drill_ids=[d.id], allow_untested=True)
    assert not _m(_group(b3, d.id), "jab_return_s")["ranked"]


def test_typed_in_numbers_rank_only_when_asked(serve_world, drills):
    w = serve_world
    b = bd.build(w.runs, drills, _show(w.truth), drill_ids=["tennis.serve_box"])
    m = _m(_group(b, "tennis.serve_box"), "radar_top3_mps")
    assert m["entered"] and not m["ranked"] and "typed in" in m["why_not_ranked"]
    b2 = bd.build(w.runs, drills, _show(w.truth), drill_ids=["tennis.serve_box"], include_entered=True)
    assert _m(_group(b2, "tennis.serve_box"), "radar_top3_mps")["ranked"]


def test_percentiles_only_with_a_big_enough_pool(drills):
    d = drills["boxing.shadow_jab_cross"]
    small = sim.make(d, players=25, retest=25, seed=3)
    b = bd.build(small.runs, drills, _show(small.truth), drill_ids=[d.id])
    m = _m(_group(b, d.id), "jab_return_s")
    assert m["ranked"] and not m["percentiles"] and m["percentiles_need"] == bd.MIN_POOL - 25
    assert all("percentile" not in p["measures"]["jab_return_s"] for p in _group(b, d.id)["players"])
    big = sim.make(d, players=40, retest=30, seed=3)
    b2 = bd.build(big.runs, drills, _show(big.truth), drill_ids=[d.id])
    assert all("percentile" in p["measures"]["jab_return_s"] for p in _group(b2, d.id)["players"])


def test_tiers_rarely_put_a_truly_worse_player_above_a_better_one(drills):
    """Across seeds, of the pairs the board puts in different tiers, the truly worse player sits in the higher
    tier at most 5% of the time (the truth is the MOCK world's own level)."""
    d = drills["boxing.shadow_jab_cross"]
    wrong = total = 0
    for seed in range(4):
        w = sim.make(d, players=40, retest=30, seed=10 + seed)
        b = bd.build(w.runs, drills, _show(w.truth), drill_ids=[d.id])
        rows = _group(b, d.id)["players"]
        tiered = [(r["player"], r["measures"]["jab_return_s"]["tier"]) for r in rows
                  if "tier" in r["measures"]["jab_return_s"]]
        for (p, tp), (q, tq) in itertools.combinations(tiered, 2):
            if tp == tq:
                continue
            total += 1
            upper, lower = (p, q) if tp < tq else (q, p)
            wrong += w.truth[upper]["jab_return_s"] < w.truth[lower]["jab_return_s"]
    assert total > 200 and wrong / total <= 0.05, (wrong, total)


def test_coachability_tracks_true_learning_and_never_changes_the_ranking(serve_world, drills):
    w = serve_world
    b = bd.build(w.runs, drills, _show(w.truth), drill_ids=["tennis.serve_box"])
    rows = _group(b, "tennis.serve_box")["players"]
    pairs = [(r["coachability"]["change"], w.learning[r["player"]]) for r in rows
             if r["coachability"] and "change" in r["coachability"]]
    assert len(pairs) >= 15
    assert np.corrcoef(np.array(pairs).T)[0, 1] > 0.3
    assert all(r["coachability"]["label"] == bd.EXPERIMENTAL for r in rows if r["coachability"])
    # the reps after the cue are not in the board's scores: drop them and nothing ranked moves
    stripped = []
    for r in w.runs:
        r2 = {**r, "reps": [x for x in r["reps"] if x["block"] != "after"], "cue": None}
        stripped.append(r2)
    b2 = bd.build(stripped, drills, _show(w.truth), drill_ids=["tennis.serve_box"])
    cells = {r["player"]: r["measures"] for r in rows}
    for r in _group(b2, "tennis.serve_box")["players"]:
        assert r["measures"]["in_rate"]["value"] == cells[r["player"]]["in_rate"]["value"]


def test_a_card_places_the_player_without_adding_them(serve_world, drills):
    w = serve_world
    recs = {**_show([p for p in w.truth if p != "P001"]), **sim.consent_records(["P001"], without=1)}
    b = bd.build(w.runs, drills, recs, drill_ids=["tennis.serve_box"])
    assert "P001" not in {r["player"] for r in _group(b, "tennis.serve_box")["players"]}
    c = bd.card("P001", w.runs, drills, b, recs)
    cell = c["drills"][0]["measures"]["in_rate"]
    assert c["label"] == "MOCK" and cell["ranked_on_board"] and "tier" in cell and "percentile" in cell


def test_a_high_icc_with_a_wide_interval_does_not_rank_yet(drills):
    m = drills["squash.drive_box"].main
    rel = {"status": bd.NOT_REPEATABLE, "icc": 0.8, "icc_lo": 0.41, "players_retested": 20}
    assert "interval reaches down to 0.41" in bd._why_not(rel, m, False, False)
    assert "needs 0.75" in bd._why_not({**rel, "icc": 0.7}, m, False, False)
    assert bd.ICC_FLOOR == 0.5
