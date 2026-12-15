"""The search: what it returns passes, it is ranked, it says what to do and what each one gives up. Owner: aryan."""

from __future__ import annotations

import pytest

from placement import court, search
from placement.evaluate import evaluate


@pytest.fixture(scope="module")
def plan():
    return search.plan(search.small_grid(), 4)


def test_the_search_returns_placements_that_pass(plan):
    assert plan["report_only"] and plan["n_passing"] >= 1 and len(plan["top"]) == 4
    for rep in plan["top"]:
        assert rep["passes_all"] and rep["margin_px"] >= 0.0
        p = rep["placement"]
        again = evaluate(search.placement_of({"lens": p["lens"], "hfov_deg": p["hfov_deg"], "x": p["x"], "z": p["z"],
                                              "height_m": p["height_m"], "yaw_deg": p["yaw_deg"],
                                              "pitch_deg": p["pitch_deg"]}, search.small_grid()))
        assert again["passes_all"] and again["margin_px"] == rep["margin_px"]
        assert rep["wall"]["solvable"] and rep["floor"]["solvable"] and rep["zone"]["all_in_view"]
        assert rep["body"]["all_in_view"]


def test_ranked_diverse_and_in_plain_words(plan):
    reps = plan["top"]
    groups = [(r["placement"]["lens"], r["placement"]["where"]) for r in reps]
    n_groups = len(set(groups))
    head = [search.rank_key({"ball_px": r["ball"]["px_at_target"], "score": r["score"], "margin_px": r["margin_px"],
                             "z": r["placement"]["z"]}) for r in reps[:n_groups]]
    assert [h[:2] for h in head] == sorted(h[:2] for h in head)
    assert len(set(groups[:n_groups])) == n_groups  # the best of each lens and place first
    for r in reps:
        text = r["instructions"]
        assert text.startswith("Tripod ") and "m high" in text and f"lens {r['placement']['lens']}" in text
        assert "from the right side wall" in text and ("aim at" in text)
        assert isinstance(r["gives_up"], list)
    nothing_on_court = all(r["placement"]["where"] != "on court" for r in reps)
    assert nothing_on_court  # from on court the floor 9 m out cannot be seen wall to wall


def test_score_and_grid_guards():
    assert search.score(5.0, 100.0) == pytest.approx(6.0)
    assert search.score(5.0, 900.0) == pytest.approx(6.0)  # margin capped at 100 px
    assert search.score(5.0, -50.0, 0.2) == pytest.approx(4.0)
    assert search.rank_key({"ball_px": 3.9, "score": 9.0, "margin_px": 0.0, "z": 10.0}) > search.rank_key(
        {"ball_px": 4.1, "score": 5.0, "margin_px": 0.0, "z": 10.0})  # a usable ball first
    with pytest.raises(ValueError, match="tripod heights"):
        search.run(search.small_grid(heights=(3.0,)))
    with pytest.raises(ValueError, match="unknown lens"):
        search.run(search.small_grid(lenses=("8x",)))
    g = search.small_grid(max_behind_m=1.0)
    assert max(g.zs()) <= court.L + 1.0
