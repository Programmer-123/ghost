"""The what-if slider (model/whatif.py): its numbers are the finder's own for that fix and size, a size outside
the player's own range is refused, a blind or trial table is refused, and the finder's own results, the
trial log and the coach's pick are left as they were. MOCK and made-up tables in temporary folders only."""

from __future__ import annotations

import dataclasses
import json
import shutil
import statistics
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from coach import rules_fix, trial_log
from coach.baseline import for_table, noise_for
from coach.hits import REPO_ROOT, HitTableError, load_mock
from coach.rules_fix import FIX_COLUMNS, RULES_BASIS
from coach.tools import CoachTools, ToolContext
from measure.hit_files import swing_path
from model import agent, store, synthetic, whatif, whatif_api
from model import fix as fixes
from model.data import dataset
from model.evaluate import evaluate, lobo
from physics.ghost import FIXES

SWING = REPO_ROOT / "public" / "swings" / "swing_fh_over_rotation.json"
EXPLORABLE_ON_RULES = {"turn_shoulders_more", "turn_shoulders_less", "firm_wrist", "contact_forward", "contact_back",
                       "close_face", "open_face"}


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GHOST_BLIND", raising=False)
    whatif.clear_cache()
    yield
    whatif.clear_cache()


@pytest.fixture()
def mock():
    return load_mock()


def last_block(table):
    return [r for r in table.rows if r["block"] == table.rows[-1]["block"]]


def plain(x):
    """A finder's answer as plain JSON text, so two runs can be compared whole."""
    return json.dumps(x, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else repr(o))


# ---- RULES, on the MOCK table --------------------------------------------------------------------------------

def test_on_the_mock_table_the_slider_says_mock_predicted_and_rules(mock, tmp_path: Path) -> None:
    s = whatif.setup(mock, baselines_dir=tmp_path)
    assert s.finder is None and s.basis == RULES_BASIS == agent.fix_finder_basis(mock)
    assert [r["hit_id"] for r in s.rows] == [r["hit_id"] for r in last_block(mock)] and s.block == "retest"
    out = whatif.explore(s, "contact_back", share=0.5)
    assert out["mock"] is True and out["warning"].startswith("MOCK data")
    assert out["label"] == "PREDICTED" and out["basis"] == "RULES, not learned" and out["learned"] is False
    assert out["measured"]["label"] == "MOCK" and out["predicted"]["label"] == "PREDICTED"
    assert out["change"]["column"] == "hand_vs_front_foot_m" and out["change"]["unit"] == "m"
    assert out["change"]["delta"] == pytest.approx(-0.5 * out["change"]["room"]) and out["change"]["share"] == 0.5
    assert out["model"].startswith("ASSUMED")
    json.dumps(out, allow_nan=False)  # plain JSON, no NaN


def test_the_sliders_numbers_are_the_rules_finders_for_that_fix_and_size(mock, tmp_path: Path) -> None:
    rows, b = last_block(mock), for_table(mock)
    found = rules_fix.smallest_fix(mock, rows, baseline=b, noise=noise_for(b))
    s = whatif.setup(mock, baselines_dir=tmp_path)
    checked = 0
    for c in found["candidates"]:
        if not c["gain"]:
            continue
        out = whatif.explore(s, c["fix"], size=c["size"])
        g = out["gain_cm"]
        assert (g["low"], g["middle"], g["high"], g["hits"]) == (c["gain"]["low"], c["gain"]["mid"], c["gain"]["high"],
                                                                c["gain"]["hits"])
        assert out["retest"]["detectable_cm"] == c["detectable_cm"] and out["retest"]["beats_noise"] == c["beats_noise"]
        assert out["change"]["own_range"] == list(c["own_range"]) and out["model"] == c["basis"]
        # the multi-hit prediction log_prediction would write down for this change
        pred = rules_fix.predict_change(mock, rows, rules_fix.change_for(c["fix"], c["size"]), baseline=b,
                                        noise=noise_for(b))
        assert out["measured"]["miss_cm"] == 100.0 * pred["miss_now_m"]
        assert out["predicted"]["miss_cm"] == 100.0 * pred["miss_after_m"]
        assert out["change"]["now"] == pred["column_now"]
        checked += 1
    assert checked >= 2


def test_one_hit_is_the_simulate_tools_prediction(mock, tmp_path: Path) -> None:
    row = last_block(mock)[0]
    s = whatif.setup(mock, hit_ids=[row["hit_id"]], baselines_dir=tmp_path)
    assert s.block is None
    out = whatif.explore(s, "turn_shoulders_more", size=2.0)
    p = rules_fix.hit_prediction(mock, row, rules_fix.change_for("turn_shoulders_more", 2.0))
    fh = mock.geometry.forehand_x
    assert out["measured"]["wall_x_m"] == row["wall_x_m"] and out["measured"]["wall_y_m"] == row["wall_y_m"]
    assert out["predicted"]["wall_x_m"] == pytest.approx(fh(p["mid_k"]["wall"][0]), abs=1e-12)
    assert out["predicted"]["wall_y_m"] == pytest.approx(p["mid_k"]["wall"][1], abs=1e-12)
    xs = sorted(fh(p[k]["wall"][0]) for k in ("low_k", "high_k"))
    rx = out["predicted"]["range"]["wall_x_m"]
    assert (rx["p10"], rx["p90"]) == pytest.approx(tuple(xs), abs=1e-12) and rx["p50"] == pytest.approx(out["predicted"]["wall_x_m"])
    assert out["gain_cm"]["middle"] == p["mid_k"]["gain_cm"]
    tool = CoachTools(ToolContext.for_table(mock, trials_dir=tmp_path / "t", players_dir=tmp_path / "p"))
    shown = tool.simulate(row["hit_id"], "turn_shoulders_more", 2.0)
    assert shown["ball_after"]["wall_x_m"]["value"] == round(out["predicted"]["wall_x_m"], 2)
    assert shown["ball_after"]["wall_x_m"]["range"] == [round(rx["p10"], 2), round(rx["p90"], 2)]
    assert shown["gain"]["middle"]["value"] == round(out["gain_cm"]["middle"])


def test_the_range_is_ordered_and_holds_the_point_and_the_point_moves_with_the_size(mock, tmp_path: Path) -> None:
    s = whatif.setup(mock, baselines_dir=tmp_path)
    moved = []
    for share in (0.25, 0.5, 1.0):
        out = whatif.explore(s, "turn_shoulders_more", share=share)
        for axis in ("wall_x_m", "wall_y_m"):
            r = out["predicted"]["range"][axis]
            assert r["p10"] <= r["p50"] <= r["p90"]
            assert r["p10"] - 1e-9 <= out["predicted"][axis] <= r["p90"] + 1e-9
        moved.append(out["measured"]["wall_x_m"] - out["predicted"]["wall_x_m"])
        assert out["measured"] == whatif.explore(s, "turn_shoulders_more", share=0.25)["measured"]  # never moves
    assert 0 < moved[0] < moved[1] < moved[2]  # more turn, further towards the forehand wall


def test_a_share_is_a_share_of_the_finders_own_room(mock, tmp_path: Path) -> None:
    rows, b = last_block(mock), for_table(mock)
    s = whatif.setup(mock, baselines_dir=tmp_path)
    for fix in sorted(EXPLORABLE_ON_RULES):
        column, sign = FIX_COLUMNS[fix]
        room, _, own = rules_fix.capped_size(mock, rows, column, sign, 1e9, fix, b)
        lim = whatif.limits(s, fix)
        assert lim["available"] and lim["room"] == room and lim["own_range"] == list(own)
        out = whatif.explore(s, fix, share=1.0)
        assert out["change"]["size"] == room
        assert out["change"]["after"] == pytest.approx(own[1] if sign > 0 else own[0])  # the edge, never past it


@pytest.mark.parametrize("kwargs", [{"size": 1e6}, {"share": 1.01}, {"share": 0.0}, {"share": -0.2}, {"size": 0.0},
                                    {"size": -1.0}, {"share": float("nan")}, {}, {"share": 0.5, "size": 1.0}])
def test_a_size_outside_the_own_range_is_refused_never_extrapolated(mock, tmp_path: Path, kwargs: dict,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    s = whatif.setup(mock, baselines_dir=tmp_path)
    monkeypatch.setattr(rules_fix, "judge", lambda *a, **k: pytest.fail("a refused size must not be predicted"))
    with pytest.raises(whatif.WhatIfRefused) as refused:
        whatif.explore(s, "contact_back", **kwargs)
    assert refused.value.kind == "range"


def test_the_refusal_says_how_much_room_is_left(mock, tmp_path: Path) -> None:
    s = whatif.setup(mock, baselines_dir=tmp_path)
    room = whatif.limits(s, "close_face")["room"]
    whatif.explore(s, "close_face", size=room)  # the edge itself is allowed
    with pytest.raises(whatif.WhatIfRefused, match=r"outside the player's own range: at most 5\.13 deg is left before "
                                                    r"forearm_roll_deg leaves .* nothing is extrapolated"):
        whatif.explore(s, "close_face", size=room + 0.01)


def test_a_fix_the_rules_cannot_predict_says_why(mock, tmp_path: Path) -> None:
    s = whatif.setup(mock, baselines_dir=tmp_path)
    opts = whatif.options(s)
    by_fix = {f["fix"]: f for f in opts["fixes"]}
    assert list(by_fix) == list(FIXES) and {f for f, v in by_fix.items() if v["available"]} == EXPLORABLE_ON_RULES
    assert "no ball model for elbow_deg" in by_fix["bend_elbow"]["why"]
    assert "changes nothing the hit table measures" in by_fix["hold_wrist_cock"]["why"]
    assert opts["blocks"] == [{"block": "normal", "hits": 8}, {"block": "late", "hits": 8}, {"block": "retest", "hits": 8}]
    assert opts["basis"] == RULES_BASIS and opts["mock"] is True and opts["block"] == "retest"
    with pytest.raises(whatif.WhatIfRefused, match="no ball model") as refused:
        whatif.explore(s, "bend_elbow", share=0.5)
    assert refused.value.kind == "fix"
    with pytest.raises(whatif.WhatIfRefused, match="unknown fix"):
        whatif.explore(s, "swing_harder", share=0.5)


def test_no_own_range_means_no_slider(mock, tmp_path: Path) -> None:
    few = dataclasses.replace(mock, rows=mock.rows[:6], mock=False, source="made up in a test")
    s = whatif.setup(few, baselines_dir=tmp_path)  # no saved baseline, and fewer than 10 clean hits today
    assert s.baseline is None
    lim = whatif.limits(s, "contact_back")
    assert lim["available"] is False and "no own range for hand_vs_front_foot_m" in lim["why"]
    with pytest.raises(whatif.WhatIfRefused, match="no own range"):
        whatif.explore(s, "contact_back", size=0.01)


def test_the_hits_are_the_last_block_a_named_block_or_the_ids_given(mock, tmp_path: Path) -> None:
    late = whatif.setup(mock, block="late", baselines_dir=tmp_path)
    assert {r["block"] for r in late.rows} == {"late"} and late.block == "late"
    ids = [mock.rows[0]["hit_id"], mock.rows[9]["hit_id"], mock.rows[0]["hit_id"]]
    assert [r["hit_id"] for r in whatif.setup(mock, hit_ids=ids, baselines_dir=tmp_path).rows] == ids[:2]
    for kwargs, words in (({"block": "T99"}, "no block 'T99'"), ({"hit_ids": ["nope"]}, "no hit 'nope'"),
                          ({"hit_ids": [f"h{i}" for i in range(31)]}, "at most 30 hits")):
        with pytest.raises(whatif.WhatIfRefused, match=words) as refused:
            whatif.setup(mock, baselines_dir=tmp_path, **kwargs)
        assert refused.value.kind == "hits"
    cross = dataclasses.replace(mock, rows=[{**r, "wall_x_m": 4.5} for r in mock.rows])
    with pytest.raises(whatif.WhatIfRefused, match="not straight drives"):
        whatif.setup(cross, baselines_dir=tmp_path)


# ---- blind and trial tables ------------------------------------------------------------------------------------

def test_a_blind_or_trial_table_is_refused_before_anything_is_read(mock, tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(whatif, "baseline_for_table", lambda *a, **k: pytest.fail("a blind table must not be read"))
    monkeypatch.setattr(whatif, "learned_finder", lambda *a, **k: pytest.fail("a blind table must not be read"))
    by_name = dataclasses.replace(mock, session="2026-12-09-trial")
    by_block = dataclasses.replace(mock, rows=[{**r, "block": "T01"} for r in mock.rows])
    for table in (by_name, by_block, dataclasses.replace(mock, session="2026-12-09-trial2-pm")):
        with pytest.raises(whatif.WhatIfRefused, match="is being run blind .*so the what-if slider is off") as refused:
            whatif.setup(table, baselines_dir=tmp_path)
        assert refused.value.kind == "blind"
    assert whatif.blind_reason(mock) is None
    monkeypatch.setenv("GHOST_BLIND", "1")
    with pytest.raises(whatif.WhatIfRefused) as refused:
        whatif.setup(mock, baselines_dir=tmp_path)
    assert refused.value.kind == "blind"


def test_a_table_that_turns_blind_is_refused_even_with_a_set_up_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mock = load_mock()
    first = whatif.setup(mock, baselines_dir=tmp_path)
    assert whatif.setup(load_mock(), baselines_dir=tmp_path) is first  # kept between slider moves
    monkeypatch.setenv("GHOST_BLIND", "1")
    with pytest.raises(whatif.WhatIfRefused):
        whatif.setup(load_mock(), baselines_dir=tmp_path)


# ---- the finder, the coach's pick and the trial log are left alone --------------------------------------------

def test_the_finders_own_results_and_the_trial_log_are_unchanged(mock, tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    rows, b = last_block(mock), for_table(mock)
    ids = [r["hit_id"] for r in rows]

    def tools() -> CoachTools:
        return CoachTools(ToolContext.for_table(load_mock(), trials_dir=tmp_path / "trials",
                                                players_dir=tmp_path / "players", baselines_dir=tmp_path / "baselines"))

    before = plain(rules_fix.smallest_fix(mock, rows, baseline=b, noise=noise_for(b)))
    tool_before = plain(tools().find_smallest_fix(ids))
    table_before = plain(mock.rows)

    monkeypatch.setattr(trial_log, "append", lambda *a, **k: pytest.fail("the slider must never write the trial log"))
    s = whatif.setup(mock, baselines_dir=tmp_path / "baselines")
    whatif.options(s)
    for fix in sorted(EXPLORABLE_ON_RULES):
        for share in (0.2, 0.6, 1.0):
            whatif.explore(s, fix, share=share)
    monkeypatch.undo()

    assert plain(mock.rows) == table_before
    assert plain(rules_fix.smallest_fix(mock, rows, baseline=b, noise=noise_for(b))) == before
    assert plain(tools().find_smallest_fix(ids)) == tool_before  # the coach's candidates and its pick
    assert not (tmp_path / "trials").exists() and not (tmp_path / "players").exists()  # nothing was written
    assert not (tmp_path / "baselines").exists()


def test_a_slider_position_already_asked_is_not_computed_again(mock, tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    real = rules_fix.judge
    monkeypatch.setattr(rules_fix, "judge", lambda *a, **k: calls.append(1) or real(*a, **k))
    first = whatif.explore(whatif.setup(mock, baselines_dir=tmp_path), "open_face", share=0.4)
    again = whatif.explore(whatif.setup(load_mock(), baselines_dir=tmp_path), "open_face", share=0.4)
    assert again == first and len(calls) == 1
    again["predicted"]["wall_x_m"] = -1.0  # a caller's copy: the kept answer is not touched
    assert whatif.explore(whatif.setup(mock, baselines_dir=tmp_path), "open_face", share=0.4) == first
    whatif.explore(whatif.setup(mock, baselines_dir=tmp_path), "open_face", share=0.45)
    assert len(calls) == 2


# ---- learned: a real-looking table with a stored model that passes the gate ------------------------------------

@pytest.fixture()
def models_dir(passing_model, tmp_path: Path) -> Path:
    store.save(passing_model, tmp_path / "models")
    return tmp_path / "models"


def closed(table):
    return [r for r in table.rows if r["block"] == "closed"]


def test_the_slider_follows_the_coachs_own_decision_learned_or_rules(real_table, passing_model, models_dir: Path,
                                                                     tmp_path: Path) -> None:
    s = whatif.setup(real_table, block="closed", models_dir=models_dir, baselines_dir=tmp_path)
    assert s.finder is not None and s.hits is not None
    assert s.basis == agent.fix_finder_basis(real_table, models_dir=models_dir) and s.basis.startswith("learned from")
    out = whatif.explore(s, "open_face", share=0.5)
    assert out["learned"] is True and out["basis"] == s.basis and out["mock"] is False and "warning" not in out
    assert out["measured"]["label"] == "MEASURED" and out["label"] == out["predicted"]["label"] == "PREDICTED"
    # the same stored model, no longer labelled MEASURED, never drives the coach: the slider stays on RULES too
    store.save(dataclasses.replace(passing_model, label="DRY RUN"), models_dir)
    whatif.clear_cache()
    rules = whatif.setup(real_table, block="closed", models_dir=models_dir, baselines_dir=tmp_path)
    assert rules.finder is None and rules.basis == RULES_BASIS == agent.fix_finder_basis(real_table, models_dir=models_dir)
    assert whatif.explore(rules, "open_face", share=0.5)["basis"] == "RULES, not learned"


def test_the_sliders_numbers_are_the_learned_finders_for_that_fix_and_size(real_table, passing_model, models_dir: Path,
                                                                            sessions_dir: Path, tmp_path: Path) -> None:
    rows = closed(real_table)
    found = fixes.search(passing_model, real_table, rows, sessions_dir)
    assert len(found["tried"]) >= 3
    s = whatif.setup(real_table, block="closed", models_dir=models_dir, baselines_dir=tmp_path)
    finder = agent.LearnedFinder(passing_model, sessions_dir)
    used = [r for r in rows if r["forearm_roll_deg"] is not None]
    wx, wy = statistics.fmean(r["wall_x_m"] for r in used), statistics.fmean(r["wall_y_m"] for r in used)
    for c in found["tried"]:
        out = whatif.explore(s, c["fix"], size=c["size"])
        g = out["gain_cm"]
        assert (g["low"], g["middle"], g["high"], g["hits"]) == (c["gain"]["low"], c["gain"]["mid"], c["gain"]["high"],
                                                                c["gain"]["hits"])
        assert out["change"]["own_range"] == list(c["own_range"]) and out["change"]["after"] == c["column_after"]
        assert any(out["change"]["share"] == pytest.approx(step) for step in fixes.SIZE_STEPS)  # one of the search's sizes
        assert out["measured"]["wall_x_m"] == pytest.approx(wx) and out["measured"]["wall_y_m"] == pytest.approx(wy)
        assert out["predicted"]["wall_x_m"] == pytest.approx(wx + c["gain"]["wall_x_change_m"])
        assert out["predicted"]["wall_y_m"] == pytest.approx(wy + c["gain"]["wall_y_change_m"])
        assert out["predicted"]["miss_cm"] == 100.0 * c["gain"]["miss_after_m"]
        assert out["hits_used"] == [r["hit_id"] for r in used]
        assert out["left_out"] == [{"hit_id": r["hit_id"], "why": "a model feature is missing"}
                                   for r in rows if r["forearm_roll_deg"] is None]
        # what log_prediction would write down for this change, with the coach's rules on top
        sign = FIX_COLUMNS[c["fix"]][1]
        pred = finder.predict_change(real_table, rows, rules_fix.Change(c["fix"], c["column"], sign, c["size"]),
                                     noise=s.noise)
        assert pred["gain"]["low"] == g["low"] and pred["detectable_cm"] == out["retest"]["detectable_cm"]
        assert pred["beats_noise"] == out["retest"]["beats_noise"]
        for axis in ("wall_x_m", "wall_y_m"):
            r = out["predicted"]["range"][axis]
            assert r["p10"] <= r["p50"] <= r["p90"] and r["p50"] == pytest.approx(out["predicted"][axis], abs=0.05)


def same_as_evaluate_change(out: dict, res: dict) -> None:
    """The slider's answer against model/fix.py evaluate_change, the search's own function for one fix and size."""
    assert res["available"] and out["change"]["size"] == res["size"]
    g = res["gain"]
    assert out["gain_cm"] == {**out["gain_cm"], "low": g["low"], "middle": g["mid"], "high": g["high"], "hits": g["hits"]}
    assert out["measured"]["miss_cm"] == 100.0 * g["miss_now_m"] and out["predicted"]["miss_cm"] == 100.0 * g["miss_after_m"]
    assert out["change"]["method"] == res["method"] and out["speed_change_mps"] == g.get("speed_change_mps")
    assert out["change"]["now"] == res["column_now"] and out["change"]["after"] == res["column_after"]
    assert {out["change"]["column"]: out["change"]["after"] - out["change"]["now"], **out["change"]["also_changes"]} == \
        pytest.approx(res["changes"])


def test_any_size_on_the_slider_is_evaluate_changes_answer(real_table, models_dir: Path, tmp_path: Path) -> None:
    s = whatif.setup(real_table, block="closed", models_dir=models_dir, baselines_dir=tmp_path)
    for fix, share in (("open_face", 0.37), ("contact_back", 0.9), ("straighten_elbow", 0.05), ("turn_shoulders_less", 1.0)):
        out = whatif.explore(s, fix, share=share)
        same_as_evaluate_change(out, fixes.evaluate_change(s.hits, fix, out["change"]["size"]))


def test_the_learned_range_is_drawn_from_the_same_draws_as_the_gain(real_table, models_dir: Path, tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    real = fixes._draw_changes

    def recording(model, X0, X1, outcome, draws, rng):
        mean, drawn = real(model, X0, X1, outcome, draws, rng)
        seen.append((outcome, draws, drawn))
        return mean, drawn

    monkeypatch.setattr(fixes, "_draw_changes", recording)
    s = whatif.setup(real_table, block="closed", models_dir=models_dir, baselines_dir=tmp_path)
    out = whatif.explore(s, "open_face", share=0.75)
    assert [(o, d) for o, d, _ in seen] == [("wall_y_m", fixes.DRAWS), ("wall_x_m", fixes.DRAWS)] * 2
    assert np.array_equal(seen[0][2], seen[2][2]) and np.array_equal(seen[1][2], seen[3][2])
    wy = np.array([r["wall_y_m"] for r in s.hits.rows])
    assert out["predicted"]["range"]["wall_y_m"]["p90"] == pytest.approx(np.percentile((wy + seen[0][2]).mean(axis=1), 90))
    assert str(fixes.DRAWS) in out["predicted"]["range"]["basis"]


def test_the_learned_slider_stays_inside_the_stored_models_own_range(real_table, passing_model, models_dir: Path,
                                                                     tmp_path: Path) -> None:
    s = whatif.setup(real_table, block="closed", models_dir=models_dir, baselines_dir=tmp_path)
    sizes, own, why = fixes.sizes_for(s.hits, "open_face")
    lim = whatif.limits(s, "open_face")
    assert why is None and lim["room"] == sizes[-1] and lim["own_range"] == list(passing_model.own_ranges["forearm_roll_deg"])
    assert whatif.explore(s, "open_face", share=1.0)["change"]["after"] == pytest.approx(own[0])
    with pytest.raises(whatif.WhatIfRefused, match="outside the player's own range") as refused:
        whatif.explore(s, "open_face", size=sizes[-1] * 1.05)
    assert refused.value.kind == "range"
    by_fix = {f["fix"]: f for f in whatif.options(s)["fixes"]}
    assert by_fix["hold_wrist_cock"]["why"] == "it changes nothing the hit table measures"
    assert "no room" in by_fix["close_face"]["why"]  # the closed block is already at that edge of the range


def test_the_learned_finders_own_results_are_unchanged(real_table, passing_model, models_dir: Path, sessions_dir: Path,
                                                       tmp_path: Path) -> None:
    rows = closed(real_table)
    finder = agent.LearnedFinder(passing_model, sessions_dir)
    before = plain(fixes.search(passing_model, real_table, rows, sessions_dir))
    picked = plain(finder.smallest_fix(real_table, rows))
    s = whatif.setup(real_table, block="closed", models_dir=models_dir, baselines_dir=tmp_path)
    for fix in ("open_face", "firm_wrist", "contact_back", "straighten_elbow"):
        for share in (0.3, 1.0):
            whatif.explore(s, fix, share=share)
    assert plain(fixes.search(passing_model, real_table, rows, sessions_dir)) == before
    assert plain(finder.smallest_fix(real_table, rows)) == picked
    assert not (tmp_path / "trials").exists() and sorted(p.name for p in tmp_path.iterdir()) == ["models"]


def test_an_edited_skeleton_is_re_measured_as_the_search_does(tmp_path: Path) -> None:
    table = synthetic.session(seed=0)
    ds = dataset(table)
    model = store.build(ds, evaluate(ds, lobo(ds), shuffles=0, models=("average", "gp"), do_ablation=False), "player1")
    rows = [r for r in table.rows if r["block"] == "early" and r["forearm_roll_deg"] is not None][:6]
    for r in rows:
        p = swing_path(table.session, r["hit_id"], tmp_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(SWING, p)
    hits = fixes.Hits(model, table, rows, tmp_path)
    s = whatif.Setup(table=table, rows=rows, block="early", baseline=None, noise=noise_for(None),
                     finder=agent.LearnedFinder(model, tmp_path), hits=hits)
    size = 0.5 * whatif.limits(s, "contact_back")["room"]
    out = whatif.explore(s, "contact_back", share=0.5)
    res = fixes.evaluate_change(fixes.Hits(model, table, rows, tmp_path), "contact_back", size)
    assert res["method"] == fixes.SKELETON == out["change"]["method"]
    same_as_evaluate_change(out, res)
    assert out["change"]["also_changes"] and "hand_vs_front_foot_m" not in out["change"]["also_changes"]
    assert out["mock"] is True and out["measured"]["label"] == "MOCK"  # the made-up session is MOCK


# ---- the routes ------------------------------------------------------------------------------------------------

def test_the_routes_on_the_service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from pipeline.server import app

    monkeypatch.setattr(whatif_api, "load_table", lambda: load_mock())  # never a real session's table
    monkeypatch.setattr(trial_log, "append", lambda *a, **k: pytest.fail("the routes must never write the trial log"))
    client = TestClient(app)
    opts = client.get("/whatif/options")
    assert opts.status_code == 200 and opts.json()["mock"] is True and opts.json()["block"] == "retest"
    assert len(opts.json()["fixes"]) == len(FIXES) and opts.json()["label"] == "PREDICTED"
    assert client.get("/whatif/options", params={"block": "late"}).json()["block"] == "late"
    two = client.get("/whatif/options", params={"hit_id": [load_mock().ids()[0], load_mock().ids()[1]]})
    assert two.status_code == 200 and two.json()["hit_ids"] == load_mock().ids()[:2]

    res = client.post("/whatif", json={"fix": "contact_back", "share": 0.5})
    assert res.status_code == 200
    body = res.json()
    assert body["label"] == "PREDICTED" and body["basis"] == "RULES, not learned" and body["mock"] is True
    assert body == whatif.explore(whatif.setup(load_mock()), "contact_back", share=0.5)
    by_size = client.post("/whatif", json={"fix": "contact_back", "size": body["change"]["size"], "block": "retest"})
    assert by_size.status_code == 200 and by_size.json()["gain_cm"] == body["gain_cm"]

    too_far = client.post("/whatif", json={"fix": "contact_back", "size": 0.4})
    assert too_far.status_code == 422 and too_far.json()["detail"]["refused"] is True
    assert too_far.json()["detail"]["kind"] == "range" and "nothing is extrapolated" in too_far.json()["detail"]["why"]
    assert client.post("/whatif", json={"fix": "bend_elbow", "share": 0.5}).json()["detail"]["kind"] == "fix"
    assert client.post("/whatif", json={"fix": "contact_back", "share": 0.5, "block": "T77"}).status_code == 404
    assert client.get("/whatif/options", params={"hit_id": "nope"}).status_code == 404
    assert client.post("/whatif", json={"fix": "contact_back", "share": 0.5, "log": True}).status_code == 422
    assert client.post("/whatif", json={"share": 0.5}).status_code == 422

    monkeypatch.setattr(whatif_api, "load_table", lambda: dataclasses.replace(load_mock(), session="2026-12-09-trial"))
    for refused in (client.get("/whatif/options"), client.post("/whatif", json={"fix": "contact_back", "share": 0.5})):
        assert refused.status_code == 403 and refused.json()["detail"]["kind"] == "blind"
        assert "the what-if slider is off" in refused.json()["detail"]["why"]

    def broken():
        raise HitTableError("no rows")

    monkeypatch.setattr(whatif_api, "load_table", broken)
    assert client.get("/whatif/options").status_code == 503
    assert client.post("/whatif", json={"fix": "contact_back", "share": 0.5}).status_code == 503
