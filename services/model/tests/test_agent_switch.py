"""The coach's fix finder: learned only when the stored model's held-out result earns it, decided at run time.
Temporary folders only; no API is called."""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from coach import session_agent
from coach.hits import load_mock, load_table
from coach.rules_fix import RULES_BASIS, Change, FixError
from coach.tools import CoachTools, ToolContext
from model import agent, store
from model.data import dataset
from model.evaluate import evaluate, lobo
from model.tests.conftest import DAY, SHUFFLES, write_session


def save(model: store.StoredModel, folder: Path, **change) -> Path:
    return store.save(dataclasses.replace(model, **change), folder)


def clock() -> datetime:
    return datetime(2026, 12, 5, 10, 30, tzinfo=timezone.utc)


def test_a_passing_model_switches_a_real_table_to_learned(real_table, passing_model, tmp_path: Path) -> None:
    save(passing_model, tmp_path)
    basis = agent.fix_finder_basis(real_table, models_dir=tmp_path)
    assert basis.startswith(f"learned from {DAY}: wall height passes and wall sideways passes: each beats "
                            "predict-the-average with shuffle p < 0.025, on swings it never trained on")
    assert agent.learned_finder(real_table, models_dir=tmp_path).basis == basis


def test_the_mock_table_stays_on_rules_even_with_a_passing_model(passing_model, tmp_path: Path) -> None:
    save(passing_model, tmp_path)
    mock = load_mock()
    assert mock.player == passing_model.player
    assert agent.fix_finder_basis(mock, models_dir=tmp_path) == RULES_BASIS == "RULES, not learned"
    assert agent.learned_finder(mock, models_dir=tmp_path) is None


def test_no_stored_model_means_rules(real_table, tmp_path: Path) -> None:
    assert agent.fix_finder_basis(real_table, models_dir=tmp_path) == RULES_BASIS


def test_a_held_out_result_that_does_not_beat_the_average_means_rules(real_table, passing_model, tmp_path: Path) -> None:
    held = json.loads(json.dumps(passing_model.held_out))
    held["outcomes"]["wall_x_m"]["average_mae"] = held["outcomes"]["wall_x_m"]["mae"] * 0.9
    save(passing_model, tmp_path, held_out=held)
    assert agent.fix_finder_basis(real_table, models_dir=tmp_path) == RULES_BASIS
    held["outcomes"]["wall_x_m"]["average_mae"] = held["outcomes"]["wall_x_m"]["mae"] * 2
    held["outcomes"]["wall_x_m"]["p"] = 0.2  # beats the average, but no better than the shuffles
    save(passing_model, tmp_path, held_out=held)
    assert agent.fix_finder_basis(real_table, models_dir=tmp_path) == RULES_BASIS


def test_one_wall_outcome_passing_and_the_other_not_means_rules(real_table, passing_model, tmp_path: Path) -> None:
    for outcome in store.FIX_OUTCOMES:
        held = json.loads(json.dumps(passing_model.held_out))
        held["outcomes"][outcome]["p"] = 0.03  # under the old 0.05 bar, not under 0.025
        save(passing_model, tmp_path, held_out=held)
        assert agent.fix_finder_basis(real_table, models_dir=tmp_path) == RULES_BASIS
        each = store.verdicts(held)
        assert [v["passes"] for c, v in each.items()] == [c != outcome for c in store.FIX_OUTCOMES]


def test_a_model_tested_only_on_blocks_it_was_refitted_on_stays_on_rules(real_table, tmp_path: Path) -> None:
    ds = dataset(real_table)
    ev = evaluate(ds, lobo(ds), shuffles=SHUFFLES, models=("average", "gp"), do_ablation=False)
    model = store.build(ds, ev, real_table.player)
    assert model.held_out["seen_in_training"] == model.held_out["held_out_rows"] == ds.n
    assert all(v["passes"] for v in store.verdicts(model.held_out).values())  # the blocks themselves pass
    save(model, tmp_path)
    assert agent.fix_finder_basis(real_table, models_dir=tmp_path) == RULES_BASIS
    assert "not unseen" in store.decide(model.held_out)[1]


@pytest.mark.parametrize("label", ["MOCK", "DRY RUN"])
def test_a_mock_or_dry_run_model_never_drives_the_coach(real_table, passing_model, tmp_path: Path, label: str) -> None:
    save(passing_model, tmp_path, label=label)
    assert agent.fix_finder_basis(real_table, models_dir=tmp_path) == RULES_BASIS


def test_another_players_model_is_not_used(real_table, passing_model, tmp_path: Path) -> None:
    save(passing_model, tmp_path, player="player2")
    assert agent.fix_finder_basis(real_table, models_dir=tmp_path) == RULES_BASIS
    (tmp_path / "player1.json").write_text(json.dumps({**passing_model.to_json(), "player": "player2"}), encoding="utf-8")
    assert agent.fix_finder_basis(real_table, models_dir=tmp_path) == RULES_BASIS


def test_a_blind_trial_never_uses_a_model_trained_on_its_own_session(real_table, passing_model, sessions_dir: Path,
                                                                     tmp_path: Path) -> None:
    save(passing_model, tmp_path)
    assert agent.fix_finder_basis(real_table, blind=True, models_dir=tmp_path) == RULES_BASIS
    trial = load_table("2026-12-09-trial", sessions_dir=sessions_dir)
    assert agent.fix_finder_basis(trial, blind=True, models_dir=tmp_path).startswith("learned from")


def test_a_table_not_read_from_the_training_folder_stays_on_rules(real_table, passing_model, tmp_path: Path) -> None:
    models = tmp_path / "models"
    save(passing_model, models)
    other = tmp_path / "other"
    write_session(other, "2026-12-07-other", seed=4)
    elsewhere = load_table("2026-12-07-other", sessions_dir=other)
    assert agent.fix_finder_basis(elsewhere, models_dir=models) == RULES_BASIS  # 2026-12-05-syn isn't in that folder
    in_memory = dataclasses.replace(real_table, source="made up in a test")
    assert agent.fix_finder_basis(in_memory, models_dir=models) == RULES_BASIS


def test_an_unreadable_model_file_keeps_the_coach_on_rules(real_table, tmp_path: Path) -> None:
    (tmp_path / "player1.json").write_text("{broken", encoding="utf-8")
    assert agent.fix_finder_basis(real_table, models_dir=tmp_path) == RULES_BASIS


def test_the_learned_finder_returns_the_rules_shape_with_the_coach_rules_on_top(real_table, passing_model,
                                                                                 sessions_dir: Path) -> None:
    finder = agent.LearnedFinder(passing_model, sessions_dir)
    rows = [r for r in real_table.rows if r["block"] == "closed"]
    found = finder.smallest_fix(real_table, rows)
    assert set(found) == {"candidates", "recommended", "not_checked", "noise"}
    keys = {"fix", "column", "size", "source", "fires_on", "capped_by_own_range", "own_range", "gain", "basis",
            "se_cm", "detectable_cm", "balls_before", "balls_after", "near_hits", "off_manifold", "beats_noise",
            "backed", "clears_zero", "measured_range"}
    for c in found["candidates"]:
        assert keys <= set(c) and c["basis"] == finder.basis
        assert c["backed"] == (c["beats_noise"] and not c["off_manifold"] and c["gain"]["low"] > 0)
        lo, hi = c["measured_range"]
        assert lo <= c["gain"]["low"] and hi >= c["gain"]["high"]  # the retest's noise only widens it
    backed = [c["backed"] for c in found["candidates"]]
    assert backed == sorted(backed, reverse=True)
    assert found["recommended"] is None or found["recommended"] is found["candidates"][0]

    best = found["candidates"][0]
    sign = 1.0 if best["fix"] in ("firm_wrist", "close_face") else -1.0
    pred = finder.predict_change(real_table, rows, Change(best["fix"], best["column"], sign, best["size"]))
    assert {"gain", "miss_now_m", "miss_after_m", "column_now", "speed_change_mps", "speed_note", "basis"} <= set(pred)
    with pytest.raises(FixError, match="no PREDICTED ball"):
        finder.predict_change(real_table, rows, Change("hold_wrist_cock", "", 1.0, 1.0))


def tools_for(table, tmp_path: Path) -> CoachTools:
    return CoachTools(ToolContext(table=table, trials_dir=tmp_path / "trials", players_dir=tmp_path / "players",
                                  baselines_dir=tmp_path / "baselines", clock=clock))


def test_the_coach_tools_follow_the_stored_model(real_table, passing_model, tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store, "MODELS_DIR", tmp_path / "models")
    on_rules = tools_for(real_table, tmp_path)
    assert on_rules.get_session()["fix_finder"] == RULES_BASIS
    save(passing_model, tmp_path / "models")
    tools = tools_for(real_table, tmp_path)
    assert tools.get_session()["fix_finder"].startswith("learned from")
    ids = [r["hit_id"] for r in real_table.rows if r["block"] == "closed"][:10]
    found = tools.find_smallest_fix(ids)
    assert found["basis"].startswith("learned from")
    mock_tools = tools_for(load_mock(), tmp_path)  # the MOCK table, with the passing model still stored
    assert mock_tools.get_session()["fix_finder"] == RULES_BASIS
    assert mock_tools.find_smallest_fix([load_mock().rows[0]["hit_id"]])["basis"] == RULES_BASIS


def test_the_system_prompt_names_the_finder_that_answers(real_table, passing_model, tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    assert session_agent.RULES_SENTENCE in session_agent.SYSTEM_PROMPT
    monkeypatch.setattr(store, "MODELS_DIR", tmp_path / "models")
    ctx = ToolContext(table=load_mock(), trials_dir=tmp_path / "t", players_dir=tmp_path / "p",
                      baselines_dir=tmp_path / "b", clock=clock)
    assert session_agent.RULES_SENTENCE in session_agent.system_prompt(ctx)
    save(passing_model, tmp_path / "models")
    ctx = dataclasses.replace(ctx, table=real_table)
    prompt = session_agent.system_prompt(ctx)
    assert session_agent.RULES_SENTENCE not in prompt and "the model learned from the player's own drives" in prompt
