"""The commands: fit and validate never exit 0 after comparing nothing, and below the claim minimum no effect
size or interval is printed (MOCK players built from model.synthetic stand in for real ones)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from model.data import FEATURES, dataset
from model.store import FIX_OUTCOMES
from population import body, fit, validate
from population import io as pio
from population import simulate as sim

SMALL_GRID = (0, 3, 5, 10, 20)


def _players(k: int) -> list[fit.Input]:
    out = []
    for i in range(k):
        table = sim.mock_table(40 + i, f"m{i}", per_block=8, roll=1.0 + 0.3 * i, turn=1.0 - 0.2 * i)
        ds = dataset(table, FEATURES, FIX_OUTCOMES)
        sw = list(sim.mock_swings(table, size=0.95 + 0.05 * i, count=4, seed=i).values())
        bm = body.body_metrics(f"m{i}", sw, {"hand": "right", "mock": True})
        out.append(fit.Input(f"m{i}", ds.X, ds.Y, [str(r["block"]) for r in ds.rows], bm, True))
    return out


@pytest.fixture(scope="module")
def three() -> list[fit.Input]:
    return _players(3)


def test_u7_small_the_pipeline_runs_on_three_mock_players(three):
    res = fit.run(three, grid=SMALL_GRID)
    assert res.label == "MOCK" and res.inputs_label == "MOCK" and res.status == "NOT RUN"
    assert res.claim == "3 players: no claim"
    for cv in res.curves.values():
        assert np.isfinite(cv.median("prior_own")).all() and cv.max_decrease <= 1e-9
    assert res.study is not None and "r" in res.study  # R was computed, for the JSON only
    payload = fit.to_json(res)
    assert "not_a_result" in payload and "result" not in payload and payload["report_only"] is True


def test_two_players_say_no_claim_and_print_no_effect_size(three):
    res = fit.run(three[:2], grid=SMALL_GRID)
    assert res.claim == "two players: no claim" and fit.exit_code(res.status) == 3
    text = "\n".join(fit.summary_lines(res))
    assert "usable of 2 loaded" in text and "NOT RUN" in text
    assert "worth" not in text and "80%" not in text and "R " not in text.replace("NOT RUN", "")


def test_exit_codes():
    assert [fit.exit_code(s) for s in ("GO", "NO-GO", "INCONCLUSIVE", "NOT RUN")] == [0, 1, 4, 3]


def test_kind_of_reads_the_block_names():
    assert [fit.kind_of(b) for b in ("normal", "normal-2", "late", "Open", "closed", "big-turn", "REF-1")] == \
        ["normal", "normal", "late", "open", "closed", None, None]


def test_validate_real_with_no_players_is_not_run_and_exits_3(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(pio, "discover", lambda sessions_dir=None: {})
    code = validate.main(["--real", "--json", str(tmp_path / "r.json")])
    out = capsys.readouterr().out
    assert code == 3 and "NOT RUN" in out and "0 usable of 0 loaded" in out and "0 of 6 usable" in out
    data = json.loads((tmp_path / "r.json").read_text())
    assert data["exit_code"] == 3 and data["report_only"] is True and data["checks"][0]["result"] == "NOT RUN"


def test_validate_real_with_one_player_is_not_run(monkeypatch, three):
    monkeypatch.setattr(fit, "load", lambda spec: three[:1])
    checks, code, _ = validate.real_checks({"m0": ["s"]})
    assert code == 3 and checks[0].result == "NOT RUN" and "of 1 loaded" in checks[0].value
    assert "one player, no claim" in checks[0].details["message"]


def test_validate_real_with_two_players_runs_the_pipeline_but_claims_nothing(monkeypatch, three):
    monkeypatch.setattr(fit, "load", lambda spec: three[:2])
    monkeypatch.setattr(fit, "GRID", SMALL_GRID)
    checks, code, payload = validate.real_checks({"m0": ["s"], "m1": ["s"]}, log=lambda m: None)
    assert code == 3 and checks[0].result == "NOT RUN" and "of 2 loaded" in checks[0].value
    assert "R " not in checks[0].value and "not_a_result" in payload


def test_fit_command_without_sessions_is_not_run(capsys):
    assert fit.main(["--players", "p1:no-such-session-2099"]) == 3
    assert "NOT RUN" in capsys.readouterr().out


def test_validate_small_synthetic_plan_runs_and_labels_mock(monkeypatch, three):
    plan = validate.Plan(u1_players=40, u1_hits=20, u1_reps=1, u2_players=6, u2_reps=1, u3_players=8, u3_reps=1,
                         u4_players=6, u4_reps=1, u5_players=10, u9_players=8, u9_reps=1, u9_report_shares=(),
                         hits=60, test=20, grid=SMALL_GRID, bootstraps=20, chooser_tables=1, chooser_draws=1,
                         u6_reps=2)
    monkeypatch.setattr(validate, "mock_players", lambda seed: three)
    body_world, noise_world = sim.body_world, validate._noise_world  # two body metrics here, to stay fast
    monkeypatch.setattr(validate.sim, "body_world", lambda share, metrics=6, seed=0: body_world(share, 2, seed))
    monkeypatch.setattr(validate, "_noise_world", lambda base, metrics=6: noise_world(base, 2))
    monkeypatch.setattr(fit, "GRID", SMALL_GRID)
    monkeypatch.setattr(validate, "check_u6", lambda plan, tr: [validate.Check("U6", "skipped here", "", "", "REPORT")])
    monkeypatch.setattr(validate, "check_s1", lambda plan, tr: [])
    checks = validate.synthetic_checks(plan, log=lambda m: None)
    ids = {c.id for c in checks}
    assert {"U1", "U2", "U3", "U4", "U5", "U7", "U8", "U9a", "U9b", "F1"} <= ids
    u8 = next(c for c in checks if c.id == "U8")
    assert u8.result == "PASS"
    assert validate.seed_set(1).seed != validate.seed_set(0).seed


def test_real_hit_tables_are_read_end_to_end_from_parquet(tmp_path):
    """The real path: hits.parquet, swing files and session.yaml on disk, read through coach.hits.load_table."""
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    sessions, raw = tmp_path / "sessions", tmp_path / "raw"
    spec = {}
    for i in range(2):
        name = f"2026-12-0{5 + i}-mock"
        table = sim.mock_table(60 + i, f"m{i}", per_block=6, name=name)
        rows = table.rows
        if i == 0:  # a reference block labelled with player m0 by mistake is still m0's here (not player1)
            rows = [dict(r, block="REF-1") if j < 3 else r for j, r in enumerate(rows)]
        (sessions / name / "swings").mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows), sessions / name / "hits.parquet")
        for h, sw in sim.mock_swings(table, size=1.0 + 0.05 * i, count=4, seed=i).items():
            (sessions / name / "swings" / f"{h}.json").write_text(json.dumps(sw), encoding="utf-8")
        (raw / name).mkdir(parents=True)
        (raw / name / "session.yaml").write_text("hand: right\nplayer_height_m: 1.8\n", encoding="utf-8")
        spec[f"m{i}"] = [name]
    assert pio.sessions(sessions) == sorted(n[0] for n in spec.values())
    assert pio.discover(sessions) == spec
    players = fit.load(spec, sessions_dir=sessions, raw_dir=raw)
    assert [p.name for p in players] == ["m0", "m1"]
    assert players[0].metrics.value["height_m"] == 1.8 and players[0].metrics.hits == 4
    assert len(players[0].Y) == len(players[0].blocks) and "REF-1" in players[0].blocks
    res = fit.run(players, grid=SMALL_GRID)
    assert res.claim == "two players: no claim" and fit.exit_code(res.status) == 3


def test_the_claim_gate_counts_usable_players_not_loaded_ones(monkeypatch):
    """6 players loaded, only 3 with every fault block: R runs on 3, so there is no claim (the old gate counted
    the 6 loaded players and said GO with exit 0). The NOT RUN JSON carries no decision word."""
    ps = _players(6)
    for p in ps[3:]:  # these three recorded no fault blocks
        p.blocks = [b if b.startswith("normal") else "big-turn" for b in p.blocks]
    res = fit.run(ps, grid=SMALL_GRID)
    assert res.study["usable_players"] == 3 and res.study["of"] == 6
    assert res.status == "NOT RUN" and fit.exit_code(res.status) == 3
    assert res.claim == "3 of 6 loaded players usable (every fault block): no claim"
    text = "\n".join(fit.summary_lines(res))
    assert "3 usable of 6 loaded" in text and f"hits in R: {res.study['hits_used']}" in text
    assert "80%" not in text and "worth" not in text
    payload = fit.to_json(res)
    assert "decision" not in payload["not_a_result"]["study"] and payload["usable_players"] == 3
    assert "rule_output_not_a_decision" in payload["not_a_result"]["study"]
    monkeypatch.setattr(fit, "load", lambda spec: ps)
    monkeypatch.setattr(fit, "GRID", SMALL_GRID)
    checks, code, payload = validate.real_checks({p.name: ["s"] for p in ps}, log=lambda m: None)
    assert code == 3 and checks[0].result == "NOT RUN" and checks[0].value.startswith("3 usable of 6 loaded")
    assert checks[1].id == "F2" and checks[1].result == "REPORT" and "fix_chooser" in payload
