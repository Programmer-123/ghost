"""Tests for cues.validate: the registered bars, the exit codes and the court test's NOT RUN path. Owner: aryan."""

from __future__ import annotations

import json
import os
import re
from dataclasses import replace

import pytest

from model import synthetic

from cues import io as cio
from cues import validate as v
from cues.library import cues_for
from cues.tests.conftest import write_parquet

TINY = replace(v.PLAN, players=16, c2_players=12, c4_runs=2, c4_players=10, c5_players=12, c6_texts=12,
               court_players=6, court_deals=19, carry_players=8, n_cues=30, c3_within=30)
FIX = "turn_shoulders_more"


def test_the_registered_bars_and_plan_are_unchanged():
    p = v.PLAN
    assert (p.players, p.n_cues, p.claim, p.c2_gap, p.c2_within, p.c3_within) == (200, 60, 0.8, 1.0, 40, 60)
    assert (p.c4_runs, p.c4_players, p.c5_backfire, p.c5_by, p.c5_drop) == (200, 50, 0.5, 30, 0.05)
    checks = {c.id: c for c in v.synthetic_checks(TINY, log=lambda _: None)}
    bars = {k: checks[k].bar for k in ("C1", "C2", "C3", "C4", "C4c", "C5", "C6")}
    assert bars == {"C1": "<= 0.6", "C2": ">= 70%", "C3": "<= 10%", "C4": "<= 15%", "C4c": "85% to 95%",
                    "C5": ">= 80%", "C6": "all"}
    assert all(c.result in ("PASS", "PASS (MARGINAL)", "FAIL", "REPORT") for c in checks.values())
    assert checks["C6"].result == "PASS" and checks["C8"].result == "PASS"


def test_marginal_marks_passes_within_ten_percent_of_a_bar():
    assert v.at_most(0.55, 0.6) == "PASS (MARGINAL)" and v.at_most(0.5, 0.6) == "PASS"
    assert v.at_most(0.61, 0.6) == "FAIL"
    assert v.at_least(0.75, 0.7) == "PASS (MARGINAL)" and v.at_least(0.69, 0.7) == "FAIL"
    assert v.within(0.855, 0.85, 0.95) == "PASS (MARGINAL)" and v.within(0.90, 0.85, 0.95) == "PASS"
    assert v.within(0.96, 0.85, 0.95) == "FAIL"


def test_real_with_no_cue_log_is_not_run_and_exits_3(tmp_path, capsys):
    assert v.main(["--real", "--sessions-dir", str(tmp_path)]) == 3
    out = capsys.readouterr().out
    assert "NOT RUN" in out and "0 of 0 cue rows" in out
    (tmp_path / "2026-12-08-data1").mkdir()  # the session exists, with no cue log: read fine, nothing to compare
    assert v.main(["--real", "--session", "2026-12-08-data1", "--sessions-dir", str(tmp_path)]) == 3
    assert v.main(["--real", "--log", str(tmp_path / "x.jsonl")]) == 2  # --log needs one --session
    assert v.main(["--real", "--session", "2026-12-09-trial1", "--sessions-dir", str(tmp_path)]) == 2


def test_real_named_things_that_do_not_exist_are_input_errors(tmp_path, capsys):
    assert v.main(["--real", "--sessions-dir", str(tmp_path / "nope")]) == 2
    assert v.main(["--real", "--session", "2026-12-08-data7", "--sessions-dir", str(tmp_path)]) == 2
    (tmp_path / "2026-12-08-data1").mkdir()
    assert v.main(["--real", "--session", "2026-12-08-data1", "--sessions-dir", str(tmp_path), "--log",
                   str(tmp_path / "nope.jsonl")]) == 2
    err = capsys.readouterr().err
    assert "does not exist" in err and "no folder" in err


def test_real_input_errors_exit_2_and_count_the_rows(fake, capsys):
    root, opened = fake
    sessions = root / "data" / "processed" / "sessions"
    folder = sessions / "2026-12-08-data1"
    folder.mkdir()
    write_parquet(folder / "hits.parquet")
    bad = root / "bad.jsonl"
    bad.write_text("{not json\n{}\n{}\n", encoding="utf-8")
    assert v.main(["--real", "--session", "2026-12-08-data1", "--log", str(bad)]) == 2
    assert "0 of 3 cue rows" in capsys.readouterr().err
    _write_log(folder / "cues.jsonl", [("normal", (8, 14))])
    raw = root / "data" / "raw" / "sessions" / "2026-12-08-data1"
    raw.mkdir()
    (raw / "session.yaml").write_text("phone: [unclosed\n  - x: :\n", encoding="utf-8")
    assert v.main(["--real"]) == 2  # a malformed session.yaml is an input error, never a crash
    err = capsys.readouterr().err
    assert "0 of 2 cue rows in 2026-12-08-data1" in err and "session.yaml" in err


def test_real_never_opens_a_hit_table_in_trials_through_a_symlink(fake, tmp_path, capsys):
    root, opened = fake
    sessions, trials = root / "data" / "processed" / "sessions", root / "data" / "processed" / "trials"
    write_parquet(trials / "secret.parquet")
    folder = sessions / "2026-12-08-data3"
    folder.mkdir()
    os.symlink(trials / "secret.parquet", folder / "hits.parquet")
    _write_log(folder / "cues.jsonl", [("normal", (8, 14))])
    assert v.main(["--real", "--session", "2026-12-08-data3", "--sessions-dir", str(sessions)]) == 2
    assert v.main(["--real", "--session", "2026-12-08-data3"]) == 2
    (trials / "x").mkdir()
    write_parquet(trials / "x" / "hits.parquet")
    os.symlink(trials / "x", sessions / "2026-12-08-data4")
    log = tmp_path / "elsewhere.jsonl"
    _write_log(log, [("normal", (8, 14))])
    assert v.main(["--real", "--session", "2026-12-08-data4", "--log", str(log)]) == 2  # default sessions folder
    assert opened == []
    assert "trials" in capsys.readouterr().err


def _write_log(path, plan):
    lines = []
    for block, nos in plan:
        for i, no in enumerate(nos):
            c = cues_for(FIX)[i % 2]
            lines.append(json.dumps({"player": "player1", "block": block, "fix": FIX, "cue_id": c.id,
                                     "cue_hash": c.hash, "delivery": "voice", "hit_no": no, "propensity": 0.5}))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_real_with_too_few_blocks_computes_no_p_and_exits_3(tmp_path, monkeypatch, capsys):
    table = synthetic.session(seed=0)
    monkeypatch.setattr(cio, "load_session", lambda name, d=None: table)
    monkeypatch.setattr(v.off, "wording_test", lambda *a, **k: pytest.fail("F and p computed on NOT RUN"))
    (tmp_path / "2026-12-08-data1").mkdir()
    log = tmp_path / "cues.jsonl"
    _write_log(log, [("normal", (8, 14)), ("slow", (27, 33))])
    out_json = tmp_path / "r.json"
    code = v.main(["--real", "--session", "2026-12-08-data1", "--sessions-dir", str(tmp_path), "--log", str(log),
                   "--json", str(out_json)])
    out = capsys.readouterr().out
    assert code == 3 and "NOT RUN" in out and "0 of 4 cue rows" in out
    assert not re.search(r"\bp \d|\bF \d", out)
    rep = json.loads(out_json.read_text())
    assert rep["report_only"] is True and rep["checks"][0]["result"] == "NOT RUN"
    assert "not_a_result" not in rep["checks"][0]["details"] and "F" not in json.dumps(rep["checks"][0]["details"])


def test_real_with_enough_rows_gives_a_verdict_labelled_mock_on_a_mock_table(tmp_path, monkeypatch):
    table = synthetic.session(seed=0)
    monkeypatch.setattr(cio, "load_session", lambda name, d=None: table)
    log = tmp_path / "cues.jsonl"
    firsts = {}
    for r in table.rows:
        firsts.setdefault(r["block"], int(r["hit_no"]))
    _write_log(log, [(b, (f + 6, f + 12)) for b, f in firsts.items()])
    (tmp_path / "2026-12-08-data1").mkdir()
    checks, code, rep = v.real_checks(["2026-12-08-data1"], tmp_path, log_path=log, deals=99)
    assert rep["entering"] >= 10 and rep["blocks"] >= 6 and rep["label"] == "MOCK"
    assert code in (0, 1) and checks[0].result == ("PASS" if rep["p"] < 0.05 else "FAIL")
    assert "[MOCK]" in checks[0].what
    assert [c.id for c in checks] == ["R1", "R1n"] and "p_best" not in rep  # the best wording is not a finding
    assert "not calibrated (C3 FAIL)" in rep["not_reported"]


def test_real_json_labels_each_row(tmp_path, monkeypatch, capsys):
    table = replace(synthetic.session(seed=0), mock=False)
    monkeypatch.setattr(cio, "load_session", lambda name, d=None: table)
    log = tmp_path / "cues.jsonl"
    firsts = {}
    for r in table.rows:
        firsts.setdefault(r["block"], int(r["hit_no"]))
    _write_log(log, [(b, (f + 6, f + 12)) for b, f in firsts.items()])
    (tmp_path / "2026-12-08-data1").mkdir()
    out_json = tmp_path / "r.json"
    code = v.main(["--real", "--session", "2026-12-08-data1", "--sessions-dir", str(tmp_path), "--log", str(log),
                   "--json", str(out_json)])
    assert code in (0, 1)
    labels = {c["id"]: c["label"] for c in json.loads(out_json.read_text())["checks"]}
    assert labels == {"R1": "FITTED from MEASURED hits", "R1n": "MEASURED"}


def test_the_favoured_checks_carry_their_note_and_c5_its_plain_reading():
    checks = {c.id: c for c in v.synthetic_checks(TINY, log=lambda _: None)}
    favoured = [k for k, c in checks.items() if any(v.FAVOURED in n for n in c.notes)]
    assert favoured == list(v.FAVOURED_CHECKS) == checks["S3"].details["checks"]
    assert any("plain reading" in n and "C5a" in n for n in checks["C5"].notes)
    ids = list(checks)
    assert ids.index("C4p") == ids.index("C4c") + 1 and "C4b" in checks


def test_main_writes_json_only_where_allowed(fake, tmp_path, capsys):
    root, _ = fake
    assert v.main(["--real", "--sessions-dir", str(tmp_path), "--json", str(tmp_path / "out.json")]) == 3
    assert json.loads((tmp_path / "out.json").read_text())["report_only"] is True
    assert v.main(["--real", "--sessions-dir", str(tmp_path), "--json", str(tmp_path / "out.json")]) == 2
    assert v.main(["--real", "--sessions-dir", str(tmp_path), "--json",
                   str(root / "data" / "raw" / "cues-test.json")]) == 2
    assert not (root / "data" / "raw" / "cues-test.json").exists()


def test_the_default_real_run_lists_only_data_sessions_with_a_log(tmp_path, capsys):
    for name in ("2026-12-08-data1", "2026-12-09-trial1", "2026-12-08-pilot1"):
        (tmp_path / name).mkdir()
        _write_log(tmp_path / name / "cues.jsonl", [("normal", (8, 14))])
    assert cio.sessions_with_logs(tmp_path) == ["2026-12-08-data1"]
    assert v.main(["--real", "--sessions-dir", str(tmp_path)]) == 2  # a log but no hit table: an input error
    err = capsys.readouterr().err
    assert "0 of 2 cue rows in 2026-12-08-data1" in err
