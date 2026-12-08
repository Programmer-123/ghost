"""Tests for feasible.validate: exit codes, labels, NOT RUN and small versions of the bars. Owner: aryan."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from feasible import io, sim
from feasible import validate as v
from feasible.core import FEASIBLE, INFEASIBLE

TINY = v.Sizes(players=1, learn=10, held=2, f1=1, f1_tries=2, fixes=1, mismatch=0, mirror=1, f4=1)


def test_real_on_the_committed_swings_is_not_run_and_exits_3(capsys):
    code = v.main(["--real", "--sessions-dir", "/nonexistent-feasible-test"])
    out = capsys.readouterr().out
    assert code == 3
    assert "NOT RUN" in out and "0 of " in out and "ghosts checked against a player envelope" in out
    assert "exit 3" in out and "PREDICTED" in out and "ASSUMED" in out
    assert not re.search(r"^\S+\s+(PASS|FAIL)\s", out, re.M)
    assert re.search(r"^C1\s+NOT RUN\s", out, re.M)  # the court test's row is printed, not only counted


def test_real_with_a_player_envelope_counts_only_what_was_checked(monkeypatch, capsys, tmp_path):
    rng = np.random.default_rng(5)
    player = sim.draw_player(rng)
    hits = []
    for i in range(12):
        P, contact = sim.swing_array(sim.draw_swing(player, rng), player.body)
        hits.append((f"h{i}", sim.to_swing(P, contact, f"h{i}")))
    monkeypatch.setattr(io, "data_sessions", lambda sessions_dir=None: ["2026-12-05-data1"])
    monkeypatch.setattr(io, "session_swings", lambda name, sessions_dir=None: (hits, 14))
    monkeypatch.setattr(io, "session_mass", lambda name, raw_dir=None: None)
    monkeypatch.setattr(io, "session_folder", lambda name, sessions_dir=None: tmp_path)
    monkeypatch.setattr(v, "ghostgen_ghosts", lambda *a: ({}, "skipped in this test"))
    monkeypatch.setattr(v, "proposed_sizes", lambda swing: [("straighten_elbow", 5.0, "test"),
                                                             ("close_stance", 5.0, "test")])
    out_path = tmp_path / "real.json"
    code = v.main(["--real", "--json", str(out_path)])
    out = capsys.readouterr().out
    rep = json.loads(out_path.read_text())
    checked = [g for g in rep["ghosts"] if g["envelope"] == "player" and g["verdict"]]
    assert checked and rep["count"].startswith(f"{len(checked)} of {len(rep['ghosts'])} ")
    assert "player envelope built from 12 swings" in out
    # 12 swings: ghosts are checked, but the court test needs 20, so nothing was decided: exit 3, never 0
    court = [c for c in rep["checks"] if c["id"] == "C1"][0]
    assert court["status"] == "NOT RUN" and code == 3 and rep["exit_code"] == 3 and rep["report_only"] is True


def test_the_court_test_runs_on_20_swings_and_sets_the_exit_code(monkeypatch, capsys, tmp_path):
    rng = np.random.default_rng(6)
    player = sim.draw_player(rng)
    hits = []
    for i in range(22):
        P, contact = sim.swing_array(sim.draw_swing(player, rng), player.body)
        hits.append((f"h{i}", sim.to_swing(P, contact, f"h{i}")))
    monkeypatch.setattr(io, "data_sessions", lambda sessions_dir=None: ["2026-12-05-data1"])
    monkeypatch.setattr(io, "session_swings", lambda name, sessions_dir=None: (hits, 22))
    monkeypatch.setattr(io, "session_mass", lambda name, raw_dir=None: None)
    monkeypatch.setattr(io, "session_folder", lambda name, sessions_dir=None: tmp_path)
    monkeypatch.setattr(v, "ghostgen_ghosts", lambda *a: ({}, "skipped in this test"))
    monkeypatch.setattr(v, "proposed_sizes", lambda swing: [("bend_elbow", 5.0, "test")])
    out_path = tmp_path / "real.json"
    code = v.main(["--real", "--json", str(out_path)])
    rep = json.loads(out_path.read_text())
    court = [c for c in rep["checks"] if c["id"] == "C1"][0]
    assert court["status"] in ("PASS", "FAIL") and court["numbers"]["n"] == 11 and court["label"] == "PREDICTED"
    assert code == (1 if court["status"] == "FAIL" else 0) == rep["exit_code"]
    out = capsys.readouterr().out
    assert f"exit {code}" in out and re.search(rf"^C1\s+{court['status']}\s", out, re.M)


def test_a_damaged_committed_swing_exits_2(monkeypatch, tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text('{"frames": [{"joints": null}]}')
    monkeypatch.setattr(io, "COMMITTED_SWINGS", (str(bad),))
    assert v.main(["--real", "--sessions-dir", str(tmp_path / "none")]) == 2
    assert "damaged" in capsys.readouterr().err


def test_a_forbidden_json_path_stops_before_any_work(capsys):
    code = v.main(["--synthetic", "--json", str(io.REPO_ROOT / "data" / "raw" / "x.json")])
    assert code == 2
    captured = capsys.readouterr()
    assert "WriteRefused" in captured.err and "F1a" not in captured.out


def test_bad_arguments_exit_2():
    assert v.main(["--synthetic", "--seed-set", "-1"]) == 2
    assert v.main(["--nonsense"]) == 2


def test_smoke_prints_smoke_and_never_pass_or_fail(monkeypatch, capsys):
    monkeypatch.setattr(v, "SMOKE_SIZES", TINY)
    monkeypatch.setattr(sim, "PLANTED_DRAWS", 30)
    assert v.main(["--smoke"]) == 0
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if ln[:2] in ("F1", "F2", "F3", "F4", "F5", "F6") and "detail" not in ln]
    assert lines and all(ln.split()[1] == "SMOKE" for ln in lines)
    assert not re.search(r"^\S+\s+(PASS|FAIL)\s", out, re.M) and "[MOCK]" in out and "0 PASS, 0 FAIL" in out


def test_exit_code_summary_and_marginal_words():
    ok = v.share_check("X", "x", 19, 20, 0.95)
    assert ok.status == v.PASS and ok.marginal  # 95% sits within the 95% bar's marginal band (below 97.5%)
    assert not v.share_check("X", "x", 20, 20, 0.95).marginal
    bad = v.share_check("Y", "y", 17, 20, 0.90)
    assert bad.status == v.FAIL
    empty = v.share_check("Z", "z", 0, 0, 0.90)
    assert empty.status == v.FAIL and "not_a_result" in empty.numbers
    s = v.summary([ok, bad, empty])
    assert "FAILED: Y, Z" in s and "MARGINAL: X" in s


def test_a_small_version_of_f1_and_f2_on_one_mock_player(monkeypatch):
    monkeypatch.setattr(sim, "PLANTED_DRAWS", 100)
    run = v.run_player(424242, v.Sizes(players=1, learn=20, held=6, f1=2, f1_tries=6, fixes=0, mismatch=0, mirror=0,
                                       f4=0), noise=False)
    assert len(run["f1"]) >= 2
    for r in run["f1"]:
        assert r["clean"].verdict == INFEASIBLE and r["clean"].binding_joint == r["joint"]
    assert sum(r["clean"].verdict == FEASIBLE for r in run["held"]) >= 5


def test_f4_recovers_planted_powers_on_two_swings():
    c, _ = v.f4_check([7, 8], smoke=False)
    assert c.numbers["median"] <= 0.10 and "BY CONSTRUCTION" in c.value


def test_a_left_handed_mirror_gives_the_same_verdicts(monkeypatch):
    monkeypatch.setattr(sim, "PLANTED_DRAWS", 40)
    run = v.run_player(31337, v.Sizes(players=1, learn=10, held=2, f1=1, f1_tries=2, fixes=2, mismatch=0, mirror=1,
                                      f4=0), noise=False, mirror=True)
    assert run["mirror"]
    for a, b, why in run["mirror"]:
        assert b is not None and a.verdict == b.verdict and a.binding_joint == b.binding_joint, why


@pytest.mark.parametrize("value,bar,expect", [(0.95, 0.95, True), (0.974, 0.95, True), (0.98, 0.95, False),
                                              (0.90, 0.90, True), (0.949, 0.90, True), (0.95, 0.90, False)])
def test_marginal_band_for_a_percentage_bar(value, bar, expect):
    assert v.near_min_share(value, bar) is expect


def test_real_refuses_a_trial_session_by_name_and_exits_2(tmp_path, capsys):
    sessions = tmp_path / "sessions"
    (sessions / "2026-12-09-trial").mkdir(parents=True)
    code = v.main(["--real", "--session", "2026-12-09-trial", "--sessions-dir", str(sessions)])
    assert code == 2 and "trial" in capsys.readouterr().err


def test_bone_note_names_the_bone_that_changed_and_its_own_spread():
    from types import SimpleNamespace

    from physics.skeleton import BONES, R_EL, R_WR, racket_bones
    n = len(BONES) + len(racket_bones("R"))
    base = np.full((10, n), 0.3)
    k = list(BONES).index((R_EL, R_WR)) if (R_EL, R_WR) in BONES else list(BONES).index((R_WR, R_EL))
    base[:, k] = [0.25, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.35]  # median 0.3, spread 0.1 / 0.3
    base[:, n - 1] = np.nan  # a racket bone never seen is left out
    ghost = base.copy()
    ghost[4, k] = 0.3 * 1.08  # one frame 8% longer
    ghost[2, 0] = 0.3 * 1.03  # a smaller change elsewhere
    name, change, spread = v.bone_note(SimpleNamespace(bones=ghost), SimpleNamespace(bones=base), "R")
    assert name in ("R_EL-R_WR", "R_WR-R_EL")
    assert change == pytest.approx(8.0)
    assert spread == pytest.approx(100.0 * 0.1 / 0.3)
