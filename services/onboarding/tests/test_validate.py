"""The validate checks: population logic (O1, O5, O7), small O5 and O2 runs, seed sets and --real. Owner: aryan."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from onboarding import simulate, validate
from onboarding.boot import NEVER
from onboarding.engine import Engine, make_setup
from onboarding.io import OnboardingIOError, real_sessions


def _record(i: int, m2: dict, null_m1: float = NEVER, blocks: dict | None = None) -> dict:
    orders = {p: ["normal", "slow"] for p in m2}
    blocks = blocks or {p: (None if math.isinf(v) else 2) for p, v in m2.items()}
    return {"index": i, "standard": {"m2": m2, "m2_blocks": blocks, "m1_fixed": 36.0, "orders": orders,
                                     "mae_full": [0.05, 0.1], "average_mae_full": [0.2, 0.3],
                                     "n_after_blocks_fixed": [18, 36, 55], "gate_route": "verdicts",
                                     "df_certain_after_warmup": False},
            "null": {"m1_fixed": null_m1}, "seconds": 1.0}


def _m2(fixed: float, df: float, rnd: float, dopt: float = 55.0) -> dict:
    return {"fixed": fixed, "random": rnd, "d-optimal": dopt, "decision-focused": df}


def _rows(records: list[dict]) -> dict[str, validate.Check]:
    return {c.id: c for c in validate.population_checks(validate.population(records, 0))}


def test_o1_passes_only_on_the_stated_margin():
    good = [_record(i, _m2(100.0, 70.0, 90.0)) for i in range(100)]
    assert _rows(good)["O1"].status == "PASS"
    edge = [_record(i, _m2(100.0, 75.0, 90.0)) for i in range(100)]
    assert _rows(edge)["O1"].status == "PASS" and _rows(edge)["O1"].marginal
    same = [_record(i, _m2(100.0, 100.0, 90.0)) for i in range(100)]
    assert _rows(same)["O1"].status == "FAIL"
    few = [_record(i, _m2(100.0, 70.0, 90.0)) for i in range(20)]
    assert _rows(few)["O1"].status == "FAIL"
    worse = [_record(i, _m2(100.0, 70.0, 60.0 if i < 25 else 90.0)) for i in range(100)]
    assert _rows(worse)["O1"].status == "FAIL"  # not worse than random in only 75%


def test_r1_prints_blocks_to_m2_and_never_is_never_averaged():
    recs = [_record(i, _m2(36.0, 36.0 if i else NEVER, 55.0)) for i in range(100)]
    rows = _rows(recs)
    assert "fixed: 2: 100" in rows["R1"].value and "never: 1" in rows["R1"].value
    assert "M2 at the warm-up alone (the same block, so the same answer, for every order): 0 of 100" in " ".join(
        rows["R1"].value.split())
    assert rows["R1"].status == "REPORT"
    r2 = " ".join(rows["R2"].value.split())
    assert "no measurement error" in r2 and "0.25 deg/deg roll" in r2 and "ball noise sd 1 m/s" in r2


def test_o5_and_o7():
    recs = [_record(i, _m2(55.0, 36.0, 55.0, 36.0), null_m1=NEVER if i else 36.0) for i in range(100)]
    rows = _rows(recs)
    assert rows["O5"].status == "PASS" and "99 of 100" in rows["O5"].value
    assert rows["O7"].status == "REPORT" and "the same for 100" in rows["O7"].value
    recs = [_record(i, _m2(55.0, 36.0, 55.0), null_m1=NEVER if i > 5 else 36.0) for i in range(100)]
    assert _rows(recs)["O5"].status == "FAIL"  # 94 of 100


def test_m1_is_never_in_the_null_world():  # O5, small
    for i in range(2):
        _, d1, d2 = simulate.player_days(i, world="null", per_block=12)
        setup = make_setup(d1, d2, shuffles=200)
        assert math.isinf(validate.m1_point(Engine(setup), setup.blocks))


def test_o2_small_and_its_standard_error():
    rows = validate.o2_check(configs=2, seed=3, outer=4000, inner=256, now=50_000)
    o2 = rows[0]
    assert o2.id == "O2" and o2.status in ("PASS", "FAIL") and len(o2.numbers["setups"]) == 2
    assert all(r["monte_carlo_se_bits"] > 0 for r in o2.numbers["setups"])


def test_seed_sets_move_every_seed_and_set_0_is_the_snapshot():
    s0, s1 = validate.seed_set(0), validate.seed_set(1)
    assert (s0.sim, s0.policy_offset, s0.o2, s0.o3, s0.synthetic, s0.players) == (0, 0, 0, 0, 0, 0)
    assert s0.boot == 20261205
    assert all(getattr(s0, f) != getattr(s1, f) for f in ("sim", "policy_offset", "o2", "o3", "synthetic", "boot"))
    with pytest.raises(validate.ValidateError):
        validate.seed_set(-1)


def test_exit_codes_and_marginal_marks():
    ok = validate.Check("X", "x", "1", "<= 2", "PASS")
    nr = validate.Check("C1", "x", "NOT RUN", "b", "NOT RUN")
    bad = validate.Check("Y", "y", "3", "<= 2", "FAIL")
    assert validate.exit_code([ok], real=False) == 0 and validate.exit_code([ok, bad], real=False) == 1
    assert validate.exit_code([nr], real=True) == 3 and validate.exit_code([ok], real=True) == 0
    assert validate.near_max(19.0, 20.0) and not validate.near_max(17.0, 20.0)
    assert validate.near_min_share(0.96, 0.95) and not validate.near_min_share(0.98, 0.95)
    assert all(len(t) <= 120 for t in validate.Check("Z", "w " * 200, "v " * 200, "b", "PASS").text())


def test_court_verdict_never_counts_as_infinitely_many_hits():
    assert validate.court_verdict(36, 55) == "PASS"
    assert validate.court_verdict(36, "never") == "PASS"
    assert validate.court_verdict(55, 55) == "FAIL" and validate.court_verdict("never", 36) == "FAIL"
    assert validate.court_verdict("never", "never") == "UNDECIDED"


def test_court_minimum_counts_usable_hits_and_blocks():
    _, d1, d2 = simulate.player_days(0, per_block=12)
    tc, hc = validate.usable_counts(d1), validate.usable_counts(d2)
    assert tc["hits"] == 120 and tc["usable_hits"] < tc["hits"] and tc["blocks"] == 10
    assert validate.court_ready(tc, hc)[0]
    short = simulate.play_day(simulate.draw_player(0), blocks=("normal", "slow", "hard"), per_block=12)
    ready, missing = validate.court_ready(validate.usable_counts(short), hc)
    assert not ready and "3 of 3 blocks" in missing[0]


def test_real_with_no_session_is_not_run_and_exits_3(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(validate, "real_sessions", lambda: [])
    assert validate.main(["--real", "--json", str(tmp_path / "r.json")]) == 3
    out = capsys.readouterr().out
    assert "NOT RUN" in out and "0 of 0 usable hits" in out and "exit 3" in out and "[no numbers]" in out
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["label"] is None and report["checks"][0]["label"] == "no numbers"  # never MEASURED with no numbers


def test_one_data_session_is_counted_as_the_training_day(monkeypatch, capsys):
    _, d1, _ = simulate.player_days(0, per_block=12)
    monkeypatch.setattr(validate, "real_sessions", lambda: ["2026-12-08-data1"])
    monkeypatch.setattr(validate, "load_session", lambda name: d1)
    assert validate.main(["--real"]) == 3
    out = " ".join(capsys.readouterr().out.split())
    tc = validate.usable_counts(d1)
    assert f"training day {d1.session}: {tc['usable_hits']} of {tc['hits']} hits usable" in out
    assert "held-out day: none, so 0 of 0" in out and "[MOCK]" in out and "exit 3" in out


def _short_warmup_days():
    """Simulated player 0's two days, the training day's warm-up cut to one hit (MOCK stand-ins; the reviewer's
    probe): every other part of the court minimum is met."""
    from coach.hits import HitTable

    _, d1, d2 = simulate.player_days(0, per_block=12)
    keep, seen = [], 0
    for r in d1.rows:
        if r["block"] == "normal":
            seen += 1
            if seen > 1:
                continue
        keep.append(r)
    short = HitTable(session="2026-12-08-data1", rows=keep, source=d1.source, mock=True, geometry=d1.geometry,
                     geometry_label=d1.geometry_label, player=d1.player)
    return {"2026-12-08-data1": short, "2026-12-08-data2": d2}


def test_a_warm_up_with_fewer_than_two_usable_hits_is_not_run_and_exits_3(monkeypatch, capsys):
    days = _short_warmup_days()
    tc = validate.usable_counts(days["2026-12-08-data1"])
    assert tc["warmup"] == "normal" and tc["warmup_usable_hits"] <= 1 and tc["usable_blocks"] >= 4
    ready, missing = validate.court_ready(tc, validate.usable_counts(days["2026-12-08-data2"]))
    assert not ready and "warm-up" in missing[0]
    monkeypatch.setattr(validate, "load_session", lambda name: days[name])
    assert validate.main(["--real", "--session", "2026-12-08-data1", "--test-session", "2026-12-08-data2"]) == 3
    out = capsys.readouterr().out
    assert "NOT RUN" in out and "warm-up (normal)" in out and "exit 3" in out


def test_an_error_inside_the_court_path_exits_2_never_1(monkeypatch, capsys):
    """BayesError and ModelDataError are ValueErrors: an input the court path stops on is an error, not a verdict."""
    from model.data import ModelDataError
    from onboarding.bayes import BayesError

    for err in (BayesError("the warm-up block needs at least two clean drives"), ModelDataError("no rows")):
        def boom(*a, err=err, **k):
            raise err
        monkeypatch.setattr(validate, "court_check", boom)
        assert validate.main(["--real", "--session", "2026-12-08-data1", "--test-session", "2026-12-08-data2"]) == 2
        assert type(err).__name__ in capsys.readouterr().err


def test_real_never_reads_a_trial_session(tmp_path):
    for name in ("2026-12-09-trial", "2026-12-05-data1", "2026-12-06-data2", "dryrun-trial"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "hits.parquet").write_bytes(b"")
    assert real_sessions(tmp_path) == ["2026-12-05-data1", "2026-12-06-data2"]
    args = SimpleNamespace(session="2026-12-09-trial", test_session="2026-12-05-data1")
    with pytest.raises(OnboardingIOError):
        validate.court_pair(args)
    with pytest.raises(OnboardingIOError):
        real_sessions(tmp_path, role="trial")


def test_the_court_path_runs_end_to_end_on_stand_in_days(monkeypatch):
    """The ready path (never run on a real session in this build), fed simulated days in place of real ones."""
    _, d1, d2 = simulate.player_days(0, per_block=12)
    days = {"2026-12-08-data1": d1, "2026-12-08-data2": d2}
    monkeypatch.setattr(validate, "load_session", lambda name: days[name])
    monkeypatch.setattr(validate, "session_setup", lambda a, b: make_setup(days[a], days[b], shuffles=20))
    check, extra = validate.court_check(("2026-12-08-data1", "2026-12-08-data2"), list(days),
                                        validate.Boot(trials=100, blocks=50, gate=0),
                                        validate.MC(designs=2, outer=4, inner=64, now=1024))
    assert check.status in ("PASS", "FAIL", "UNDECIDED") and check.label == "MOCK"  # stand-in days are simulated
    assert "MOCK for one player" in check.value or "UNDECIDED" in check.value
    assert "MEASURED" not in check.value
    assert "usable" in check.value and "replay" in extra


def test_the_planted_numbers_are_printed_assumed_with_the_easy_world_note():
    a = validate.assumed()
    text = " ".join(" ".join(validate.assumed_lines(a)).split())
    for bit in ("0.25 deg/deg roll", "40 deg/m hand vs front foot", "10 deg/m contact height",
                "0.15 deg/deg shoulder turn", "ball noise sd 1 m/s speed, 0.6 deg elevation, 0.6 deg direction",
                "slow hand_speed_mps -2.5", "early hand_vs_front_foot_m +0.15", "open forearm_roll_deg -15",
                "big-turn shoulder_turn_deg +15", "no measurement error", "easy"):
        assert bit in text, bit
    assert a["planted"]["feature_measurement_error"] == "none" and a["label"] == "ASSUMED"


def test_zero_width_population_intervals_are_marked():
    recs = [_record(i, _m2(36.0, 36.0, 55.0), null_m1=NEVER) for i in range(100)]
    rows = _rows(recs)
    o1 = " ".join(rows["O1"].value.split())
    assert "ratio 1.00 (90% interval 1.00 to 1.00, zero width)" in o1
    assert "36.0 (90% interval 36.0 to 36.0, zero width)" in o1
    assert "100% to 100%, zero width" in " ".join(rows["O5"].value.split())
    assert validate._iv("18", "36") == "18 to 36"
