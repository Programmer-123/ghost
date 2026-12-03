"""The validate checks: population logic (O1, O5, O7, O8), O5 and O8 on real runs, parts, and --real. Owner: aryan."""

from __future__ import annotations

import math

import pytest

from onboarding import validate
from onboarding.bayes import MC
from onboarding.boot import NEVER, Boot
from onboarding.engine import Engine, make_setup
from onboarding import simulate
from onboarding.io import write_json

CAPS = {"camera": 0.5, "watch": 0.5, "both": 1.0}


def _record(i: int, m2: dict, null_m1: float = NEVER, o8: dict | None = None, o8_noise: dict | None = None) -> dict:
    none = {"computed": False, "m2_camera": "never by construction", "caps": CAPS, "trials": 12}
    orders = {p: ["normal", "slow"] for p in m2}
    return {"index": i, "standard": {"m2": m2, "m1_fixed": 36.0, "orders": orders, "mae_full": [0.05, 0.1],
                                     "df_certain_after_warmup": False, "o8": o8 or none},
            "null": {"m1_fixed": null_m1}, "watch-noise": {"o8": o8_noise or none}, "seconds": 1.0}


def _m2(fixed: float, df: float, rnd: float, dopt: float = 55.0) -> dict:
    return {"fixed": fixed, "random": rnd, "d-optimal": dopt, "decision-focused": df, validate.FAULTS_FIRST: fixed}


def _rows(records: list[dict]) -> dict[str, dict]:
    return {c["id"]: c for c in validate.population_checks(validate.population(records, 0))}


def test_o1_passes_only_on_the_stated_margin():
    good = [_record(i, _m2(100.0, 70.0, 90.0)) for i in range(100)]
    assert _rows(good)["O1"]["status"] == "PASS"
    same = [_record(i, _m2(100.0, 100.0, 90.0)) for i in range(100)]
    assert _rows(same)["O1"]["status"] == "FAIL"
    few = [_record(i, _m2(100.0, 70.0, 90.0)) for i in range(20)]
    assert _rows(few)["O1"]["status"] == "FAIL"


def test_o5_and_o7():
    recs = [_record(i, _m2(55.0, 36.0, 55.0, 36.0), null_m1=NEVER if i else 36.0) for i in range(100)]
    rows = _rows(recs)
    assert rows["O5"]["status"] == "PASS" and "99 of 100" in rows["O5"]["value"]
    assert rows["O7"]["status"] == "REPORT" and "the same for 100" in rows["O7"]["value"]


def test_o8_fails_when_no_saving_can_be_computed_and_passes_when_clear():
    rows = _rows([_record(i, _m2(55.0, 36.0, 55.0)) for i in range(100)])
    assert rows["O8a"]["status"] == rows["O8b"]["status"] == "FAIL"
    assert "never by construction for 100" in rows["O8a"]["value"]
    clear = {"computed": True, "saving": 18.0, "interval": [5.0, 30.0], "caps": CAPS, "trials": 12}
    flat = {"computed": True, "saving": 0.0, "interval": [-10.0, 12.0], "caps": CAPS, "trials": 12}
    rows = _rows([_record(i, _m2(55.0, 36.0, 55.0), o8=clear, o8_noise=flat) for i in range(100)])
    assert rows["O8a"]["status"] == rows["O8b"]["status"] == "PASS"


def test_the_camera_alone_is_never_by_construction():
    _, d1, d2 = simulate.player_days(1, per_block=12)
    out = validate.watch_saving(make_setup(d1, d2, shuffles=10), Boot(trials=100))
    assert not out["computed"] and out["m2_camera"] == "never by construction" and out["caps"] == CAPS


def test_m1_is_never_in_the_null_world():  # O5, small
    for i in range(2):
        _, d1, d2 = simulate.player_days(i, world="null", per_block=12)
        setup = make_setup(d1, d2, shuffles=200)
        assert math.isinf(validate.m1_point(Engine(setup), setup.blocks))


def test_parts_must_share_code_and_settings_and_cover_every_player(tmp_path):
    cfg = validate.config(2, 0, 19, MC(), Boot())
    write_json(tmp_path / "a.json", {"config": cfg, "records": [_record(0, _m2(55.0, 36.0, 55.0))]})
    write_json(tmp_path / "b.json", {"config": cfg, "records": [_record(1, _m2(55.0, 36.0, 55.0))]})
    got_cfg, records = validate.load_parts([str(tmp_path / "a.json"), str(tmp_path / "b.json")])
    assert got_cfg == cfg and [r["index"] for r in records] == [0, 1]
    assert math.isinf(records[0]["null"]["m1_fixed"])
    with pytest.raises(validate.ValidateError):
        validate.load_parts([str(tmp_path / "a.json")])
    write_json(tmp_path / "c.json", {"config": {**cfg, "seed": 9}, "records": []})
    with pytest.raises(validate.ValidateError):
        validate.load_parts([str(tmp_path / "a.json"), str(tmp_path / "c.json")])


def test_real_says_no_session_exists_and_exits_0(monkeypatch, capsys):
    monkeypatch.setattr(validate, "real_sessions", lambda: [])
    assert validate.main(["--real"]) == 0
    assert "no court session with a hit table exists yet" in capsys.readouterr().out
