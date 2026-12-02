"""reference.speed_split: the log split adds up, its 80% ranges, and flat-topped watch readings left out."""

from __future__ import annotations

import json
import math
import re

import numpy as np
import pytest

import coach.hits as hits_module
import reference.rows as rows_module
from coach.hits import REPO_ROOT
from reference.speed_split import FLAT_TOL, flat_topped, main, speed_split, write_results
from reference.tests.helpers import rows_with


def spread(n: int, mean: float, step: float = 0.01) -> list[float]:
    """n values with exactly this mean, `step` of it apart, one largest."""
    return [mean * (1 + step * (i - (n - 1) / 2)) for i in range(n)]


def you_and_ref(speed_ratio: float, rot_ratio: float, n_you: int = 10, n_ref: int = 11):
    you = rows_with(n_you, player="player1", block="Normal-1", speed_launch_mps=spread(n_you, 40.0),
                    peak_rot_dps=spread(n_you, 2000.0))
    ref = rows_with(n_ref, speed_launch_mps=spread(n_ref, 40.0 * speed_ratio), peak_rot_dps=spread(n_ref, 2000.0 * rot_ratio))
    return you, ref


def test_the_split_adds_up_on_a_known_answer():
    you, ref = you_and_ref(1.1, 1.1)
    out = speed_split(you, ref)
    assert out["result"] == "split" and out["groups"] == {"you": 10, "reference": 11}
    assert out["total"]["value"] == pytest.approx(math.log(1.1))
    assert out["turn"]["value"] == pytest.approx(math.log(1.1))
    assert out["remainder"]["value"] == pytest.approx(0.0, abs=1e-12)
    assert out["share_turn"]["value"] == pytest.approx(1.0)
    assert out["total"]["value"] == pytest.approx(out["turn"]["value"] + out["remainder"]["value"])
    assert out["left_out_flat_topped"]["count"] == 0


def test_a_gap_with_the_same_turn_rate_is_all_remainder():
    you, ref = you_and_ref(1.1, 1.0)
    out = speed_split(you, ref)
    assert out["turn"]["value"] == pytest.approx(0.0, abs=1e-12)
    assert out["remainder"]["value"] == pytest.approx(math.log(1.1))
    assert out["share_turn"]["value"] == pytest.approx(0.0, abs=1e-12)


def test_each_number_has_an_80_percent_range_around_it():
    rng = np.random.default_rng(3)
    you = rows_with(25, player="player1", block="Normal-1", speed_launch_mps=list(rng.normal(40, 2, 25)),
                    peak_rot_dps=list(rng.normal(1900, 120, 25)))
    ref = rows_with(25, speed_launch_mps=list(rng.normal(46, 2, 25)), peak_rot_dps=list(rng.normal(2300, 120, 25)))
    out = speed_split(you, ref)
    for key in ("total", "turn", "remainder", "share_turn"):
        lo, hi = out[key]["range80"]
        assert lo < out[key]["value"] < hi, key
    assert out["total"]["range80"][0] > 0  # a clear gap: the reference hits harder
    assert out["range"].startswith("80%")
    assert speed_split(you, ref) == speed_split(you, ref)  # a fixed seed: the same numbers every run


def test_flat_topped_watch_readings_are_counted_and_left_out():
    you, ref = you_and_ref(1.1, 1.1)
    top = max(r["peak_rot_dps"] for r in ref)
    for r in ref[:2]:
        r["peak_rot_dps"] = top * 1.05  # two at one ceiling: the sensor's limit
    ref[2]["peak_rot_dps"] = top * 1.05 * (1 - FLAT_TOL / 2)  # within 0.3% of it
    assert flat_topped(you + ref) == {ref[0]["hit_id"], ref[1]["hit_id"], ref[2]["hit_id"]}
    out = speed_split(you, ref)
    assert out["left_out_flat_topped"] == {"count": 3, "you": 0, "reference": 3, "rule": out["left_out_flat_topped"]["rule"]}
    assert out["groups"]["reference"] == 8 and ref[0]["hit_id"] not in out["hits"]["reference"]
    # One swing at the top is just the fastest swing.
    assert flat_topped(you_and_ref(1.1, 1.1)[1]) == set()
    assert flat_topped([]) == set()


def test_a_caller_can_say_which_hits_flat_topped():
    you, ref = you_and_ref(1.1, 1.1)
    out = speed_split(you, ref, flat={you[0]["hit_id"]})
    assert out["left_out_flat_topped"]["you"] == 1 and out["groups"]["you"] == 9


def test_too_few_hits_and_missing_numbers_are_said():
    you, ref = you_and_ref(1.1, 1.1, n_you=6)
    you[0]["peak_rot_dps"] = None
    you[1]["speed_launch_mps"] = float("nan")
    you[2]["clean"] = False
    out = speed_split(you, ref)
    assert out["result"] == "not enough hits" and "3 of yours" in out["why"] and "5 each needed" in out["why"]
    assert out["left_out_missing"] == {"you": 2, "reference": 0}
    assert "total" not in out


def test_no_share_when_there_is_no_gap_to_split():
    rng = np.random.default_rng(8)
    you = rows_with(12, player="player1", block="Normal-1", speed_launch_mps=list(rng.normal(44, 3, 12)),
                    peak_rot_dps=list(rng.normal(2000, 150, 12)))
    ref = rows_with(12, speed_launch_mps=list(rng.normal(44, 3, 12)), peak_rot_dps=list(rng.normal(2100, 150, 12)))
    out = speed_split(you, ref)
    lo, hi = out["total"]["range80"]
    assert lo < 0 < hi
    assert out["share_turn"] is None and "includes zero" in out["share_why"]


def test_reference_rows_never_count_as_yours():
    you, ref = you_and_ref(1.1, 1.1)
    out = speed_split(you + ref, ref)
    assert out["groups"]["you"] == 10


def test_the_flat_top_rule_is_the_bench_reports():
    text = (REPO_ROOT / "scripts" / "bench_report.py").read_text(encoding="utf-8")
    m = re.search(r"^FLAT_TOL = ([0-9.]+)", text, flags=re.M)
    assert m and float(m.group(1)) == FLAT_TOL


def test_results_keep_everything_else(tmp_path):
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"c1": {"x": 1}, "reference": {"other": 2}}), encoding="utf-8")
    write_results({"label": "MEASURED", "result": "split"}, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["c1"] == {"x": 1} and data["reference"]["other"] == 2
    assert data["reference"]["speed_split"]["result"] == "split"
    fresh = tmp_path / "new.json"
    write_results({"label": "MEASURED"}, fresh)
    assert json.loads(fresh.read_text(encoding="utf-8")) == {"reference": {"speed_split": {"label": "MEASURED"}}}


def test_the_command_runs_on_mock_and_never_writes_it(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hits_module, "PROCESSED_SESSIONS", tmp_path / "none")
    monkeypatch.setattr(rows_module, "PROCESSED_SESSIONS", tmp_path / "none")
    monkeypatch.delenv("GHOST_SESSION", raising=False)
    results = tmp_path / "results.json"
    assert main(["--results", str(results)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["label"] == "MOCK" and printed["result"] == "split"
    assert main(["--results", str(results), "--write"]) == 2
    assert "MOCK" in capsys.readouterr().err and not results.exists()
