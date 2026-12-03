"""secondcam.validate: a small fast run of every known-answer check, and the bars on one made-up recording."""

from __future__ import annotations

import json

import numpy as np

from secondcam import synth
from secondcam.hometest import run
from secondcam.validate import Check, format_checks, hard_room, main, random_take, real, synthetic


def test_a_small_run_of_every_synthetic_check_passes():
    checks = synthetic(n=2, seed=1)
    assert [c.id for c in checks] == [f"H{i}" for i in range(1, 13)]
    assert {c.id for c in checks if c.verdict == "REPORT"} == {"H9", "H11"}
    assert [c.id for c in checks if c.verdict == "FAIL"] == []
    assert all(c.label == "MOCK" and c.bar and c.value for c in checks)
    text = format_checks(checks)
    assert "12 checks, 0 failed" in text and "MOCK:" in text


def test_the_same_seed_gives_the_same_take_and_the_planted_truth_adds_up():
    a, b = random_take(np.random.default_rng(3)), random_take(np.random.default_rng(3))
    assert np.array_equal(a.main.samples, b.main.samples) and np.array_equal(a.second.samples, b.second.samples)
    assert a.start_b == b.start_b and a.drift_ppm == b.drift_ppm
    # A clap made at true time c is heard at c + da on the phone and at (1 + d)(c - start_b + db) on the other.
    c = float(a.claps[0])
    on_phone, on_second = c + a.da_m / 343.0, (1 + a.d) * (c - a.start_b + a.db_m / 343.0)
    assert abs(on_second - (on_phone + a.offset_at(on_phone, heard=True))) < 2e-7
    room = hard_room(np.random.default_rng(0))
    assert 2 <= len(room.echoes) <= 4 and room.level == 0.25


def test_the_real_checks_read_the_bars_from_one_recording(tmp_path):
    k = synth.take()
    synth.write(k, tmp_path)
    checks = real(run([tmp_path], main_distance_m=2.0, second_distance_m=3.0, video_check=True,
                      pose_fn=synth.pose_fn(k)))
    by_id = {c.id: c for c in checks}
    assert [by_id[i].verdict for i in ("R1", "R2", "R3")] == ["PASS", "PASS", "PASS"]
    assert by_id["R4"].verdict == "REPORT" and "not measured" in by_id["R4"].value
    assert by_id["R6"].verdict == "REPORT" and "no watch files" in by_id["R6"].value
    assert by_id["R7"].verdict == "REPORT" and "frames" in by_id["R7"].value
    assert all(c.label == "MOCK" for c in checks)  # made-up sound never reads as MEASURED


def test_a_recording_that_does_not_tie_fails_r1_with_the_reason(tmp_path):
    synth.write(synth.take(heard_b=[0, 5]), tmp_path)
    checks = real(run([tmp_path]))
    assert [c.id for c in checks] == ["R1"] and checks[0].verdict == "FAIL" and "sharp impacts" in checks[0].value
    assert "1 checks, 1 failed: R1" in format_checks(checks)


def test_the_command_runs_on_a_folder_and_writes_json(tmp_path, capsys):
    synth.write(synth.take(), tmp_path / "take")
    out = tmp_path / "checks.json"
    assert main(["--real", str(tmp_path / "take"), "--json", str(out)]) == 0
    assert "R1  PASS" in capsys.readouterr().out
    data = json.loads(out.read_text())
    assert data["report_only"] is True and data["checks"][0]["id"] == "R1"
    (tmp_path / "empty").mkdir()
    assert main(["--real", str(tmp_path / "empty")]) == 2


def test_a_failed_check_makes_the_command_exit_1(tmp_path, capsys):
    synth.write(synth.take(heard_b=[0, 5]), tmp_path)
    assert main(["--real", str(tmp_path)]) == 1
    assert "FAIL" in capsys.readouterr().out
    assert Check("X1", "what", "value", "bar", "FAIL").label == "MOCK"
