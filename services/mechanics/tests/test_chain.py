"""The kinetic chain against a made-up swing with known joint rotations (M1 to M8, fast versions). Owner: aryan."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from mechanics import chain as ch
from mechanics import chain_sim as cs
from mechanics import io as mio
from mechanics.errors import ChainError
from mechanics.tests.conftest import UP


def _split_points(numbers: dict, truth: dict) -> np.ndarray:
    return np.array([float(numbers[f"part_pct.{p}"]) - truth["percent"][p] for p in ch.PARTS])


def test_m1_parts_sum_to_the_hand_speed_with_and_without_noise(nominal):
    clean = ch.chain_numbers(nominal["t"], nominal["C"], 0.0, UP, "R")
    assert float(clean["sum_error"]) <= 1e-9
    assert float(clean["lever_sum_error"]) <= 1e-9
    noise = np.random.default_rng(1).normal(size=(8,) + nominal["C"].shape) * ch.noise_scale()
    noisy = ch.chain_numbers(nominal["t"], nominal["C"][None] + noise, 0.0, UP, "R")
    assert noisy["sum_error"].shape == (8,)
    assert float(noisy["sum_error"].max()) <= 1e-9
    total = sum(noisy[f"part_mps.{p}"] for p in ch.PARTS)
    assert np.allclose(total, noisy["hand_speed_mps"], rtol=1e-9, atol=0)


def test_m2_each_share_within_3_points_of_the_truth_at_240_fps(nominal, swings):
    for q in [nominal["params"], *swings[:3]]:
        t = cs.frame_times(240.0, phase=0.37)
        got = ch.chain_numbers(t, ch.chain_joints(cs.joints_at(q, t), "R"), 0.0, UP, "R")
        assert np.abs(_split_points(got, cs.true_split(q))).max() <= 3.0


def test_m3_m4_peak_order_and_times(nominal):
    truth = cs.true_peaks(nominal["params"])
    clean = ch.chain_numbers(nominal["t"], nominal["C"], 0.0, UP, "R")
    assert ch.order_of({s: float(clean[f"peak_ms.{s}"]) for s in ch.SIGNALS}) == cs.true_order(nominal["params"])
    noise = np.random.default_rng(2).normal(size=(20,) + nominal["C"].shape) * ch.noise_scale()
    noisy = ch.chain_numbers(nominal["t"], nominal["C"][None] + noise, 0.0, UP, "R")
    right = [ch.order_of({s: float(noisy[f"peak_ms.{s}"][k]) for s in ch.SIGNALS}) == cs.true_order(nominal["params"])
             for k in range(20)]
    assert np.mean(right) >= 0.80
    for s in ch.SIGNALS:
        err = np.abs(noisy[f"peak_ms.{s}"] - 1000 * truth[s]["t_s"])
        assert float(np.median(err)) <= 8.0, s


def test_m5_sixty_frames_a_second_stays_within_10_points(nominal):
    t60 = nominal["t"][1::4]
    slow = ch.chain_numbers(t60, ch.chain_joints(cs.joints_at(nominal["params"], t60), "R"), 0.0, UP, "R")
    fast = ch.chain_numbers(nominal["t"], nominal["C"], 0.0, UP, "R")
    diff = [abs(float(slow[f"part_pct.{p}"] - fast[f"part_pct.{p}"])) for p in ch.PARTS]
    assert max(diff) <= 10.0


def test_m6_a_mirrored_left_hander_gives_the_same_contributions(nominal):
    rng = np.random.default_rng(3)
    t = nominal["t"]
    swing = cs.swing_file(nominal["params"], t, joints=cs.add_noise(nominal["J"], rng))
    left = cs.mirror_swing(swing)
    assert cs.mirror_swing(left)["frames"][5]["joints"] == swing["frames"][5]["joints"]  # twice gives it back
    a, b = ch.chain_input(swing), ch.chain_input(left)
    assert (a.hand, b.hand) == ("R", "L")
    na, nb = (ch.chain_numbers(i.t, i.C, i.t_contact, i.up, i.hand) for i in (a, b))
    for p in ch.PARTS:
        assert abs(float(na[f"part_mps.{p}"]) - float(nb[f"part_mps.{p}"])) <= 1e-9
        assert abs(float(na[f"part_pct.{p}"]) - float(nb[f"part_pct.{p}"])) <= 1e-9
    for s in ch.SIGNALS:  # the turn's sign is folded away, so the timing matches too
        assert abs(float(na[f"peak_ms.{s}"]) - float(nb[f"peak_ms.{s}"])) <= 1e-6


def test_m7_thinning_outside_the_contact_window_moves_shares_by_at_most_2_points(nominal):
    t = nominal["t"]
    keep = np.isin(t, cs.thinned(t))
    assert keep.sum() < len(t)
    full = ch.chain_numbers(t, nominal["C"], 0.0, UP, "R")
    thin = ch.chain_numbers(t[keep], nominal["C"][keep], 0.0, UP, "R")
    assert max(abs(float(thin[f"part_pct.{p}"] - full[f"part_pct.{p}"])) for p in ch.PARTS) <= 2.0


def test_frame_turn_gives_back_a_planted_rotation():
    w = np.array([0.3, -1.2, 2.0])
    a, b = np.array([0.2, 0.1, -0.05]), np.array([0.0, 0.5, 0.1])
    got = ch.frame_turn(a, np.cross(w, a), b, np.cross(w, b))
    assert np.allclose(got, w, atol=1e-12)


def test_swing_speed_misses_spin_about_the_bone():
    r = np.array([0.0, 0.3, 0.0])
    assert ch.swing_speed(r, np.cross(np.array([0.0, 5.0, 0.0]), r)) == pytest.approx(0.0, abs=1e-12)
    assert ch.swing_speed(r, np.cross(np.array([4.0, 0.0, 0.0]), r)) == pytest.approx(4.0)


def test_sequence_score_runs_from_minus_one_to_one():
    assert ch.sequence_score(np.array([1.0, 2.0, 3.0, 4.0, 5.0])) == pytest.approx(1.0)
    assert ch.sequence_score(np.array([5.0, 4.0, 3.0, 2.0, 1.0])) == pytest.approx(-1.0)


def test_racket_band_is_a_band_with_its_lower_edge_rigid(nominal):
    m = ch.chain_motion(nominal["t"], nominal["C"], 0.0, UP, "R")
    lower, upper = ch.racket_band(m)
    assert float(upper) > float(lower) > float(np.linalg.norm(m.v_w[m.contact]))
    rigid = ch.racket_band(m, replace(ch.DEFAULT, release_rad_s=(0.0, 0.0), reach_m=(0.45, 0.45)))
    assert float(rigid[0]) == pytest.approx(float(rigid[1]))


def test_the_report_is_labelled_and_never_gives_one_racket_number(nominal):
    swing = cs.swing_file(nominal["params"], nominal["t"])
    report = ch.chain_report(swing, settings=replace(ch.DEFAULT, draws=20))
    assert report["report_only"] is True and report["label"] == "MOCK"
    band = report["racket_head_speed_band"]
    assert band["label"] == "MOCK" and band["lower_mps"] < band["upper_mps"]
    assert band["assumed"]["label"] == "ASSUMED"
    assert report["contributions"]["forearm"]["sd_percent"] is not None
    text = ch.format_report(report)
    assert "[MOCK]" in text and "Never read this band as one number" in text
    assert max(len(line) for line in text.splitlines()) <= 120


def test_a_watch_roll_peak_is_found_on_the_same_fit():
    t = np.arange(-0.3, 0.2, 0.01) + 0.003
    rate = 1800.0 * np.exp(-0.5 * ((t + 0.012) / 0.03) ** 2)
    peak = ch.watch_peak({"t_s": t, "roll_rate_dps": rate, "roll_deg": None})
    assert abs(peak["t_ms"] + 12.0) < 2.0 and peak["sign"] == "+"


def test_m8_the_committed_real_swings_run_and_are_predicted():
    for rel in ("public/swings/swing_fh_over_rotation.json", "data/samples/swing_sample.json"):
        report = ch.chain_report(mio.read_swing(mio.REPO / rel), settings=replace(ch.DEFAULT, draws=5))
        assert report["label"] == "PREDICTED" and report["report_only"] is True
        assert report["sum_check"]["relative_error"] <= 1e-9


def test_bad_swings_say_what_is_wrong():
    with pytest.raises(ChainError, match="no frames"):
        ch.chain_input({"frames": []})
    with pytest.raises(ChainError, match="hand must be"):
        ch.chain_joints(np.zeros((3, 33, 3)), "X")
    few = cs.swing_file(cs.RIGID, cs.frame_times(240.0)[:5])
    with pytest.raises(ChainError):
        ch.chain_input(few)


def test_the_command_writes_only_where_told(tmp_path, nominal, capsys):
    path = tmp_path / "swing.json"
    path.write_text(json.dumps(cs.swing_file(nominal["params"], nominal["t"])))
    out = tmp_path / "out" / "chain.json"
    assert ch.main([str(path), "--draws", "5", "--json", str(out)]) == 0
    written = json.loads(out.read_text())
    assert written["report_only"] is True and written["label"] == "MOCK"
    assert "KINETIC CHAIN  [MOCK]" in capsys.readouterr().out
    (tmp_path / "bad.json").write_text("{")
    assert ch.main([str(tmp_path / "bad.json")]) == 2
