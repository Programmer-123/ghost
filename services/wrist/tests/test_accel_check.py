"""wrist/accel_check.py: accelerometer-only watch exports. Every recording and sound here is MOCK, made up
in the test, never real data."""

from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd
import pytest

from wrist.accel_check import (
    ACCEL_NAMES,
    find_impacts,
    load_accel,
    peak_before,
    sync_clip,
    threshold_rule,
)

FS = 100.0
T0 = 1_797_000_000.0  # MOCK watch start, unix seconds


def mock_recording(impacts: list[float], peaks: list[float], seconds: float = 60.0, seed: int = 0):
    """MOCK accelerometer: noise around 1 g, a wind-up to each peak, then a jump at the impact sample."""
    rng = np.random.default_rng(seed)
    t = T0 + np.arange(0.0, seconds, 1.0 / FS)
    a = rng.normal(0.0, 0.05, (t.size, 3))
    a[:, 2] += 1.0
    for ti, pk in zip(impacts, peaks):
        i = int(round((ti - T0) * FS))
        for k in range(1, 11):
            a[i - k, 0] = -pk * (1 - (k - 1) / 10)
        a[i, 0] = 1.5 * pk  # the impact sample itself is the largest; the peak must leave it out
    return t, a


def test_load_accel_reads_a_folder_and_a_zip(tmp_path):
    df = pd.DataFrame({"time": (T0 + np.arange(5) / FS) * 1e9, "seconds_elapsed": np.arange(5) / FS,
                       "z": [1.0] * 5, "y": [0.0] * 5, "x": [0.5] * 5})
    folder = tmp_path / "export"
    folder.mkdir()
    df.to_csv(folder / ACCEL_NAMES[0], index=False)
    t, a = load_accel(folder)
    assert t[0] == pytest.approx(T0) and a.shape == (5, 3) and a[0, 0] == 0.5
    zpath = tmp_path / "export.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.write(folder / ACCEL_NAMES[0], f"2026-12-11_14-47-47/{ACCEL_NAMES[0]}")
    t2, a2 = load_accel(zpath)
    assert np.allclose(t, t2) and np.allclose(a, a2)
    empty = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty, "w") as z:
        z.writestr("HeartRate.csv", "time,bpm\n")
    with pytest.raises(FileNotFoundError):
        load_accel(empty)


def test_impacts_are_found_on_the_impact_sample_and_the_peak_leaves_it_out():
    times = [T0 + 5.0, T0 + 12.0, T0 + 20.5]
    t, a = mock_recording(times, [30.0, 15.0, 33.0])
    imp = find_impacts(t, a)
    assert imp.fs_hz == pytest.approx(FS)
    assert np.allclose(imp.t, times, atol=0.5 / FS)
    peaks = [peak_before(t, a, x, imp.fs_hz) for x in imp.t]
    assert peaks == pytest.approx([30.0, 15.0, 33.0], abs=0.2)


def _mock_clip(n_hits: int = 12, offset: float = 0.62, delay: float = 0.017, seed: int = 1):
    """MOCK clip: hits every 6 s with a wall sound 0.11 s after each racket sound, and one clap first."""
    rng = np.random.default_rng(seed)
    hits_clip = 10.0 + 6.0 * np.arange(n_hits)  # when the racket meets the ball, clip seconds
    clap_clip = 4.0
    impacts_rel = np.concatenate([[clap_clip], hits_clip]) + offset  # the watch feels them, offset clock
    racket = hits_clip + delay + rng.normal(0.0, 0.0015, n_hits)
    onsets = list(racket) + list(racket + 0.11) + [clap_clip + delay]
    labels = ["racket"] * n_hits + ["wall"] * n_hits + ["unknown"]
    return onsets, labels, impacts_rel, hits_clip, offset, delay


def test_sync_recovers_the_offset_and_checks_the_clap_outside_the_fit():
    onsets, labels, impacts_rel, hits, offset, delay = _mock_clip()
    s = sync_clip(onsets, labels, impacts_rel, delay)
    assert s["fit"].offset_s == pytest.approx(offset, abs=0.002)
    assert len(s["pairs"]) == len(hits)
    assert all(p["sound_label"] == "racket" for p in s["pairs"])
    assert s["rms_ms"] < 3.0
    assert len(s["claps"]) == 1 and abs(s["claps"][0]["residual_ms"]) < 3.0
    assert s["unmatched_impacts"] == []


def test_a_racket_sound_the_labeller_called_wall_still_pairs_and_wall_sounds_never_win():
    onsets, labels, impacts_rel, hits, offset, delay = _mock_clip()
    labels = list(labels)
    labels[3] = labels[7] = "wall"  # two racket sounds mislabelled
    s = sync_clip(onsets, labels, impacts_rel, delay)
    assert s["fit"].offset_s == pytest.approx(offset, abs=0.002)
    assert len(s["pairs"]) == len(hits)
    assert sum(p["sound_label"] == "wall" for p in s["pairs"]) == 2


def test_a_swing_with_no_sound_after_it_is_not_taken_for_a_clap():
    onsets, labels, impacts_rel, hits, offset, delay = _mock_clip()
    # the last hit's wall sound is missing: by sound alone it looks like a clap
    last_wall = len(hits) * 2 - 1
    onsets = onsets[:last_wall] + onsets[last_wall + 1:]
    labels = labels[:last_wall] + labels[last_wall + 1:]
    swings = impacts_rel[1:]  # every impact but the clap had a swing's peak before it
    s = sync_clip(onsets, labels, impacts_rel, delay, swings_rel_s=swings)
    assert len(s["claps"]) == 1
    assert len(s["pairs"]) == len(hits)


def test_threshold_rule_counts_each_block_and_marks_the_ones_it_was_set_on():
    r = threshold_rule({"normal1": [30.0, 32.0, 31.0], "fault-roll": [15.0, 14.0], "normal2": [34.0, 22.0]},
                       "normal1", "fault-roll")
    assert r["threshold_g"] == pytest.approx((31.0 + 14.5) / 2)
    assert r["blocks"]["fault-roll"]["below"] == 2 and r["blocks"]["normal1"]["below"] == 0
    assert r["blocks"]["normal2"] == {"swings": 2, "below": 1, "median_g": 28.0, "min_g": 22.0, "max_g": 34.0,
                                      "set_on": False}
    with pytest.raises(ValueError):
        threshold_rule({"normal1": [30.0]}, "normal1", "fault-roll")
