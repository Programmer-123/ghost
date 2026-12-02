"""services/sync (claim C3) on synthetic clocks: MOCK data only, no real recordings, no API."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from acoustic.synth import court_audio
from sync.clap_check import clap_check
from sync.clocks import SyncFitError, coarse_offset, fit_clocks
from sync.fallback import forearm_speed_dps, motion_offset
from sync.interp import watch_at
from sync.run import main, sync_files
from sync.synth import (clap_pose, event_times, forearm_pose, swing_gyro_recording, watch_recording,
                        write_export)
from sync.watch import export_start_unix_s, watch_events

SEEDS = range(40)


def true_watch(s: dict, t: float | np.ndarray) -> float | np.ndarray:
    return s["offset_s"] + (1 + s["drift_ppm"] * 1e-6) * np.asarray(t)


def fitted(seed: int, guess_error_s: float = 2.5) -> tuple[dict, dict]:
    s = event_times(seed=seed)
    guess = s["offset_s"] + np.random.default_rng(100 + seed).uniform(-guess_error_s, guess_error_s)
    return s, fit_clocks(s["phone_onsets_s"] - s["sound_delay_s"], s["watch_s"], guess=guess)


def test_offset_within_1_ms_and_drift_within_5_ppm_over_40_sessions() -> None:
    """The spec: 30 ppm drift, 2 ms timing noise, missing and false events on both sides."""
    for seed in SEEDS:
        s, r = fitted(seed)
        f = r["fit"]
        assert f.drift_fitted
        assert abs(f.drift_ppm - s["drift_ppm"]) < 5.0, seed
        # The offset where the fit pins it: the middle of the events.
        assert abs(f.offset_mid_s - (true_watch(s, f.x_mean) - f.x_mean)) < 0.001, seed
        # At phone second 0 it also carries the drift's uncertainty, and the stated uncertainty covers it.
        assert abs(f.offset_s - s["offset_s"]) < 3 * f.offset_unc_s, seed
        assert f.n <= s["n_paired_possible"] + 1 and r["rms_ms"] < 3.0


def test_stated_uncertainty_covers_the_mapping_at_the_ends() -> None:
    for seed in SEEDS:
        s, r = fitted(seed)
        f = r["fit"]
        for t in (s["true_s"][0], s["true_s"][-1]):
            assert abs(f.to_watch(t) - true_watch(s, t)) < 3 * f.line_unc_s(t), seed


def test_the_coarse_match_needs_no_guess_and_reports_the_runner_up() -> None:
    s = event_times(seed=7)
    phone = s["phone_onsets_s"] - s["sound_delay_s"]
    c = coarse_offset(phone, s["watch_s"], guess=0.0, window=None)
    assert abs(c["offset_s"] - s["offset_s"]) < 0.025 and not c["ambiguous"]
    assert c["count"] > 5 * c["runner_up_count"]
    r = fit_clocks(phone, s["watch_s"], window=None)
    assert abs(r["fit"].drift_ppm - 30.0) < 5.0


def test_evenly_spaced_events_are_flagged_as_ambiguous() -> None:
    """Every gap the same: any whole number of gaps lines up as well, so the match cannot be trusted."""
    phone = np.arange(10.0, 70.0, 2.0)
    watch = phone + 5.0
    c = coarse_offset(phone, watch, guess=5.5, window=3.0)
    assert c["ambiguous"]


def test_a_short_recording_holds_the_drift_and_says_so() -> None:
    s = event_times(n=8, span_s=30.0, seed=3, missing=0.0, false=0.0)
    r = fit_clocks(s["phone_onsets_s"] - s["sound_delay_s"], s["watch_s"], guess=s["offset_s"])
    f = r["fit"]
    assert not f.drift_fitted and f.drift_ppm == 0.0 and f.drift_unc_ppm == 50.0
    assert f.line_unc_s(f.x_mean + 100) > f.line_unc_s(f.x_mean)
    assert abs(f.offset_mid_s - (true_watch(s, f.x_mean) - f.x_mean)) < 0.003


def test_too_few_events_refuse_to_fit() -> None:
    with pytest.raises(SyncFitError):
        fit_clocks([1.0, 5.0], [3.0, 7.0], guess=2.0)
    with pytest.raises(SyncFitError):
        fit_clocks([1.0, 5.0, 9.0], [], guess=2.0)


def test_watch_knocks_are_timed_finer_than_one_sample() -> None:
    rng = np.random.default_rng(3)
    starts = np.cumsum(rng.uniform(1.5, 4.0, 60))
    rec = watch_recording(starts, kinds=["swing"] * 50 + ["still"] * 10, seed=1)
    ev = watch_events(rec)
    assert len(ev) == 60
    t = np.array([e.t for e in ev])
    err = t - (starts + 0.0075)  # a raised-cosine rise is half-way up after rise_s / 2
    assert abs(err.mean()) < 0.001 and err.std() < 0.0025 and np.abs(err).max() < 0.005
    assert [e.kind for e in ev].count("still") == 10
    assert len(watch_events(rec, kinds=("swing",))) == 50
    assert all(0 < e.unc_s <= 0.01 / np.sqrt(12) + 1e-9 for e in ev)


def _write_wav(path: Path, audio) -> Path:
    x = np.clip(audio.samples / max(1e-9, np.abs(audio.samples).max()) * 0.9, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(audio.rate)
        w.writeframes((x * 32767).astype(np.int16).tobytes())
    return path


@pytest.fixture(scope="module")
def session(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """110 s of MOCK court sound (racket then wall, 4 m from the phone) and the watch's knocks."""
    folder = tmp_path_factory.mktemp("sync-session")
    rng = np.random.default_rng(5)
    true = 3 + np.cumsum(rng.uniform(3.0, 6.0, 24))
    true = true[true < 110.0]
    delay = 4.0 / 343.0
    offset, drift = 7.25, 30.0
    times, levels = [], []
    for t in true:
        times += [t + delay, t + delay + 0.12 + rng.normal(0, 0.01)]
        levels += [0.4, 0.3]
    wav = _write_wav(folder / "clip.wav", court_audio(times, levels, duration_s=113.0, seed=2))
    knocks = offset + (1 + drift * 1e-6) * true
    rec = watch_recording(np.r_[knocks, knocks[5] + 1.3], kinds=["swing"] * (len(knocks) + 1), seed=4)
    export = write_export(folder / "watch", rec)
    return {"wav": wav, "export": export, "true": true, "offset": offset, "drift": drift, "lag": 0.0075, "folder": folder}


def test_sound_and_watch_files_end_to_end(session: dict) -> None:
    out = sync_files(session["wav"], session["export"], distance_m=4.0, events="impacts", guess_s=session["offset"] + 2.0)
    assert out["label"] == "MOCK" and out["method"].startswith("impacts")
    assert out["events"]["phone_labels"]["racket"] == len(session["true"])
    assert out["n_impacts"] == len(session["true"])  # the extra knock found no sound
    assert abs(out["sound_delay_ms"] - 1000 * 4.0 / 343.0) < 1e-3
    # The watch marks a knock half-way up its rise, so its lag is part of the offset (the clap video check measures it).
    expect_mid = session["offset"] + session["lag"] + session["drift"] * 1e-6 * out["t_mid_s"]
    assert abs(out["offset_mid_s"] - expect_mid) < 0.001
    assert abs(out["drift_ppm"] - session["drift"]) < 3 * out["drift_unc_ppm"]
    assert out["rms_ms"] < 3.0 and out["worst_ms"] < 6.0


def test_without_a_distance_the_offset_keeps_the_sound_delay_and_says_so(session: dict) -> None:
    out = sync_files(session["wav"], session["export"], events="impacts", guess_s=session["offset"])
    assert out["sound_delay_ms"] == 0.0 and "includes the sound's travel time" in out["sound_delay_basis"]
    with_delay = sync_files(session["wav"], session["export"], distance_m=4.0, events="impacts", guess_s=session["offset"])
    assert abs((out["offset_mid_s"] - with_delay["offset_mid_s"]) * 1000 + 1000 * 4.0 / 343.0) < 0.5


def test_the_clock_times_give_the_first_guess(tmp_path: Path, session: dict) -> None:
    rec_start = 1_796_000_000.0
    export = write_export(tmp_path / "watch", watch_recording(session["offset"] + session["true"], seed=4), rec_start)
    assert abs(export_start_unix_s(export) - rec_start) < 1e-6
    clip = tmp_path / "clip.wav"
    clip.write_bytes(session["wav"].read_bytes())
    (tmp_path / "clip.json").write_text(json.dumps({"first_audio_sample_utc_ms": (rec_start + session["offset"] + 1.2) * 1000}))
    out = sync_files(clip, export, events="impacts")
    assert "GhostCapture sidecar" in out["coarse"]["guess_basis"] and abs(out["coarse"]["guess_s"] - session["offset"] - 1.2) < 1e-3
    assert out["coarse"]["searched_whole_recording"] is False


def test_the_command_line_writes_sync_json(tmp_path: Path, session: dict, capsys) -> None:
    path = tmp_path / "out" / "sync.json"
    assert main([str(session["wav"]), str(session["export"]), "--distance-m", "4", "--events", "impacts",
                 "--json", str(path)]) == 0  # no guess: searches the whole recording
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("offset_s", "drift_ppm", "rms_ms", "worst_ms", "n_impacts", "method", "sound_delay_ms"):
        assert key in data
    assert data["coarse"]["searched_whole_recording"] is True
    assert "MOCK" in capsys.readouterr().out


def test_the_value_at_a_phone_time_carries_the_sync_error(session: dict) -> None:
    s = event_times(seed=2)
    f = fit_clocks(s["phone_onsets_s"] - s["sound_delay_s"], s["watch_s"], guess=s["offset_s"])["fit"]
    tw = np.arange(0.0, 700.0, 0.01)
    v = np.sin(2 * np.pi * 0.5 * tw)
    at = watch_at([100.0, 300.0, 9999.0], f, tw, v)
    expect = np.sin(2 * np.pi * 0.5 * true_watch(s, np.array([100.0, 300.0])))
    assert np.all(np.abs(at.value[:2] - expect) < 3 * at.unc[:2] + 1e-4)
    assert np.isnan(at.value[2]) and np.isnan(at.unc[2])
    flat = watch_at([100.0], f, tw, np.ones_like(tw))
    assert flat.unc[0] == 0.0  # a constant has no timing error
    fast = watch_at([100.0], f, tw, 10 * v)
    slow = watch_at([100.0], f, tw, v)
    assert fast.unc[0] > slow.unc[0] and slow.time_unc_s[0] >= f.sigma_s


def test_motion_fallback_when_there_are_no_knocks() -> None:
    rng = np.random.default_rng(1)
    swings = np.sort(rng.uniform(3, 85, 14))
    pose = forearm_pose(swings, 90.0)
    rec = swing_gyro_recording(swings + 41.3, 200.0)
    v = forearm_speed_dps(pose["t"], pose["world"])
    mo = motion_offset(pose["t"], v, rec.t, np.degrees(np.linalg.norm(rec.gyro, axis=1)), guess=43.0, window=3.0)
    assert abs(mo["offset_s"] - 41.3) < 0.005 and mo["unc_s"] < 0.01 and mo["peak_r"] > 0.8


def test_the_fallback_runs_from_the_files_and_is_marked_coarser(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    swings = np.sort(rng.uniform(3, 55, 10))
    rec = swing_gyro_recording(swings + 12.0, 120.0)
    export = write_export(tmp_path / "watch", rec)
    wav = _write_wav(tmp_path / "quiet.wav", court_audio([], [], duration_s=60.0, seed=3))  # shadow swings: no sounds
    pose = forearm_pose(swings, 60.0)

    def fake_pose(path: str, start_s: float = 0.0, end_s: float | None = None) -> dict:
        m = (pose["t"] >= start_s) & (pose["t"] < (end_s or 1e9))
        return {k: (v[m] if isinstance(v, np.ndarray) else v) for k, v in pose.items()}

    with pytest.raises(SyncFitError):
        sync_files(wav, export, guess_s=12.0, recording=rec)
    out = sync_files(wav, export, guess_s=12.5, fallback=True, pose_fn=fake_pose, recording=rec)
    assert out["method"].startswith("motion (coarser)") and out["rms_ms"] is None and out["n_impacts"] == 0
    assert abs(out["offset_mid_s"] - 12.0) < 0.01 and not out["drift_fitted"]


def test_the_video_check_finds_where_the_hands_meet() -> None:
    rng = np.random.default_rng(1)
    meets = np.array([2.0, 2.5, 3.0, 3.5, 4.0, 30.0, 30.5, 31.0, 31.5, 32.0]) + rng.uniform(0, 1 / 240, 10)
    pose = clap_pose(meets, 35.0)
    delay = 0.0117
    ok = clap_check(list(meets + delay), delay, pose["t"], pose["img"], 240.0)
    assert ok["seen"] == 10 and abs(ok["median_frames"]) < 0.5 and ok["max_abs_frames"] < 1.0
    late = clap_check(list(meets + delay + 2 / 240), delay, pose["t"], pose["img"], 240.0)
    assert abs(late["median_frames"] - 2.0) < 0.5
    # A picture that starts 10 ms after the sound in the container is not a sync error.
    shifted = clap_check(list(meets + delay), delay, pose["t"] - 0.010, pose["img"], 240.0, video_minus_audio_s=0.010)
    assert abs(shifted["median_frames"]) < 0.5
