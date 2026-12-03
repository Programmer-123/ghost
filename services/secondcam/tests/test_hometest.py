"""secondcam.hometest on made-up takes (MOCK): two devices that hear the same claps, with known clocks."""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from acoustic.synth import court_audio
from secondcam import hometest
from secondcam.hometest import HomeTestError, format_report, main, refine, run
from sync.synth import EPOCH_NS, clap_pose, watch_recording, write_watch_export

EXAMPLE = Path(__file__).resolve().parents[2] / "capture" / "tests" / "fixtures" / "example_sidecar.json"
T0 = EPOCH_NS / 1e9  # the take's "true time 0" as a UTC time
C = 343.0
PHONE, PAD = "iPhone17,3", "iPad13,18"


def _wav(path: Path, samples: np.ndarray, rate: int) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())
    return path


def _sidecar(clip: Path, device: str, first_audio_unix_s: float, seconds: float, fps: int = 240) -> None:
    side = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    n = int(seconds * fps)
    side.update({"video_file": clip.name, "device_model": device, "mock": True})
    side["video"]["fps"] = fps
    side["frames"].update({"frame_times_us": [round(i / fps * 1e6) for i in range(n)], "count": n,
                           "dropped_by_camera": 0, "dropped": []})
    side["clock"].update({"first_audio_sample_utc_ms": first_audio_unix_s * 1000,
                          "first_video_frame_utc_ms": first_audio_unix_s * 1000})
    side["recording"]["duration_s"] = seconds
    clip.with_suffix(".json").write_text(json.dumps(side), encoding="utf-8")


def claps_at(seconds: float, gap_s: float = 0.45, n: int = 3) -> list[float]:
    """True times of n claps near the start and n near the end of a take that long."""
    return [3.0 + gap_s * k for k in range(n)] + [seconds - 6.0 + gap_s * k for k in range(n)]


def make_take(folder: Path, claps: list[float], seconds: float = 30.0, start_b: float = 1.7, drift_ppm: float = 12.0,
              clock_error_b_s: float = 0.040, da_m: float = 2.0, db_m: float = 3.0,
              late_b: dict[int, float] | None = None, stem_a: str = "GC_20261203T180000Z_B01",
              stem_b: str = "GC_20261203T180002Z_PAD01", device_b: str = PAD, t_ref: float = 0.0, seed: int = 1,
              heard_b: list[int] | None = None) -> dict:
    """Two .wav clips with sidecars: the phone starts at true time t_ref, the second device start_b later.

    The second device's clock runs drift_ppm fast, its UTC clock is clock_error_b_s wrong, and the claps (true
    times after t_ref) are da_m from the phone and db_m from the second device. late_b delays chosen claps on the
    second device (an echo picked instead of the clap). heard_b keeps only those claps on the second device.
    """
    folder.mkdir(parents=True, exist_ok=True)
    d = drift_ppm * 1e-6
    in_a = [c + da_m / C for c in claps]
    in_b = [(1 + d) * (c - start_b + db_m / C) + (late_b or {}).get(k, 0.0) for k, c in enumerate(claps)]
    if heard_b is not None:
        in_b = [in_b[k] for k in heard_b]
    a = court_audio(in_a, [0.25] * len(in_a), duration_s=seconds, seed=seed)
    b = court_audio(in_b, [0.25] * len(in_b), duration_s=seconds - start_b, seed=seed + 100)
    clip_a = _wav(folder / f"{stem_a}.wav", a.samples, a.rate)
    clip_b = _wav(folder / f"{stem_b}.wav", b.samples, b.rate)
    _sidecar(clip_a, PHONE, T0 + t_ref, seconds)
    _sidecar(clip_b, device_b, T0 + t_ref + start_b + clock_error_b_s, seconds - start_b)
    return {"a": clip_a, "b": clip_b, "d": d, "start_b": start_b, "da": da_m / C, "db": db_m / C, "claps": claps,
            "offset_true_s": -(1 + d) * start_b, "seconds": seconds}


@pytest.fixture(scope="module")
def long_take(tmp_path_factory):
    """Claps 71 s apart, so the drift can be measured."""
    folder = tmp_path_factory.mktemp("long")
    return folder, make_take(folder, claps_at(80.0), seconds=80.0)


@pytest.fixture(scope="module")
def short_take(tmp_path_factory):
    folder = tmp_path_factory.mktemp("short")
    return folder, make_take(folder, claps_at(30.0), seconds=30.0)


def test_a_good_take_ties_the_two_clocks_and_passes(long_take):
    folder, k = long_take
    r = run([folder])
    t = r["pairs"][0]
    assert r["report_only"] is True and r["label"] == "MOCK"
    assert r["passed"] and t["passed"] and t["used"] == "the claps" and t["matched"] == 6 and not t["left_out"]
    assert t["rms_ms"] < 0.3 and t["drift_fitted"]
    assert abs(t["drift_ppm"] - 12.0) < 4.0
    # Distances not given: the offset still holds the sound-travel difference, (3 m - 2 m) / 343 m/s = 2.9 ms.
    assert not t["sound_travel_taken_out"]
    assert abs(t["offset_s"] - (k["offset_true_s"] + (k["db"] - k["da"]))) < 0.0003
    # The second device's own UTC clock was 40 ms out; the sound tie finds that (plus the 2.9 ms of travel).
    assert 40.0 < t["own_clocks_off_ms"] < 46.0
    assert r["watch"] == [] and r["unpaired"] == [] and r["older_takes"] == []


def test_giving_both_distances_takes_the_sound_travel_out(long_take):
    folder, k = long_take
    t = run([folder], main_distance_m=2.0, second_distance_m=3.0)["pairs"][0]
    assert t["passed"] and t["sound_travel_taken_out"]
    assert abs(t["offset_s"] - k["offset_true_s"]) < 0.0003


def test_claps_close_together_in_time_hold_the_drift(short_take):
    folder, _ = short_take
    t = run([folder])["pairs"][0]
    assert t["passed"] and t["matched"] == 6
    assert not t["drift_fitted"] and t["drift_ppm"] == 0.0
    assert "not measured" in format_report(run([folder]))


def test_the_test_writes_nothing_beside_the_clips(short_take):
    folder, _ = short_take
    before = sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in folder.iterdir())
    run([folder])
    assert sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in folder.iterdir()) == before


def test_an_echo_picked_on_one_device_is_left_out_and_listed(tmp_path):
    make_take(tmp_path, claps_at(30.0), late_b={4: 0.003})
    t = run([tmp_path])["pairs"][0]
    assert t["matched"] == 5 and len(t["left_out"]) == 1
    assert 2.5 < abs(t["left_out"][0]["residual_ms"]) < 3.5
    assert t["passed"] and t["rms_ms"] < 0.3


def test_leaving_out_too_many_matched_sounds_is_a_fail(tmp_path):
    make_take(tmp_path, claps_at(30.0, n=4), late_b={1: 0.003, 3: 0.004, 6: 0.005})
    r = run([tmp_path], events="any")
    t = r["pairs"][0]
    assert t["ok"] and len(t["left_out"]) == 3 and t["matched"] == 5
    assert not t["passed"] and not r["passed"]
    assert "had to be left out" in format_report(r)


def test_a_spread_above_the_bar_is_a_fail(tmp_path):
    # Every clap lands at a different lateness on the second device: no line fits to 1 ms.
    late = {0: 0.0, 1: 0.004, 2: -0.004, 3: 0.006, 4: -0.006, 5: 0.002}
    make_take(tmp_path, claps_at(30.0), late_b=late)
    r = run([tmp_path], events="any")
    t = r["pairs"][0]
    assert t["ok"] and t["rms_ms"] > 1.0 and not t["passed"]
    assert "FAIL: the spread is above 1 ms" in format_report(r)


def test_only_one_device_says_what_is_missing(tmp_path):
    k = make_take(tmp_path, claps_at(30.0))
    k["b"].unlink()
    k["b"].with_suffix(".json").unlink()
    with pytest.raises(HomeTestError, match="every clip found comes from one side"):
        run([tmp_path])


def test_an_empty_folder_and_a_wrong_path_are_refused(tmp_path):
    with pytest.raises(HomeTestError, match="no clips found"):
        run([tmp_path])
    with pytest.raises(HomeTestError, match="is not a folder or a clip"):
        run([tmp_path / "nothing-here"])


def test_recordings_that_do_not_overlap_are_not_paired(tmp_path):
    make_take(tmp_path, claps_at(30.0), start_b=1.7)
    side = tmp_path / "GC_20261203T180002Z_PAD01.json"
    data = json.loads(side.read_text())
    data["clock"]["first_audio_sample_utc_ms"] += 600_000  # the second device recorded ten minutes later
    side.write_text(json.dumps(data))
    r = run([tmp_path])
    assert r["pairs"] == [] and not r["passed"] and len(r["unpaired"]) == 2
    text = format_report(r)
    assert "Were both recording at once?" in text and "not yet" in text


def test_the_newest_take_is_checked_and_all_checks_every_take(tmp_path):
    make_take(tmp_path, claps_at(30.0), late_b={k: 0.004 * (-1) ** k for k in range(6)})  # an older, bad take
    make_take(tmp_path, claps_at(30.0), t_ref=600.0, stem_a="GC_20261203T181000Z_B02",
              stem_b="GC_20261203T181002Z_PAD02", seed=7)
    r = run([tmp_path])
    assert len(r["pairs"]) == 1 and r["pairs"][0]["main"] == "GC_20261203T181000Z_B02.wav"
    assert r["pairs"][0]["second"] == "GC_20261203T181002Z_PAD02.wav" and r["passed"]
    assert r["older_takes"] == ["GC_20261203T180000Z_B01.wav with GC_20261203T180002Z_PAD01.wav"]
    every = run([tmp_path], every_pair=True)
    assert len(every["pairs"]) == 2 and not every["passed"]


def test_a_session_with_the_two_devices_in_two_folders_pairs_every_block(tmp_path):
    phone, second = tmp_path / "sessions" / "s1" / "phone", tmp_path / "second" / "s1"
    for block, t_ref in ((1, 0.0), (2, 300.0)):
        k = make_take(tmp_path / "take", claps_at(30.0), t_ref=t_ref, seed=block,
                      stem_a=f"GC_20261205T10{block}000Z_B0{block}", stem_b=f"GC_20261205T10{block}002Z_PAD0{block}")
        phone.mkdir(parents=True, exist_ok=True)
        second.mkdir(parents=True, exist_ok=True)
        for key, dest in (("a", phone), ("b", second)):
            shutil.move(str(k[key]), dest / k[key].name)
            shutil.move(str(k[key].with_suffix(".json")), dest / k[key].with_suffix(".json").name)
    r = run([phone, second], every_pair=True)
    assert [t["main"] for t in r["pairs"]] == ["GC_20261205T101000Z_B01.wav", "GC_20261205T102000Z_B02.wav"]
    assert [t["second"] for t in r["pairs"]] == ["GC_20261205T101002Z_PAD01.wav", "GC_20261205T102002Z_PAD02.wav"]
    assert r["passed"] and all(t["used"] == "the claps" for t in r["pairs"])


def test_other_videos_in_the_folder_are_never_opened(tmp_path):
    make_take(tmp_path, claps_at(30.0))
    (tmp_path / "holiday.mov").write_bytes(b"not a video at all")
    (tmp_path / "notes.json").write_text("{}")
    (tmp_path / "GC_20261203T180000Z_B01.watchclock.json").write_text("{}")
    r = run([tmp_path])
    assert r["passed"] and r["skipped_no_sidecar"] == ["holiday.mov"]
    assert "1 other video file(s)" in format_report(r)


def test_too_few_claps_on_one_device_fails_in_plain_words(tmp_path):
    make_take(tmp_path, claps_at(30.0), heard_b=[0, 5])
    r = run([tmp_path])
    t = r["pairs"][0]
    assert not t["ok"] and not r["passed"]
    assert "GC_20261203T180002Z_PAD01.wav" in t["why"] and "only 2 sharp impacts" in t["why"]
    assert "FAIL" in format_report(r)


def test_claps_only_needs_claps_and_any_uses_every_sharp_sound(tmp_path):
    # Four sharp sounds with uneven gaps are not a run of claps.
    make_take(tmp_path, [3.0, 4.3, 9.1, 21.0])
    assert run([tmp_path], events="any")["pairs"][0]["used"] == "every sharp sound"
    auto = run([tmp_path])["pairs"][0]
    assert auto["passed"] and auto["used"] == "every sharp sound"
    only = run([tmp_path], events="claps")["pairs"][0]
    assert not only["ok"] and "fewer than 3 claps were recognised" in only["why"]


def test_two_clips_named_on_the_command_line_need_no_sidecar(tmp_path):
    k = make_take(tmp_path, claps_at(30.0))
    k["a"].with_suffix(".json").unlink()
    k["b"].with_suffix(".json").unlink()
    r = run([k["a"], k["b"]])
    t = r["pairs"][0]
    assert t["passed"] and t["searched"] == "the whole recording" and "own_clocks_off_ms" not in t
    assert abs(t["offset_s"] - (k["offset_true_s"] + (k["db"] - k["da"]))) < 0.0003
    assert "no .json sidecar" in format_report(r)


def test_five_evenly_spaced_claps_are_settled_by_the_devices_own_clocks(tmp_path):
    # With 5 + 5 metronome claps, sliding by one clap still lines up 8 of 10: two line-ups look alike.
    make_take(tmp_path, claps_at(30.0, n=5))
    t = run([tmp_path])["pairs"][0]
    assert t["two_line_ups"] and t["sure"] and t["passed"] and t["matched"] == 10


def test_two_line_ups_with_no_clock_times_is_not_a_pass(tmp_path):
    k = make_take(tmp_path, claps_at(30.0, n=5))
    k["a"].with_suffix(".json").unlink()
    k["b"].with_suffix(".json").unlink()
    r = run([k["a"], k["b"]])
    t = r["pairs"][0]
    assert t["ok"] and t["two_line_ups"] and not t["sure"] and not t["passed"]
    assert "Clap exactly three times at each end" in format_report(r)


def test_the_watch_files_beside_the_phone_clip_are_tied_too(tmp_path):
    k = make_take(tmp_path, claps_at(30.0))
    knocks = [c + 2.0 for c in k["claps"]]  # the watch started 2 s before the phone
    rec = watch_recording(knocks, ["still"] * len(knocks), duration_s=34.0, seed=5)
    write_watch_export(tmp_path / "GC_20261203T180000Z_B01_watch", rec, start_unix_s=T0 - 2.0)
    r = run([tmp_path], watch_distance_m=2.0)
    w = r["watch"][0]
    assert w["ok"] and w["matched"] == 6 and w["label"] == "MOCK"
    assert abs(w["offset_mid_s"] - 2.0) < 0.02
    text = format_report(r)
    assert "Watch tie: GC_20261203T180000Z_B01_watch" in text
    assert f"RESULT: all three devices on one clock: {'yes' if r['passed'] else 'not yet'}" in text
    assert r["passed"] == (r["pairs"][0]["passed"] and w["passed"])


def test_a_watch_file_that_cannot_be_read_fails_without_stopping_the_cameras(tmp_path):
    make_take(tmp_path, claps_at(30.0))
    (tmp_path / "GC_20261203T180000Z_B01_watch").mkdir()
    r = run([tmp_path])
    assert r["pairs"][0]["passed"] and not r["watch"][0]["ok"] and not r["passed"]
    assert "Watch tie" in format_report(r)


def _fake_pose(take: dict, jitter_px: float = 0.2):
    """Pose for both clips: the hands meet when each clap is made, on each clip's own clock.

    jitter_px 0.2 times each meeting to about 0.13 ms, which checks the arithmetic. clap_pose's own default,
    1.5 px, gives about 1 ms a clap: that is the method's precision on a real video, not this module's.
    """
    d, sb = take["d"], take["start_b"]
    meets = {take["a"].name: list(take["claps"]), take["b"].name: [(1 + d) * (c - sb) for c in take["claps"]]}
    poses = {name: clap_pose(m, take["seconds"], seed=3 + i, jitter_px=jitter_px)
             for i, (name, m) in enumerate(meets.items())}

    def pose_fn(path: str, start_s: float = 0.0, end_s: float | None = None) -> dict:
        p = poses[Path(path).name]
        m = (p["t"] >= start_s) & (p["t"] < (end_s if end_s is not None else np.inf))
        return {"fps": p["fps"], "t": p["t"][m], "img": p["img"][m]}

    return pose_fn


def test_the_picture_check_agrees_with_the_sound_tie_when_distances_are_given(short_take):
    folder, k = short_take
    r = run([folder], main_distance_m=2.0, second_distance_m=3.0, video_check=True, pose_fn=_fake_pose(k))
    p = r["pairs"][0]["pictures"]
    assert p["ok"] and p["seen_by_both"] == 6 and p["agrees"]
    assert abs(p["pictures_minus_sound_ms"]) < 0.5 and p["uncertainty_ms"] < 0.3
    assert "AGREES: within one frame." in format_report(r)


def test_with_a_noisier_pose_the_picture_check_still_agrees_and_says_how_sure_it_is(short_take):
    folder, k = short_take
    r = run([folder], main_distance_m=2.0, second_distance_m=3.0, video_check=True,
            pose_fn=_fake_pose(k, jitter_px=1.5))
    p = r["pairs"][0]["pictures"]
    assert p["ok"] and p["agrees"] and abs(p["pictures_minus_sound_ms"]) < 3 * max(p["uncertainty_ms"], 0.5)
    assert 0.1 < p["uncertainty_ms"] < 1.5 and "give or take" in format_report(r)


def test_a_second_camera_two_frames_late_is_flagged_by_the_picture_check(short_take):
    folder, k = short_take
    fake = _fake_pose(k)

    def late(path: str, start_s: float = 0.0, end_s: float | None = None) -> dict:
        p = fake(path, start_s, end_s)
        if Path(path).name == k["b"].name:  # the second device stamps its frames 2 frames (8.3 ms) late
            p = {**p, "t": p["t"] + 2 / 240}
        return p

    r = run([folder], main_distance_m=2.0, second_distance_m=3.0, video_check=True, pose_fn=late)
    p = r["pairs"][0]["pictures"]
    assert p["ok"] and not p["agrees"] and abs(p["pictures_minus_sound_ms"] - 8.33) < 0.5
    assert "CHECK THIS" in format_report(r)


def test_without_distances_the_picture_check_gives_the_extra_sound_path(short_take):
    folder, k = short_take
    r = run([folder], video_check=True, pose_fn=_fake_pose(k))
    p = r["pairs"][0]["pictures"]
    # The second device was 1 m further from the claps, so the phone is "further" by about -1 m.
    assert p["ok"] and abs(p["phone_further_by_m"] - (-1.0)) < 0.2 and p["phone_further_unc_m"] < 0.1
    assert "Sound travel explains that if the second device was about" in format_report(r)


def test_a_picture_check_that_cannot_run_does_not_stop_the_sound_tie(short_take):
    folder, _ = short_take

    def broken(path: str, start_s: float = 0.0, end_s: float | None = None) -> dict:
        raise ValueError(f"Cannot read video: {path}")

    r = run([folder], video_check=True, pose_fn=broken)
    t = r["pairs"][0]
    assert t["passed"] and r["passed"] and not t["pictures"]["ok"]
    assert "the pictures could not be read" in format_report(r)


def test_the_command_prints_the_result_and_writes_json(short_take, tmp_path, capsys):
    folder, _ = short_take
    out = tmp_path / "report" / "second.json"
    assert main([str(folder), "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Second camera home test (MOCK, report only)" in text
    assert "RESULT: both cameras on one clock: yes" in text
    assert "iPad13,18" in text and "iPhone17,3" in text
    data = json.loads(out.read_text())
    assert data["report_only"] is True and data["label"] == "MOCK" and data["passed"] is True
    assert data["bars"]["cameras_rms_ms"] == 1.0


def test_the_command_exits_1_on_a_fail_and_2_when_it_cannot_run(tmp_path, capsys):
    make_take(tmp_path / "bad", claps_at(30.0), heard_b=[0, 5])
    assert main([str(tmp_path / "bad")]) == 1
    (tmp_path / "empty").mkdir()
    assert main([str(tmp_path / "empty")]) == 2
    assert "Could not run the test" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([str(tmp_path / "bad"), "--main-distance-m", "2"])  # one distance without the other


def test_refine_finds_the_line_and_leaves_out_the_far_one():
    rng = np.random.default_rng(0)
    x = np.array([3.0, 3.45, 3.9, 74.0, 74.45, 74.9])
    y = -1.7 + (1 + 20e-6) * x + rng.normal(0, 0.0001, x.size)
    y[4] += 0.004
    line = refine(x, y, fit_drift=True)
    assert list(line["keep"]) == [True, True, True, True, False, True]
    assert abs(line["offset_s"] - (-1.7)) < 0.0003 and abs((line["slope"] - 1) * 1e6 - 20) < 5
    held = refine(x[:3], y[:3], fit_drift=False)
    assert held["slope"] == 1.0 and held["keep"].all()


def test_a_slower_second_device_is_named_with_its_real_frame_rate(tmp_path):
    k = make_take(tmp_path, claps_at(30.0))
    side = k["b"].with_suffix(".json")
    data = json.loads(side.read_text())
    data["video"].update({"fps": 120, "width": 1280, "height": 720})
    data["frames"]["frame_times_us"] = [round(i / 120 * 1e6) for i in range(240)]
    side.write_text(json.dumps(data))
    r = run([tmp_path])
    line = next(c for c in r["clips"] if "PAD01" in c)
    assert "iPad13,18, 1280x720, 120.0 frames a second" in line and "note:" in line
    assert r["passed"]  # the frame rate is reported, and the clocks still tie


def test_the_bars_are_the_ones_the_doc_states():
    assert hometest.PASS_RMS_MS == 1.0 and hometest.WATCH_PASS_RMS_MS == 3.0
    assert hometest.MIN_MATCHED == 3 and hometest.KEEP_FLOOR_S == 0.0005


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_real_mov_files_are_read_through_ffmpeg(tmp_path):
    k = make_take(tmp_path, claps_at(14.0), seconds=14.0)
    for key, stem in (("a", "GC_20261203T180000Z_B01"), ("b", "GC_20261203T180002Z_PAD01")):
        wav = k[key]
        seconds = 14.0 if key == "a" else 14.0 - k["start_b"]
        mov = tmp_path / f"{stem}.mov"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=gray:s=64x36:r=30:d={seconds}",
                        "-i", str(wav), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-t",
                        str(seconds), str(mov)], check=True)
        wav.unlink()
    r = run([tmp_path])
    t = r["pairs"][0]
    assert t["main"].endswith(".mov") and t["passed"] and t["matched"] == 6
    assert abs(t["offset_s"] - (k["offset_true_s"] + (k["db"] - k["da"]))) < 0.0005
