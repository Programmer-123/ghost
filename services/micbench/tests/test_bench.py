"""services/micbench and scripts/mic_bench.py on MADE-UP recordings only (MOCK data: no real clip, no real watch).

Every recording here is synthetic: the same claps on two clocks. The phone's copy is a 48 kHz .wav with each
clap's acoustic delay for its mark put in; the watch's copy is a sound file at another rate, on its own clock (an
offset and a drift of tens of ppm), beside a made-up Sensor Logger WristMotion.csv at 100 Hz with a knock at each
clap. Nothing is ever written outside pytest's temporary folders, and the reader saves nothing at all.
"""

from __future__ import annotations

import copy
import csv
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
import wave
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from acoustic.geometry import sound_speed
from acoustic.synth import court_audio
from micbench.bench import (Group, MicBenchError, Tie, compression_note, distances, find_watch_audio, fit_tie,
                            format_bench, measure_bench, run_bench, run_hits)
from sync.synth import EPOCH_NS, watch_recording, write_watch_export
from wrist.load import Recording

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "mic_bench.py"
RESULTS = ROOT / "docs" / "showcase" / "results.json"
C20 = sound_speed(20.0)
MARKS = (1.0, 2.0, 3.0, 4.0, 1.0)
W_HANDS = 0.10
DRIFT_PPM = 40.0  # made up: the watch's clock gains 40 microseconds a second on the phone's
WATCH_START_S = 5.0  # made up: the watch's sound file started this long before the phone's clip
SOUND_AFTER_MOTION_S = 0.35  # made up: the watch's sound file starts at this second of the motion clock


@pytest.fixture(scope="module")
def cli():
    spec = importlib.util.spec_from_file_location("mic_bench_cli", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


def write_wav(path: Path, x: np.ndarray, rate: int) -> Path:
    ints = (np.clip(x, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(ints.tobytes())
    return path


def zip_folder(folder: Path, out: Path) -> Path:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(folder).as_posix())
    return out


def made_up_bench(folder: Path, true_m: tuple[float, ...] = MARKS, claps: int = 5, drift_ppm: float = DRIFT_PPM,
                  watch_rate: int = 22050, motion_gap_s: tuple[float, float] | None = None, loudness: bool = True,
                  audio_name: str | None = "Microphone.wav", seed: int = 0, pause_s: float = 5.0) -> dict[str, Any]:
    """A MADE-UP bench: `claps` claps at each true distance in order, on the phone's and the watch's clocks."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    moments, dist = [], []
    t0 = 3.0
    for m in true_m:
        for j in range(claps):
            moments.append(t0 + 0.5 * j + rng.uniform(-0.04, 0.04))
            dist.append(m)
        t0 += 0.5 * claps + pause_s
    T, d = np.array(moments), np.array(dist)
    heard_phone = T + d / C20
    phone = court_audio(list(heard_phone), [min(0.4, 0.3 / x) for x in d], duration_s=float(heard_phone.max()) + 1.5,
                        rate=48000, seed=seed + 1)
    slope = 1.0 + drift_ppm * 1e-6
    heard_watch = WATCH_START_S + slope * (T + W_HANDS / C20)
    watch = court_audio(list(heard_watch), [0.5] * len(T), duration_s=float(heard_watch.max()) + 2.0, rate=watch_rate,
                        seed=seed + 2)
    knocks = SOUND_AFTER_MOTION_S + WATCH_START_S + slope * T
    rec = watch_recording(knocks - 0.0075, kinds=["still"] * len(T),  # half-way up the knock at the clap
                          duration_s=SOUND_AFTER_MOTION_S + watch.duration_s + 1.0, height_g=5.0, seed=seed + 3)
    if motion_gap_s is not None:
        keep = ~((rec.t > motion_gap_s[0]) & (rec.t < motion_gap_s[1]))
        rec = Recording(t=rec.t[keep], acc=rec.acc[keep], gyro=rec.gyro[keep], quat=None, rate_hz=rec.rate_hz,
                        orientation=rec.orientation, mock=True, source=rec.source)
    export = folder / "watch-export"
    write_watch_export(export, rec)
    if audio_name:
        write_wav(export / audio_name, watch.samples, watch_rate)
    if loudness:
        with (export / "Microphone.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "seconds_elapsed", "dBFS"])
            for ts in np.arange(SOUND_AFTER_MOTION_S, SOUND_AFTER_MOTION_S + watch.duration_s, 0.1):
                w.writerow([EPOCH_NS + int(round(ts * 1e9)), f"{ts:.3f}", f"{-50 + 5 * np.sin(ts):.1f}"])
    clip = write_wav(folder / "IMG_0001.wav", phone.samples, 48000)
    zipped = zip_folder(export, folder / "watch-export.zip")
    return {"clip": clip, "export": export, "zip": zipped, "watch_wav": export / (audio_name or "none"),
            "moments": T, "dist": d, "watch_rate": watch_rate}


def snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    return {str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(folder.rglob("*"))}


@pytest.fixture(scope="module")
def good(tmp_path_factory) -> dict[str, Any]:
    return made_up_bench(tmp_path_factory.mktemp("made_up_good_bench"))


@pytest.fixture(scope="module")
def good_result(good) -> dict[str, Any]:
    return run_bench(good["clip"], good["export"])


# ---------------------------------------------------------------- the maths alone (made-up numbers, no audio)


def made_up_group(t: list[float], gaps: list[float], mark: float, tie: bool) -> Group:
    return Group(phone_t=np.array(t), watch_t=np.array(t) - np.array(gaps), quant_s=1e-6, mark_m=mark, tie=tie)


def test_the_tie_line_and_distance_formula_are_exactly_the_documented_maths() -> None:
    """gap = (d - w)/c + b + r*t built exactly; d_k = d_tie + c*(mean gap_k - tie line) gives d back exactly."""
    c, w, b, r = 343.0, 0.1, -4.2, -35e-6
    rng = np.random.default_rng(1)

    def group(t0: float, d: float, tie: bool) -> Group:
        t = list(t0 + 0.5 * np.arange(5) + rng.uniform(-0.03, 0.03, 5))
        return made_up_group(t, [(d - w) / c + b + r * x for x in t], d, tie)

    g1, g2, g3, g4, g5 = group(3, 1.0, True), group(11, 2.0, False), group(19, 3.0, False), group(27, 4.0, False), \
        group(35, 1.0, True)
    tie = fit_tie([g1, g5])
    assert tie.drift_corrected and math.isclose(tie.r, r, rel_tol=1e-6, abs_tol=1e-12)
    for g in (g2, g3, g4):
        assert np.allclose(distances(g, tie, 1.0, c), g.mark_m, atol=1e-9)
    one = fit_tie([g1])
    assert not one.drift_corrected and one.r == 0.0
    assert isinstance(one, Tie) and np.isclose(one.at(g1.t_mean), g1.gap_mean)


def test_a_stray_sound_inside_a_group_is_left_out_and_listed() -> None:
    """Made-up gaps: four claps agree to 0.02 ms, one sound is 3 ms off (a footstep, say)."""
    t = [10.0, 10.5, 11.0, 11.5, 12.0]
    g = made_up_group(t, [-5.0, -5.00002, -4.99998, -4.997, -5.00001], 2.0, False)
    assert g.n == 4 and g.keep.tolist() == [True, True, True, False, True]
    (dropped,) = g.dropped()
    assert dropped["phone_s"] == 11.5 and abs(dropped["off_by_ms"] - 3.0) < 0.05


# ---------------------------------------------------------------- the bench on made-up recordings


def test_made_up_bench_recovers_2_3_and_4_m_within_3_cm_with_drift(good_result) -> None:
    """Here they come back -0.2, +1.4 and +1.4 cm off: the 3 cm leaves room for another machine's arithmetic."""
    rows = {r["group"]: r for r in good_result["marks"]}
    for k in (2, 3, 4):
        assert abs(rows[k]["distance_m"] - MARKS[k - 1]) < 0.03, rows[k]
        assert rows[k]["claps_used"] == 5 and rows[k]["se_cm"] < 2.5
    tie = good_result["tie"]
    assert tie["drift_corrected"] and abs(tie["watch_clock_fast_ppm"] - DRIFT_PPM) < 5.0, tie
    assert good_result["rule"]["pass"] and good_result["motion"]["ok"], good_result["rule"]
    assert good_result["inputs"]["mock"]  # the made-up export says MOCK in its Metadata.csv


def test_made_up_sound_lines_up_with_its_motion_and_the_loudness_csv_is_read(good_result) -> None:
    stm = good_result["sound_to_motion"]
    assert stm["ok"] and stm["claps_matched"] == 25, stm
    assert abs(stm["offset_mid_s"] - SOUND_AFTER_MOTION_S) < 0.003, stm  # one motion sample is 10 ms
    assert stm["about_trend_rms_ms"] < 3.0
    loud = good_result["loudness"]
    assert loud["file"] == "Microphone.csv" and loud["level_column"] == "dBFS" and loud["rate_hz"] == 10.0
    mo = good_result["motion"]
    assert abs(mo["mic_span_s"][0] - SOUND_AFTER_MOTION_S) < 0.003 and not mo["gaps"] and not mo["missing_ends"]


def test_folder_and_zip_give_the_same_numbers(good, good_result) -> None:
    zipped = run_bench(good["clip"], good["zip"])
    for key in ("marks", "tie", "rule", "sound_to_motion", "motion", "loudness"):
        assert zipped[key] == good_result[key], key
    assert zipped["inputs"]["watch_sound"]["decoded"] == "read from the .zip in memory"


def test_a_mark_really_15_cm_off_fails(tmp_path: Path) -> None:
    b = made_up_bench(tmp_path / "made_up_off", true_m=(1.0, 2.0, 3.15, 4.0, 1.0), seed=4)
    res = run_bench(b["clip"], b["export"])
    three = res["marks"][2]
    assert abs(three["error_cm"] - 15.0) < 3.0, three  # 15.8 here
    assert not res["rule"]["pass"] and not res["rule"]["distances_ok"] and res["rule"]["motion_ok"]
    assert any("3 m is" in w for w in res["rule"]["why"])


def test_only_one_tie_group_says_drift_is_not_corrected(tmp_path: Path, cli, capsys) -> None:
    b = made_up_bench(tmp_path / "made_up_one_tie", true_m=(1.0, 2.0, 3.0, 4.0), seed=5)
    assert cli.main([str(b["clip"]), str(b["export"]), "--marks", "1,2,3,4"]) == 0
    out = capsys.readouterr().out
    assert "drift is NOT corrected" in out and "10 ppm of drift would move it" in out
    res = run_bench(b["clip"], b["export"], marks=(1, 2, 3, 4))
    assert res["tie"]["drift_corrected"] is False and res["tie"]["drift_ppm"] is None
    assert all(r.get("cm_per_10ppm_drift") for r in res["marks"] if not r["tie"])


def test_a_gap_cut_into_the_made_up_motion_is_reported_and_fails(tmp_path: Path, cli, capsys) -> None:
    b = made_up_bench(tmp_path / "made_up_gap", motion_gap_s=(16.0, 17.0), seed=6)  # in a walk between two marks
    res = run_bench(b["clip"], b["export"])
    mo = res["motion"]
    assert not mo["ok"] and len(mo["gaps"]) == 1 and mo["gaps"][0]["length_s"] > 0.9, mo
    assert res["rule"]["distances_ok"] and not res["rule"]["pass"]
    assert cli.main([str(b["clip"]), str(b["zip"])]) == 0  # it measured, and the result is FAIL
    out = capsys.readouterr().out
    assert "1 gap " in out and "Result: FAIL" in out and "into the phone clip" in out


def test_a_missing_watch_sound_gives_a_clear_message_and_a_nonzero_exit(tmp_path: Path, cli, capsys) -> None:
    b = made_up_bench(tmp_path / "made_up_no_sound", audio_name=None, seed=7)
    assert cli.main([str(b["clip"]), str(b["export"])]) == 1
    out = capsys.readouterr().out
    assert "Could not measure: No sound file" in out and "--watch-audio" in out and "Nothing was saved" in out


def test_too_few_claps_gives_a_clear_message_and_a_nonzero_exit(tmp_path: Path, cli, capsys) -> None:
    b = made_up_bench(tmp_path / "made_up_two_claps", true_m=(1.0,), claps=2, seed=8)
    assert cli.main([str(b["clip"]), str(b["export"]), "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is False and data["error"].startswith("Too few claps")


def test_the_wrong_number_of_groups_lists_what_was_found_and_does_not_guess(tmp_path: Path, cli, capsys) -> None:
    b = made_up_bench(tmp_path / "made_up_four_groups", true_m=(1.0, 2.0, 3.0, 1.0), seed=9)
    assert cli.main([str(b["clip"]), str(b["export"])]) == 1  # --marks expects 1,2,3,4,1: five groups
    out = capsys.readouterr().out
    assert "Found 4 clap groups" in out and "expects 5" in out
    assert len(re.findall(r"group \d: 5 claps from \d+\.\d\d s", out)) == 4
    assert cli.main([str(b["clip"]), str(b["export"]), "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["expected"] == 5 and [g["claps"] for g in data["groups"]] == [5, 5, 5, 5]


def test_watch_audio_is_found_by_extension_and_a_tie_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "made_up_names"
    folder.mkdir()
    for name in ("WristMotion.csv", "Camera.mp4", "Microphone.m4a"):
        (folder / name).write_bytes(b"made up")
    assert find_watch_audio(folder) == "Microphone.m4a"
    (folder / "WatchMicrophone.m4a").write_bytes(b"made up")
    assert find_watch_audio(folder) == "WatchMicrophone.m4a"
    (folder / "WatchAudio.caf").write_bytes(b"made up")
    with pytest.raises(MicBenchError, match="Pass --watch-audio"):
        find_watch_audio(folder)


def test_watch_audio_override_and_a_too_low_rate(tmp_path: Path, good) -> None:
    res = run_bench(good["clip"], good["export"], watch_audio=good["watch_wav"])
    assert res["inputs"]["watch_sound"]["found_by"] == "--watch-audio"
    slow = write_wav(tmp_path / "made_up_4khz.wav", np.zeros(4000 * 3), 4000)
    with pytest.raises(MicBenchError, match="too coarse"):
        run_bench(good["clip"], good["export"], watch_audio=slow)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_a_compressed_watch_sound_inside_a_zip_is_decoded(tmp_path: Path, good, good_result) -> None:
    folder = tmp_path / "made_up_m4a"
    shutil.copytree(good["export"], folder)
    wav = folder / "Microphone.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(wav), "-c:a", "aac", "-b:a", "128k",
                    str(folder / "Microphone.m4a")], check=True)
    wav.unlink()
    zipped = zip_folder(folder, tmp_path / "made_up_m4a.zip")
    res = run_bench(good["clip"], zipped)
    assert res["inputs"]["watch_sound"]["decoded"].endswith("from a temporary copy (deleted)")
    assert res["inputs"]["watch_sound"]["codec"].startswith("aac")  # printed, because compression can move onsets
    for a, b in zip(res["marks"], good_result["marks"]):
        if not a["tie"]:
            assert abs(a["distance_m"] - b["distance_m"]) < 0.05, (a, b)


def test_a_low_bit_rate_is_called_out_and_an_uncompressed_file_is_not() -> None:
    assert compression_note("pcm_s16le, 352 kb/s") is None and compression_note("wav (uncompressed)") is None
    assert compression_note("alac, 400 kb/s") is None and compression_note("unknown") is None
    assert compression_note("") is None and compression_note("unknown codec") is None
    low = compression_note("aac, 64 kb/s")
    assert low is not None and "compressed (aac, 64 kb/s)" in low and "may be the compression, not the idea" in low
    assert "compressed (aac, 128 kb/s)" in (compression_note("aac, 128 kb/s") or "")  # said at any bit rate
    assert "compressed (mp3)" in (compression_note("mp3") or "")


def test_the_report_says_when_compression_may_be_the_cause(good_result) -> None:
    """A made-up result: the good bench's numbers, relabelled as if the watch's file were 64 kb/s AAC."""
    assert good_result["inputs"]["watch_sound"]["compression_note"] is None  # the made-up watch file is a plain .wav
    assert "note:" not in format_bench(good_result)
    res = copy.deepcopy(good_result)
    res["inputs"]["watch_sound"].update(codec="aac, 64 kb/s", compression_note=compression_note("aac, 64 kb/s"))
    text = format_bench(res)
    assert "  note: the watch's sound is compressed (aac, 64 kb/s)." in text and "Before giving the idea up" not in text
    res["rule"].update({"pass": False, "distances_ok": False, "why": ["3 m is 72.0 cm from the tape"]})
    text = format_bench(res)
    assert "Result: FAIL. 3 m is 72.0 cm from the tape." in text
    assert "Before giving the idea up: the watch's sound is compressed" in text


# ---------------------------------------------------------------- --hits


def made_up_court(folder: Path, d_clap: float = 4.0, d_hit: float = 4.3, n_hits: int = 6, w_strings: float = 0.55,
                  seed: int = 11, watch_rate: int = 16000) -> dict[str, Any]:
    """A MADE-UP court recording: 5 claps, n_hits racket + front-wall sounds, 5 claps, on two clocks."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    d_wall_phone, d_wall_watch = 9.0, 5.0
    phone_t, phone_lv, watch_t, watch_lv, hits = [], [], [], [], []
    slope = 1.0 + DRIFT_PPM * 1e-6

    def heard(t: float, d_phone: float, d_watch: float, lv_phone: float, lv_watch: float) -> None:
        phone_t.append(t + d_phone / C20)
        phone_lv.append(lv_phone)
        watch_t.append(WATCH_START_S + slope * (t + d_watch / C20))
        watch_lv.append(lv_watch)

    t = 1.0
    for _ in range(5):
        heard(t, d_clap, W_HANDS, 0.25, 0.6)
        t += 0.45
    t += 1.5
    for _ in range(n_hits):
        hits.append(t)
        heard(t, d_hit, w_strings, 0.4, 0.8)
        heard(t + 0.122 + rng.normal(0, 0.005), d_wall_phone, d_wall_watch, 0.3, 0.1)
        t += 2.5 + rng.uniform(-0.3, 0.3)
    t += 0.5
    for _ in range(5):
        heard(t, d_clap, W_HANDS, 0.25, 0.6)
        t += 0.45
    phone = court_audio(phone_t, phone_lv, duration_s=t + 1.0, rate=48000, seed=seed + 1)
    watch = court_audio(watch_t, watch_lv, duration_s=max(watch_t) + 1.5, rate=watch_rate, seed=seed + 2)
    export = folder / "watch-export"
    rec = watch_recording(np.array(hits) + WATCH_START_S, kinds=["swing"] * n_hits, duration_s=max(watch_t) + 2.0,
                          seed=seed + 3)
    write_watch_export(export, rec)
    write_wav(export / "Microphone.wav", watch.samples, watch_rate)
    clip = write_wav(folder / "GC_court.wav", phone.samples, 48000)
    return {"clip": clip, "export": export, "d_hit": d_hit, "d_clap": d_clap, "n_hits": n_hits}


@pytest.fixture(scope="module")
def court(tmp_path_factory) -> dict[str, Any]:
    return made_up_court(tmp_path_factory.mktemp("made_up_court"))


def test_hits_mode_recovers_a_known_made_up_contact_distance(court, cli, capsys) -> None:
    res = run_hits(court["clip"], court["export"], distance_m=court["d_clap"])
    assert res["n_hits"] == court["n_hits"] and not res["skipped"], res
    assert abs(res["mean_m"] - court["d_hit"]) < 0.03, res
    assert all(abs(h["distance_m"] - court["d_hit"]) < 0.06 for h in res["hits"])
    assert res["tie"]["drift_corrected"]
    assert cli.main([str(court["clip"]), str(court["export"]), "--hits", "--distance-m", str(court["d_clap"])]) == 0
    out = capsys.readouterr().out
    assert "Watch to strings 0.55 m (ASSUMED" in out and "watch to clapping hands 0.1 m (ASSUMED" in out
    assert f"Mean {res['mean_m']:.3f} m from {court['n_hits']} hits" in out


def test_hits_mode_needs_the_clap_distance(court, cli, capsys) -> None:
    assert cli.main([str(court["clip"]), str(court["export"]), "--hits"]) == 1
    assert "--hits needs --distance-m" in capsys.readouterr().out


# ---------------------------------------------------------------- the printed report, --json, and no writes


def test_json_parses_and_matches_the_printed_numbers(good, cli, capsys) -> None:
    assert cli.main([str(good["clip"]), str(good["export"])]) == 0
    text = capsys.readouterr().out
    assert cli.main([str(good["clip"]), str(good["export"]), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] and data["exploratory"] and data["mode"] == "bench"
    assert text.startswith("MIC BENCH: EXPLORATORY, not a claim. Nothing is saved")
    assert "MOCK input" in text and "Result: PASS" in text and data["rule"]["pass"]
    for r in data["marks"]:
        if r["tie"]:
            assert f"{r['se_cm']:.1f} cm" in text
            continue
        start = "  " + f"{r['mark_m']:g} m".ljust(7) + f"{r['distance_m']:.3f} m"
        line = next(ln for ln in text.splitlines() if ln.startswith(start))
        for value in (f"{r['error_cm']:+.1f} cm", f"{r['spread_cm']:.1f} cm", f"{r['se_cm']:.1f} cm",
                      f"({r['tie_part_cm']:.1f} cm)", f"{r['claps_used']} of {r['claps_heard']} heard"):
            assert value in line, (value, line)
    stm = data["sound_to_motion"]
    assert f"sound clock + {stm['offset_mid_s']:.4f} s" in text and f"{stm['spread_ms']:.2f} ms" in text
    assert f"drift {data['tie']['drift_ppm']:+.1f} ppm +- {data['tie']['drift_se_ppm']:.1f}" in text


def test_no_mode_writes_anything(tmp_path: Path, good, court, cli, capsys) -> None:
    folder = tmp_path / "made_up_untouched"
    shutil.copytree(good["export"], folder / "watch-export")
    shutil.copy(good["zip"], folder / "watch-export.zip")
    shutil.copy(good["clip"], folder / "IMG_0001.wav")
    shutil.copytree(court["export"], folder / "court-export")
    shutil.copy(court["clip"], folder / "GC_court.wav")
    before = snapshot(folder)
    results_before = RESULTS.stat().st_mtime_ns if RESULTS.exists() else None
    clip, export, zipped = folder / "IMG_0001.wav", folder / "watch-export", folder / "watch-export.zip"
    runs = [
        [str(clip), str(export)], [str(clip), str(zipped), "--json"], [str(clip), str(zipped), "--temp-c", "12"],
        [str(clip), str(export), "--marks", "1,2,1"],  # the wrong number of groups
        [str(folder / "GC_court.wav"), str(folder / "court-export"), "--hits", "--distance-m", "4", "--json"],
        ["--bench", str(tmp_path / "made_up_missing")],
    ]
    codes = [cli.main(r) for r in runs]
    capsys.readouterr()
    assert codes == [0, 0, 0, 1, 0, 2]
    assert snapshot(folder) == before
    assert (RESULTS.stat().st_mtime_ns if RESULTS.exists() else None) == results_before
    assert not (tmp_path / "made_up_missing").exists()


def test_with_no_paths_it_reads_the_bench_folder(tmp_path: Path, good, cli, capsys) -> None:
    folder = tmp_path / "bench-mic"
    folder.mkdir()
    shutil.copy(good["clip"], folder / "IMG_0001.wav")
    shutil.copy(good["zip"], folder / "watch-export.zip")
    assert cli.main(["--bench", str(folder)]) == 0
    assert "Result: PASS" in capsys.readouterr().out
    shutil.copy(good["clip"], folder / "IMG_0002.wav")
    assert cli.main(["--bench", str(folder)]) == 1
    assert "2 phone clips" in capsys.readouterr().out
