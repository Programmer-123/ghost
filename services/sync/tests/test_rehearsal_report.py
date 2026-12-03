"""scripts/rehearsal_report.py (Plan Prompt 6) on made-up sessions: MOCK only, no real recordings, no API.

The end-to-end session is one watch export under four phone recordings, each with three
claps at both ends and ten silent shadow swings between them. Recording 1 swings past the
watch's 2000 deg/s limit, recording 2 rolls the forearm open then closed, recording 3
sweeps less then more before the fastest moment, recording 4 is a GhostCapture clip with
its sidecar, and the stock Camera clips turn their sound down after each run of claps.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.special import expit

from acoustic.audio import Audio
from acoustic.synth import court_audio
from sync.synth import EPOCH_NS, forearm_pose, knock, swing_gyro_recording, write_watch_export
from wrist.impact import G
from wrist.load import Recording

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "services" / "capture" / "tests" / "fixtures" / "example_sidecar.json"
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                  reason="needs ffmpeg")


def _module():
    spec = importlib.util.spec_from_file_location("rehearsal_report", ROOT / "scripts" / "rehearsal_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rr = _module()


# ---------- session.yaml ----------

def test_session_defaults_say_what_was_assumed(tmp_path):
    s = rr.load_session(tmp_path)
    assert (s["hand"], s["behind_m"], s["height_m"], s["swings"], s["confirmed"]) == ("right", 3.5, 1.3, 10, False)
    assert len(s["assumed"]) == 3 and not s["exists"]
    (tmp_path / "session.yaml").write_text("hand: left\nphone: {behind_m: 2.5, height_m: 1.1}\nconfirmed: true\n"
                                           "watch: {forearm_axis: -x}\nrecordings: {1: IMG_1.MOV, 4: GC_a.mov}\n")
    s = rr.load_session(tmp_path)
    assert (s["hand"], s["behind_m"], s["height_m"], s["forearm_axis"]) == ("left", 2.5, 1.1, "-x")
    assert s["recordings"] == {1: "IMG_1.MOV", 4: "GC_a.mov"} and s["confirmed"] and not s["assumed"]


@pytest.mark.parametrize("text", ["feed: tap\n", "hand: both\n", "recordings: {5: IMG_1.MOV}\n",
                                  "watch: {forearm_axis: w}\n"])
def test_a_bad_session_yaml_fails_when_read(tmp_path, text):
    (tmp_path / "session.yaml").write_text(text)
    with pytest.raises(ValueError):
        rr.load_session(tmp_path)


def test_init_writes_the_template_once_and_it_reads_back(tmp_path):
    folder = tmp_path / "2026-12-02-pilot-home"  # a new session.yaml needs a name by measure/session_name.py's rule
    phone = folder / "phone"
    phone.mkdir(parents=True)
    for name in ("IMG_0002.MOV", "IMG_0001.MOV", "IMG_0003.MOV", "GC_20261202T190500Z_B01.mov", "notes.txt"):
        (phone / name).write_bytes(b"")
    (phone / "GC_20261202T190500Z_B01.json").write_text("{}")
    path = rr.init_session(folder)
    text = path.read_text(encoding="utf-8")
    for needle in ("feed: none", "confirmed: false", "hand: right", "behind_m: 3.5", "CHECK"):
        assert needle in text, needle
    s = rr.load_session(folder)
    # No clock times in empty files, so the stock clips go in name order; the GhostCapture clip is 4.
    assert s["recordings"] == {1: "IMG_0001.MOV", 2: "IMG_0002.MOV", 3: "IMG_0003.MOV", 4: "GC_20261202T190500Z_B01.mov"}
    with pytest.raises(FileExistsError):
        rr.init_session(folder)
    assert path.read_text(encoding="utf-8") == text


def test_recordings_from_session_yaml_must_name_real_clips(tmp_path):
    clips = [tmp_path / "IMG_9.MOV", tmp_path / "IMG_8.MOV"]
    mapping, how = rr.assign_recordings(clips, {"recordings": {2: "img_9.mov", 1: "IMG_8.MOV"}})
    assert mapping == {1: clips[1], 2: clips[0]} and how == "from session.yaml"
    with pytest.raises(ValueError, match="recording 3"):
        rr.assign_recordings(clips, {"recordings": {3: "IMG_7.MOV"}})


# ---------- the measures ----------

def _gain_dips(x: np.ndarray, rate: int, claps: list[float], dip_db: float = -10.0, recover_s: float = 1.0) -> np.ndarray:
    """What an automatic gain control would do: turn the sound down just after each run of claps, then recover."""
    y = x.copy()
    t = np.arange(y.size) / rate
    g0 = 10 ** (dip_db / 20)
    for run in rr.clap_runs(claps):
        after = t >= run[-1] + 0.05
        y[after] *= 1 - (1 - g0) * np.exp(-(t[after] - run[-1] - 0.05) / recover_s)
    return y


def test_the_background_after_a_run_of_claps_shows_a_gain_dip_and_not_a_flat_line():
    claps = [1.0, 1.45, 1.9, 8.0, 8.45, 8.9]
    a = court_audio(claps, [0.25] * 6, duration_s=12.0, seed=1, tail_level=0.02)
    flat = rr.background_change(a, claps)
    dipped = rr.background_change(Audio(_gain_dips(a.samples, a.rate, claps), a.rate, a.source, a.rate), claps)
    assert len(flat["runs"]) == len(dipped["runs"]) == 2
    assert abs(flat["median_change_db"]) <= rr.AGC_FLAT_DB
    assert dipped["median_change_db"] <= rr.AGC_DOWN_DB
    assert len(dipped["curves_db"]) == 2 and len(dipped["curves_db"][0]) == len(dipped["curve_t"])


def test_roll_is_the_turn_about_the_forearm_from_face_up():
    t, x = np.array([0.0]), np.array([1.0, 0.0, 0.0])
    for deg in (-60.0, -12.0, 0.0, 25.0, 90.0):
        r, vert = rr.roll_deg(Rotation.from_euler("x", [[deg]], degrees=True), t, x, 0.0)
        assert r == pytest.approx(deg, abs=1e-6) and vert == pytest.approx(0.0, abs=1e-9)
        # Rolled first, then swung round the vertical: the roll is unchanged.
        r, _ = rr.roll_deg(Rotation.from_euler("xz", [[deg, 70.0]], degrees=True), t, x, 0.0)
        assert r == pytest.approx(deg, abs=1e-6)
    _, vert = rr.roll_deg(Rotation.from_euler("y", [[-80.0]], degrees=True), t, x, 0.0)  # forearm pointing up
    assert vert > rr.VERTICAL_COS


def test_the_heading_change_runs_from_the_top_of_the_backswing_to_the_fastest_moment():
    t = np.arange(0.0, 3.0, 0.01)
    theta = np.radians(160.0) * expit((t - 1.5) / (0.25 / 8))
    gyro = np.zeros((t.size, 3))
    gyro[:, 2] = np.gradient(theta, t)
    rec = Recording(t=t, acc=np.zeros((t.size, 3)), gyro=gyro, quat=None, rate_hz=100.0, orientation="none",
                    mock=True, source="test (MOCK)")
    change, t_top = rr.heading_change_deg(Rotation.from_euler("z", theta[:, None]), rec, np.array([1.0, 0.0, 0.0]), 1.5)
    assert change == pytest.approx(80.0, abs=1.0) and t_top < 1.2


def test_two_groups_separate_only_with_no_overlap_and_a_gap_of_two_spreads():
    sep = rr.separation([10, 12, 11, 13, 12], [-10, -12, -11, -13, -12])
    assert sep["separate"] and sep["gap"] == pytest.approx(23.2) and not sep["overlap"]
    assert not rr.separation([1, 2, 3, 4, 5], [4, 5, 6, 7, 8])["separate"]  # they overlap
    assert not rr.separation([0, 10, 0, 10], [11, 21, 11, 21])["separate"]  # apart, but within two spreads
    assert rr.separation([1.0], [2.0, 3.0])["separate"] is None


def test_a_swing_is_tracked_only_with_the_whole_arm_seen_and_no_long_gap():
    fps, step = 240.0, 4
    t = np.arange(0.0, 10.0, step / fps)
    vis, img = np.ones((t.size, 33)), np.zeros((t.size, 33, 3))
    vis[(t > 4.95) & (t < 5.05), 14] = 0.1  # elbow lost for 100 ms at the second swing
    img[(t > 7.005) & (t < 7.025), 16, 0] = np.nan  # wrist lost for one frame at the third
    pose = {"t_audio": t, "vis": vis, "img": img, "fps": fps, "step": step}
    out = rr.arm_tracking(pose, [2.0, 5.0, 7.0, 20.0], "right")
    assert [o["tracked"] for o in out] == [True, False, True, None]
    assert out[1]["longest_gap_s"] >= 0.08 and out[2]["longest_gap_s"] == pytest.approx(step / fps)
    assert rr.arm_tracking(pose, [5.0], "left")[0]["tracked"]  # the left arm was seen throughout


def test_the_no_clap_fallback_finds_the_offset_from_motion_alone():
    swings = 4.0 + 5.0 * np.arange(11) + np.random.default_rng(2).uniform(-1.0, 1.0, 11)  # a swing every ~5 s
    pose = forearm_pose(swings, 60.0)
    pose.update(t_audio=pose["t"], step=1)
    rec = swing_gyro_recording(swings + 12.0, 120.0)
    fb = rr.motion_fallback(pose, rec, "right", guess=12.4, window=3.0)
    assert fb["offset_mid_s"] == pytest.approx(12.0, abs=0.005) and fb["unc_ms"] < 10.0


def test_c3_keeps_the_keys_other_scripts_own(tmp_path):
    res = {"clock_session": {"n": 24, "rms_ms": 1.23456, "worst_ms": 2.5},
           "clock": {1: {"rms_ms": 1.0, "events_used": "claps"}, 2: {"error": "x"}, 3: {"rms_ms": 4.0, "events_used": "any"}},
           "session": {"session": "2026-12-02-home"}}
    previous = {"claim": "C3 kept", "sync_rms_ms_bench": 0.9, "result": "bench: 0.9 ms"}
    entry = rr.c3_home_entry(previous, res, ROOT / "docs" / "showcase" / "rehearsal-report.md")
    assert entry["claim"] == "C3 kept" and entry["sync_rms_ms_bench"] == 0.9 and entry["result"] == "bench: 0.9 ms"
    assert entry["sync_rms_ms_home"] == 1.235 and entry["home_claps"] == 24 and entry["home_recordings"] == 1
    assert entry["home_report"] == "docs/showcase/rehearsal-report.md"
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"c1": {"result": "kept"}}))
    rr.write_results(path, entry)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["c1"] == {"result": "kept"} and data["c3"]["sync_rms_ms_home"] == 1.235


# ---------- a whole made-up session ----------

SWINGS = [4.0 + 2.2 * k for k in range(10)]  # phone seconds (true time) in every recording
SWEEP_DUR_S = 0.25
REC = {  # watch seconds at phone second 0, clip length, each swing's sweep and forearm roll (deg)
    1: {"name": "IMG_0101.MOV", "offset": 20.37, "seconds": 30.0, "sweeps": [300.0] * 10, "rolls": [0.0] * 10,
        "lost": (3, 7)},
    2: {"name": "IMG_0102.MOV", "offset": 60.81, "seconds": 31.0, "sweeps": [180.0] * 10,
        "rolls": [12.0, 14.0, 11.0, 13.0, 12.0, -12.0, -11.0, -13.0, -12.0, -14.0]},
    3: {"name": "IMG_0103.MOV", "offset": 101.24, "seconds": 30.5,
        "sweeps": [160.0, 158.0, 163.0, 161.0, 159.0, 200.0, 203.0, 198.0, 201.0, 199.0],
        "rolls": [0.0, 1.0, -1.0, 0.0, 1.0, 0.0, -1.0, 1.0, 0.0, -1.0],
        "ahead": [0.15, 0.17, 0.14, 0.16, 0.15, -0.05, -0.04, -0.06, -0.05, -0.03]},
    4: {"name": "GC_20261202T190500Z_B01.mov", "offset": 140.52, "seconds": 30.0, "sweeps": [300.0] * 10,
        "rolls": [0.0] * 10},
}
BEHIND_M = 3.0
WATCH_S = 180.0
LIMIT_DPS = 2000.0


def _claps(r: dict) -> list[float]:
    """True clap times (phone seconds): three at the start and three at the end."""
    end = r["seconds"] - 3.0
    return [1.0, 1.45, 1.9, end, end + 0.45, end + 0.9]


def _theta(t: np.ndarray, sweeps: list[float]) -> np.ndarray:
    scale = SWEEP_DUR_S / 8
    return sum(np.radians(w) * expit((t - s) / scale) for s, w in zip(SWINGS, sweeps))


def _watch(folder: Path) -> Path:
    """The watch for the whole session: rolled, then swung round the vertical, and a still knock at each clap."""
    rng = np.random.default_rng(7)
    t = np.arange(0.0, WATCH_S, 0.01)
    theta, dtheta = np.zeros_like(t), np.zeros_like(t)
    alpha, dalpha = np.zeros_like(t), np.zeros_like(t)
    acc = np.zeros((t.size, 3))
    acc[:, 2] = G
    for r in REC.values():
        for s, sweep, roll in zip(SWINGS, r["sweeps"], r["rolls"]):
            tw = r["offset"] + s
            e = expit((t - tw) / (SWEEP_DUR_S / 8))
            theta += np.radians(sweep) * e
            dtheta += np.radians(sweep) * e * (1 - e) / (SWEEP_DUR_S / 8)
            up, down = expit((t - tw + 0.35) / 0.03), expit((t - tw - 0.45) / 0.03)  # roll in before, out after
            alpha += np.radians(roll) * (up - down)
            dalpha += np.radians(roll) * (up * (1 - up) - down * (1 - down)) / 0.03
            acc[:, 0] -= 3.0 * G * np.exp(-0.5 * ((t - tw) / 0.12) ** 2)  # the swing's pull along the forearm
        for c in _claps(r):
            d = rng.normal(size=3)
            acc += 8.0 * G * knock(t, r["offset"] + c, 0.008, 0.015)[:, None] * (d / np.linalg.norm(d))
    # Body rates of R = Rz(theta) Rx(alpha): rolled about the forearm (x), then turned about the vertical.
    gyro = np.column_stack([dalpha, dtheta * np.sin(alpha), dtheta * np.cos(alpha)])
    gyro += rng.normal(0, np.radians(0.5), gyro.shape)
    gyro[:, 2] = np.clip(gyro[:, 2], -np.radians(LIMIT_DPS), np.radians(LIMIT_DPS))  # the sensor's limit
    acc += rng.normal(0, 0.02 * G, acc.shape)
    rec = Recording(t=t, acc=acc, gyro=gyro, quat=None, rate_hz=100.0, orientation="none", mock=True,
                    source="synthetic home rehearsal watch (MOCK)")
    return write_watch_export(folder, rec)


def _clip(path: Path, r: dict, agc: bool, created_unix_s: float | None) -> Path:
    heard = [c + BEHIND_M / 343.0 for c in _claps(r)]
    audio = court_audio(heard, [0.25] * len(heard), duration_s=r["seconds"], seed=len(path.name), tail_level=0.02)
    x = _gain_dips(audio.samples, audio.rate, heard) if agc else audio.samples
    wav = path.with_suffix(".wav")
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(audio.rate)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=gray:s=64x36:r=240:d={r['seconds']}",
           "-i", str(wav), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-t", str(r["seconds"])]
    if created_unix_s is not None:  # the stock Camera app's creation time, to the second
        stamp = datetime.fromtimestamp(math.floor(created_unix_s), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        cmd += ["-metadata", f"creation_time={stamp}"]
    subprocess.run(cmd + ["-f", "mov", str(path)], check=True)
    wav.unlink()
    return path


def _sidecar(clip: Path, frames: int, first_audio_unix_s: float) -> None:
    side = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    side["video_file"] = clip.name
    side["frames"].update({"frame_times_us": [round(i / 240 * 1e6) for i in range(frames)], "count": frames,
                           "dropped_by_camera": 0, "dropped": []})
    side["clock"]["first_audio_sample_utc_ms"] = first_audio_unix_s * 1000
    side["clock"]["first_video_frame_utc_ms"] = first_audio_unix_s * 1000
    clip.with_suffix(".json").write_text(json.dumps(side), encoding="utf-8")


def _fake_pose(clip, start_s: float, end_s: float, step: int, info: dict) -> dict:
    """Pose as MediaPipe would give it from behind: the forearm turning with the watch, the front ankle placed
    so the wrist is `ahead` metres in front of it at each fastest moment, and the elbow lost where asked."""
    r = next(r for r in REC.values() if r["name"] == Path(clip).name)
    fps = 240.0
    t = np.arange(math.ceil(start_s * fps), math.floor(end_s * fps), step) / fps
    th = _theta(t, r["sweeps"])
    elbow = np.array([0.25, -0.1, 0.0])
    world = np.zeros((t.size, 33, 3))
    world[:, 12] = [0.2, -0.45, 0.0]
    world[:, 14] = elbow
    world[:, 16] = elbow + 0.28 * np.column_stack([np.cos(th), np.zeros_like(t), np.sin(th)])
    for s, ahead in zip(SWINGS, r.get("ahead", [0.0] * 10)):
        wrist_z = elbow[2] + 0.28 * np.sin(_theta(np.array([s]), r["sweeps"])[0])
        near = np.abs(t - s) <= 1.0
        world[near, 27, 2] = wrist_z - ahead  # the front ankle (larger z: further from the camera)
        world[near, 28, 2] = wrist_z - ahead - 0.4
    img = np.zeros((t.size, 33, 3))
    img[:, :, :2] = [30.0, 20.0]
    img[:, 12, :2], img[:, 14, :2], img[:, 16, :2] = [36.0, 10.0], [42.0, 16.0], [48.0, 20.0]
    vis = np.ones((t.size, 33))
    for k in r.get("lost", ()):
        vis[np.abs(t - SWINGS[k]) <= 0.05, 14] = 0.2
    return {"fps": fps, "size": (64, 36), "t": t, "t_audio": t, "img": img, "world": world, "vis": vis,
            "shift_s": 0.0, "step": step}


@pytest.fixture(scope="module")
def home(tmp_path_factory) -> dict:
    folder = tmp_path_factory.mktemp("rehearsal") / "2026-12-02-home"
    (folder / "phone").mkdir(parents=True)
    _watch(folder / "watch" / "2026-12-02_18-30-00")
    start = EPOCH_NS / 1e9  # the watch export's clock start
    for n, r in REC.items():
        clip = folder / "phone" / r["name"]
        if n == 4:
            _clip(clip, r, agc=False, created_unix_s=None)
            _sidecar(clip, int(r["seconds"] * 240), start + r["offset"])
        else:
            _clip(clip, r, agc=True, created_unix_s=start + r["offset"])
    (folder / "session.yaml").write_text("session: 2026-12-02-home\nconfirmed: true\nhand: right\nfeed: none\n"
                                         f"phone:\n  height_m: 1.3\n  behind_m: {BEHIND_M}\n", encoding="utf-8")
    out = folder.parent / "report" / "rehearsal-report.md"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rr, "run_pose", _fake_pose)
        res = rr.write_report(folder, out, json_out=folder.parent / "numbers" / "rehearsal.json")
    return {"folder": folder, "out": out, "res": res, "text": out.read_text(encoding="utf-8")}


def _line(res: dict, start: str) -> str:
    return next(x for x in res["lines"] if x.startswith(start))


@needs_ffmpeg
def test_the_report_finds_each_recording_and_says_it_is_mock(home):
    res, text = home["res"], home["text"]
    assert text.startswith("# Rehearsal report (MOCK): 2026-12-02-home") and "**MOCK" in text
    assert res["mapping"] == {n: r["name"] for n, r in REC.items()} and res["mapping_how"].startswith("guessed")
    assert {n: f["app"] for n, f in res["files"].items()} == {1: "stock Camera", 2: "stock Camera", 3: "stock Camera",
                                                              4: "GhostCapture"}
    assert all(abs(f["fps"] - 240.0) < 0.5 and f["dropped"] == 0 and not f["stopped_early"] for f in res["files"].values())
    assert {n: len(ss) for n, ss in res["swings"].items()} == {1: 10, 2: 10, 3: 10, 4: 10}
    for needle in ("## 1. Files", "## 2. Clock", "## 3. Watch range", "## 4. Open against closed",
                   "## 5. Early against late", "## 6. Body from behind", "## 7. Automatic gain", "## 8. Speed",
                   "## Yes or no", "## What to change on court tomorrow"):
        assert needle in text, needle
    img = home["out"].parent / "img"
    for name in ("rehearsal-files.png", "rehearsal-clock.png", "rehearsal-rotation.png", "rehearsal-open-closed.png",
                 "rehearsal-early-late.png", "rehearsal-arm.jpg", "rehearsal-gain.png"):
        assert (img / name).stat().st_size > 1000, name
    numbers = json.loads((home["folder"].parent / "numbers" / "rehearsal.json").read_text(encoding="utf-8"))
    assert numbers["clock_session"]["n"] == 24 and numbers["mock"] is True


@needs_ffmpeg
def test_the_clock_matches_every_clap_and_the_motion_fallback_lands_near_it(home):
    res = home["res"]
    for n, r in REC.items():
        c = res["clock"][n]
        assert c["n_impacts"] == 6 and c["events_used"] == "claps"
        # The watch times a knock part-way up its rise, a few ms after it starts.
        assert 0.0 < 1000 * (c["offset_mid_s"] - r["offset"]) < 6.0
        assert abs(res["fallback"][n]["minus_claps_ms"]) < rr.FALLBACK_OK_MS
    assert res["clock_session"]["rms_ms"] < 1.0 and res["clock_session"]["n"] == 24
    # The stock clips' start times come from their creation time (whole seconds), GhostCapture's from its sidecar.
    assert "| +0.37" in home["text"] and "s (file creation time) | claps |" in home["text"]
    assert "s (GhostCapture sidecar) | claps |" in home["text"]
    assert _line(res, "- Clock error on claps").startswith("- Clock error on claps is 3 ms or less: yes (rms ")
    assert _line(res, "- Sync without claps").startswith("- Sync without claps works as a fallback: yes (lands ")


@needs_ffmpeg
def test_the_watch_answers(home):
    res = home["res"]
    assert res["range"]["flat"] and res["range"]["axis"] == "z" and res["range"]["top_dps"] == pytest.approx(LIMIT_DPS, rel=0.01)
    assert sum(res["range"]["reached"][1]) == 10 and sum(res["range"]["reached"][2]) == 0
    assert _line(res, "- Rotation flat-tops") == ("- Rotation flat-tops: yes (largest value 2000 deg/s, reached in 10 "
                                                  "of 10 full-speed swings)")
    assert res["forearm_axis"]["axis"] == "x"
    oc = res["open_closed"]
    assert oc["separate"] and oc["mean"][0] == pytest.approx(12.4, abs=2.0) and oc["mean"][1] == pytest.approx(-12.4, abs=2.0)
    assert _line(res, "- Open and closed face separate in the watch").startswith("- Open and closed face separate in "
                                                                               "the watch: yes (gap ")
    el = res["early_late"]
    assert el["heading"]["separate"] and el["heading"]["mean"][0] == pytest.approx(80.0, abs=4.0)
    assert el["heading"]["mean"][1] == pytest.approx(100.0, abs=4.0)
    assert el["roll"]["separate"] is False
    assert "Yes. What separates them: watch heading change from the top of the backswing" in home["text"]


@needs_ffmpeg
def test_the_camera_and_sound_answers(home):
    res = home["res"]
    assert [t["tracked"] for t in res["tracking"][1]] == [True, True, True, False, True, True, True, False, True, True]
    assert _line(res, "- Arm tracked from behind") == "- Arm tracked from behind in 8 of 10 swings or better: yes (38 of 40)"
    assert res["early_late"]["camera"]["separate"]
    assert res["early_late"]["camera"]["mean"][0] == pytest.approx(0.154, abs=0.01)
    stock = [g["median_change_db"] for n, g in res["gain"].items() if n != 4]
    assert all(x <= rr.AGC_DOWN_DB for x in stock) and abs(res["gain"][4]["median_change_db"]) <= rr.AGC_FLAT_DB
    assert _line(res, "- Stock Camera turns its volume down").startswith("- Stock Camera turns its volume down after a "
                                                                        "clap: yes (background -")
    assert _line(res, "- App files are 240 fps").startswith("- App files are 240 fps with 48 kHz sound and full "
                                                           "sidecars: yes (GC_20261202T190500Z_B01.mov: 240.0 fps")
    assert abs(res["speed"]["frames"] - 240) <= 1 and res["speed"]["recording"] == 1
    assert "Record with GhostCapture" in home["text"]


@needs_ffmpeg
def test_the_command_on_a_mock_session_never_touches_results(home, tmp_path, capsys):
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"c1": {"result": "kept"}}), encoding="utf-8")
    before = results.read_text(encoding="utf-8")
    out = tmp_path / "r" / "rehearsal-report.md"
    assert rr.main([str(home["folder"]), "--out", str(out), "--results", str(results),
                    "--json", str(tmp_path / "n.json"), "--no-pose"]) == 0
    printed = capsys.readouterr().out
    assert "MOCK input: results.json not touched." in printed and "- Rotation flat-tops: yes" in printed
    assert results.read_text(encoding="utf-8") == before
    text = out.read_text(encoding="utf-8")
    assert "- Arm tracked from behind in 8 of 10 swings or better: not measured" in text
    assert "- Sync without claps works as a fallback: not measured" in text
    assert "pose was skipped (--no-pose)" in text
    assert not list(home["folder"].rglob("*.png"))  # nothing written beside the recordings


def test_a_folder_with_no_clips_writes_nothing(tmp_path, capsys):
    out = tmp_path / "r.md"
    assert rr.main([str(tmp_path), "--out", str(out), "--json", str(tmp_path / "n.json")]) == 1
    assert not out.exists() and "Nothing was written" in capsys.readouterr().out
