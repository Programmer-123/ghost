"""measure.build: the arithmetic, the session reader, and a tiny synthetic session end to end.

Every recording here is MOCK: synthetic sound (acoustic.synth) and made-up sidecars.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from acoustic.flight import estimate_flight
from acoustic.geometry import load_geometry
from acoustic.synth import drive_session
from coach.hit_table import FEATURE_COLUMNS, HIT_TABLE_COLUMNS, OUTCOME_COLUMNS
from coach.hits import check_columns, read_parquet
from measure import build
from measure.build import (TABLE_COLUMNS, ball_numbers, build_session, column_type, empty_row, finish_rows,
                           is_clean, main)
from measure.frames import FrameClock, FrameError, frame_clock
from measure.session import SessionError, load_session
from measure.timing import travel_s

SESSION_YAML = """\
hand: right
phone: {from_front_wall_m: 9.5, from_forehand_wall_m: 3.2, height_m: 1.3, spot: A}
hitting_spot: {from_front_wall_m: 5.0, from_forehand_wall_m: 1.0}
feed: none
player_height_m: 1.78
"""
START_MS = 1_796_300_000_000.0  # some time on 3 Dec 2026, ms since 1970


def _write_wav(path: Path, x: np.ndarray, rate: int) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return path


def _sidecar(block: str, duration_s: float, start_ms: float = START_MS, fps: float = 240.0,
             drop: int | None = None) -> dict:
    n = int(duration_s * fps)
    us = np.round(np.arange(n) * 1e6 / fps).astype(int)
    if drop is not None:
        us = np.delete(us, drop)
    return {
        "schema": "ghostcapture-sidecar/1",
        "block": block,
        "clock": {"first_video_frame_utc_ms": start_ms, "first_audio_sample_utc_ms": start_ms},
        "recording": {"duration_s": duration_s},
        "frames": {"count": int(us.size), "frame_times_us": us.tolist()},
        "video": {"fps": fps},
    }


def _session(tmp_path: Path, name: str = "2026-12-03-synth", yaml: str = SESSION_YAML) -> Path:
    folder = tmp_path / "raw" / name
    (folder / "phone").mkdir(parents=True)
    (folder / "session.yaml").write_text(yaml)
    return folder


def _add_clip(folder: Path, stem: str, block: str | None, seed: int, n_hits: int = 4,
              start_ms: float = START_MS) -> dict:
    audio, truth = drive_session(n_hits=n_hits, rate=48000, seed=seed)
    _write_wav(folder / "phone" / f"{stem}.wav", audio.samples, audio.rate)
    if block is not None:
        sc = _sidecar(block, audio.duration_s, start_ms=start_ms)
        (folder / "phone" / f"{stem}.json").write_text(json.dumps(sc))
    return truth


# ---- arithmetic -------------------------------------------------------------------------------------

def test_every_contract_column_has_a_storage_type():
    assert TABLE_COLUMNS[: len(HIT_TABLE_COLUMNS)] == HIT_TABLE_COLUMNS
    assert column_type("hit_no") == column_type("contact_frame") == "int"
    assert column_type("clean") == column_type("side_wall_first") == "bool"
    assert column_type("fps_real") == column_type("minutes_since_warmup") == "float"
    assert column_type("speed_launch_mps") == column_type("sync_unc_ms") == "float"
    for c in ("hit_id", "block", "event", "feed", "src_contact", "flags", "cam_spot", "scale_source"):
        assert column_type(c) == "str"


def test_frame_clock_trusts_the_sidecar_and_finds_the_nearest_frame():
    sc = _sidecar("A1", 2.0, drop=100)  # one dropped frame
    fc = frame_clock(Path("clip.mov"), sc, {"video_start_s": 0.010, "audio_start_s": 0.0})
    assert fc.source.startswith("GhostCapture")
    assert fc.fps == pytest.approx(240.0, abs=0.01)  # the dropped frame's gap is left out
    assert fc.t[0] == pytest.approx(0.010)
    # Frame 100 was dropped, so the frame after it is frame index 100 at time 101 / 240 + 0.010.
    assert fc.index_of(0.010 + 101 / 240) == 100
    assert fc.index_of(0.010 + 50 / 240 + 0.001) == 50
    assert fc.index_of(-1.0) is None and fc.index_of(10.0) is None and fc.index_of(None) is None
    assert frame_clock(Path("clip.wav"), sc, {}) is None


def test_frame_clock_refuses_times_that_go_backwards():
    sc = _sidecar("A1", 1.0)
    sc["frames"]["frame_times_us"][5] = 0
    with pytest.raises(FrameError):
        frame_clock(Path("clip.mov"), sc, {})


def test_nearest_frame_at_the_ends():
    fc = FrameClock(t=np.array([0.0, 0.1, 0.2]), fps=10.0, source="test")
    assert fc.index_of(0.04) == 0 and fc.index_of(0.06) == 1 and fc.index_of(0.24) == 2
    assert fc.index_of(0.26) is None and fc.index_of(-0.06) is None


def test_ball_numbers_say_which_points_were_assumed(tmp_path):
    geo_path = tmp_path / "session.yaml"
    geo_path.write_text(SESSION_YAML)
    geo = load_geometry(geo_path)
    nums, why = ball_numbers(geo, 1.0, 0.0002, 1.125, 0.0003)
    est = estimate_flight(1.0, 1.125, geo, 0.0002, 0.0003)
    assert nums["speed_launch_mps"] == pytest.approx(est.speed_launch_mps, rel=1e-6)
    assert nums["flight_time_s"] == pytest.approx(est.flight_time_s, abs=1e-6)
    assert "speed uses the taped hitting spot" in why and "speed assumes the ball hit the target" in why
    contact = geo.contact + np.array([0.3, 0.1, -0.4])
    wall = geo.target + np.array([0.5, -0.4, 0.0])
    nums2, why2 = ball_numbers(geo, 1.0, 0.0002, 1.125, 0.0003, contact_xyz=contact, wall_xyz=wall, wall_unc_m=0.03)
    assert why2 == []
    assert nums2["speed_launch_mps"] != pytest.approx(nums["speed_launch_mps"], rel=1e-3)
    bad, why3 = ball_numbers(geo, 1.0, 0.0, 0.99, 0.0)  # wall before racket
    assert bad == {} and why3[0].startswith("no ball speed")


def _full_row() -> dict:
    row = empty_row()
    row.update({c: 1.0 for c in FEATURE_COLUMNS + OUTCOME_COLUMNS})
    row.update(src_contact="auto", src_wall_time="auto", src_wall_point="auto", side_wall_first=False)
    return row


def test_clean_needs_every_number_the_model_reads():
    assert is_clean(_full_row(), [])
    for c in FEATURE_COLUMNS + OUTCOME_COLUMNS:
        row = _full_row()
        row[c] = None
        assert not is_clean(row, []), c
        row[c] = float("nan")
        assert not is_clean(row, []), c
    assert not is_clean(_full_row(), ["possible feed"])
    assert not is_clean(_full_row(), ["not swinging"])
    assert is_clean(_full_row(), ["speed uses the taped hitting spot"])  # a caveat, not a doubt
    row = _full_row()
    row["side_wall_first"] = True
    assert not is_clean(row, [])
    row = _full_row()
    row["src_wall_point"] = "failed"
    assert not is_clean(row, [])
    row = _full_row()
    row["src_contact"] = "hand"  # fixed by hand is still clean
    assert is_clean(row, [])


def test_the_summary_names_what_stops_a_hit_being_clean_not_every_flag():
    # The 4K rehearsal (15 Dec, MOCK): at 60 fps every drive lost only hand_speed_mps, yet "Top reasons a hit isn't
    # clean" led with "speed uses the taped hitting spot", a caveat that never stops a hit being clean.
    from types import SimpleNamespace

    from measure.build import SEP, clean_blockers, format_summary, summarise

    def finished(row: dict, flags: list[str]) -> dict:
        row["flags"] = SEP.join(flags) or None
        row["clean"] = is_clean(row, flags)
        return row

    caveat = "speed uses the taped hitting spot"
    ok = finished(_full_row(), [caveat])
    assert ok["clean"] and clean_blockers(ok) == []
    slow = finished({**_full_row(), "hand_speed_mps": None}, [caveat, "hand speed not measured"])
    assert not slow["clean"] and clean_blockers(slow) == ["hand_speed_mps empty"]
    side = finished({**_full_row(), "side_wall_first": True}, [caveat])
    feed = finished(_full_row(), ["possible feed", caveat])
    lost = finished({**_full_row(), "wall_x_m": None, "src_wall_point": "failed"}, [caveat])
    assert clean_blockers(side) == ["side wall first"] and clean_blockers(feed) == ["possible feed"]
    assert clean_blockers(lost) == ["wall_x_m empty", "src_wall_point failed"]
    rows = [ok, slow, {**slow}, side, feed, lost]
    for r in rows:  # the same rule as is_clean, row by row
        assert (clean_blockers(r) == []) == r["clean"]
    for r in rows:
        r.setdefault("block", "B1")
    summary = summarise(SimpleNamespace(name="2026-12-20-mock", name_warning=None), rows, [], "not known")
    assert summary["not_clean_because"][0] == ("hand_speed_mps empty", 2)
    assert caveat not in dict(summary["not_clean_because"])
    assert dict(summary["top_reasons"])[caveat] == 6  # every flag is still counted there
    text = format_summary({**summary, "recordings": []}, [])
    assert text.index("What stops a hit being clean") < text.index("Top reasons")
    assert "  hand_speed_mps empty: 2" in text


def test_the_summary_shows_each_clips_sound_timing_for_its_wall_points():
    # The 4K rehearsal (15 Dec, MOCK): at 60 fps summary.json said whether weak wall turns were timed by sound,
    # clip by clip, but the build's screen never did, so the runbook's check after the build had nothing to read.
    from measure.build import format_summary

    def rec(clip: str, wall: dict | None) -> dict:
        return {"clip": clip, "block": "B1", "hits": 13, "fps_real": 60.0, "feed": "none", "watch": None,
                "wall_points": wall}

    wall = {"found": 5, "hits": 13, "failed": 8, "hand": 0}
    summary = {"session": "2026-12-20-mock", "hits": 39, "clips": 3, "clean": 0, "top_reasons": [],
               "warmup_end": "not known",
               "recordings": [rec("IMG_0001.MOV", {**wall, "sound_timing": "on: 5 reference turns, leave-one-out "
                                                   "5/5 inside 12.2 ms"}),
                              rec("IMG_0002.MOV", {**wall, "sound_timing": "off: 3 reference turns, 5 needed"}),
                              rec("IMG_0003.MOV", wall)]}  # 240 fps clips have no sound_timing
    lines = format_summary(summary, []).splitlines()
    at = [i for i, line in enumerate(lines) if line.startswith("  IMG_")]
    assert lines[at[0] + 1] == "    weak turns timed by sound: on: 5 reference turns, leave-one-out 5/5 inside 12.2 ms"
    assert lines[at[1] + 1] == "    weak turns timed by sound: off: 3 reference turns, 5 needed"
    assert sum("weak turns timed by sound" in line for line in lines) == 2


# ---- the session folder -------------------------------------------------------------------------------

def test_the_session_reader_finds_blocks_feeds_players_hands_and_watch_files(tmp_path):
    yaml = SESSION_YAML.replace("feed: none\n", "feed: tap\n") + (
        "feeds: {B2: drop}\n"
        "blocks: {IMG_0412: warmup}\n"
        "hands: {REF-L1: left}\n"
        "players: {REF-L1: ref2}\n"
        "player: p7\n")
    folder = _session(tmp_path, yaml=yaml)
    phone = folder / "phone"
    for stem in ("GC_20261203-101500_A1", "GC_20261203-103000_B2", "GC_20261203-110000_REF-L1", "IMG_0412", "odd"):
        (phone / f"{stem}.mov").write_bytes(b"")
    (phone / "GC_20261203-101500_A1.json").write_text(json.dumps(_sidecar("A1", 1.0, start_ms=START_MS + 1000)))
    (phone / "GC_20261203-103000_B2.json").write_text(json.dumps(_sidecar("B2", 1.0, start_ms=START_MS + 2000)))
    (phone / "GC_20261203-101500_A1_watch").mkdir()
    (folder / "watch").mkdir()
    (folder / "watch" / "GC_20261203-103000_B2_watch.zip").write_bytes(b"PK")
    s = load_session(folder)
    by = {t.clip.stem: t for t in s.takes}
    assert s.player == "p7" and s.cam_spot == "A" and s.player_height_m == 1.78
    assert by["GC_20261203-101500_A1"].block == "A1" and by["GC_20261203-101500_A1"].block_source == "GhostCapture sidecar"
    assert by["GC_20261203-110000_REF-L1"].block == "REF-L1"  # from the GhostCapture name
    assert by["IMG_0412"].block == "warmup" and by["odd"].block == "odd"
    assert by["GC_20261203-101500_A1"].feed == "tap" and by["GC_20261203-103000_B2"].feed == "drop"
    assert by["GC_20261203-110000_REF-L1"].player_id == "ref2" and by["GC_20261203-110000_REF-L1"].hand == "left"
    assert by["GC_20261203-101500_A1"].player_id == "p7" and by["GC_20261203-101500_A1"].hand == "right"
    assert by["GC_20261203-101500_A1"].watch.name == "GC_20261203-101500_A1_watch"
    assert by["GC_20261203-103000_B2"].watch.name == "GC_20261203-103000_B2_watch.zip"
    assert by["odd"].watch is None
    # Clips with a sidecar clock come first, in clock order; the rest follow by name.
    assert [t.clip.stem for t in s.takes][:2] == ["GC_20261203-101500_A1", "GC_20261203-103000_B2"]


def test_the_session_reader_refuses_what_it_cannot_use(tmp_path):
    with pytest.raises(SessionError, match="no such session folder"):
        load_session(tmp_path / "nope")
    folder = tmp_path / "raw" / "2026-12-03-x"
    (folder / "phone").mkdir(parents=True)
    with pytest.raises(SessionError, match="no session.yaml"):
        load_session(folder)
    (folder / "session.yaml").write_text(SESSION_YAML)
    with pytest.raises(SessionError, match="no clips"):
        load_session(folder)
    (folder / "phone" / "a.wav").write_bytes(b"")
    for bad, match in (("feed: lob\n", "feed must be"), ("player: aryan sankaye\n", "short id"),
                       ("player_height_m: 17.8\n", "not a person"), ("warmup_end: soon\n", "warmup_end")):
        (folder / "session.yaml").write_text(SESSION_YAML.replace("feed: none\n", "") + bad)
        with pytest.raises(SessionError, match=match):
            load_session(folder)


def test_warmup_end_as_a_clock_time_or_the_last_warmup_clip(tmp_path):
    folder = _session(tmp_path, yaml=SESSION_YAML + 'warmup_end: "10:42"\n')
    (folder / "phone" / "a.wav").write_bytes(b"")
    s = load_session(folder)
    # 10:42 London time on 3 Dec 2026 is 10:42 UTC (no daylight saving in December).
    assert s.warmup_end_utc_s == pytest.approx(1796294520.0)
    s.warmup_end_utc_s = None
    reports = [{"block": "warmup", "start_utc_s": 100.0, "duration_s": 50.0},
               {"block": "Warm-up", "start_utc_s": 200.0, "duration_s": 30.0},
               {"block": "A1", "start_utc_s": 300.0, "duration_s": 60.0}]
    assert build.warmup_end(s, reports)[0] == 230.0
    assert build.warmup_end(s, reports[2:])[0] is None


# ---- end to end ----------------------------------------------------------------------------------------

def test_a_synthetic_session_end_to_end(tmp_path, capsys):
    folder = _session(tmp_path, yaml=SESSION_YAML + "blocks: {stock: warmup}\n")
    t_warm = _add_clip(folder, "stock", None, seed=3, n_hits=2)  # no sidecar: no clock, so it sorts last
    t_a = _add_clip(folder, "GC_20261203-101500_A1", "A1", seed=6, start_ms=START_MS)
    t_b = _add_clip(folder, "GC_20261203-103000_B2", "B2", seed=7, start_ms=START_MS + 15 * 60_000)
    out = tmp_path / "out"
    assert main([str(folder), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "10 hits in 3 clips, 0 clean" in printed and "no watch file" in printed

    rows = read_parquet(out / "hits.parquet")
    check_columns(rows, "test")  # the coach's own check of the contract
    assert list(rows[0]) == list(TABLE_COLUMNS)
    assert [r["hit_no"] for r in rows] == list(range(1, 11))
    assert [r["hit_id"] for r in rows][:2] == ["2026-12-03-synth-001", "2026-12-03-synth-002"]
    assert [r["block"] for r in rows] == ["A1"] * 4 + ["B2"] * 4 + ["warmup"] * 2
    for r, truth in zip(rows, t_a["racket"] + t_b["racket"] + t_warm["racket"]):
        assert r["t_contact_s"] == pytest.approx(truth, abs=0.003)
        assert r["event"] == "drive" and r["player_id"] == "player1" and r["feed"] == "none"
        assert r["cam_spot"] == "A" and r["src_contact"] == "auto" and r["src_wall_time"] == "auto"
        assert r["src_wall_point"] == "failed" and r["clean"] is False
        assert r["contact_frame"] is None and r["fps_real"] is None  # sound only
        assert 10 < r["speed_launch_mps"] < 80 and r["speed_launch_unc_mps"] > 0
        assert r["wall_x_m"] is None and r["elbow_deg"] is None and r["forearm_roll_deg"] is None
        flags = r["flags"].split("; ")
        assert "no video (sound only)" in flags and "body not measured yet" in flags
        assert "speed assumes the ball hit the target" in flags
    # The same speed acoustic.flight gives for the detected times.
    geo = load_geometry(folder / "session.yaml")
    r0 = rows[0]
    est = estimate_flight(r0["t_contact_s"], r0["t_wall_s"], geo)
    assert r0["speed_launch_mps"] == pytest.approx(est.speed_launch_mps, rel=1e-3)
    # B2 starts 15 minutes after A1; the warm-up block has no clock, so nothing is known about its end.
    assert all(r["minutes_since_warmup"] is None for r in rows)

    summary = json.loads((out / "summary.json").read_text())
    assert summary["hits"] == 10 and summary["clean"] == 0 and summary["label"] == "MEASURED"
    assert summary["by_block"]["A1"] == {"hits": 4, "clean": 0}
    reasons = dict(summary["top_reasons"])
    assert reasons["no video (sound only)"] == 10 and reasons["no watch file"] == 10
    assert summary["empty_columns"]["wall_x_m"] == 10


def test_minutes_since_warmup_from_the_warmup_clip(tmp_path):
    folder = _session(tmp_path)
    _add_clip(folder, "GC_20261203-100000_warmup", "warmup", seed=3, n_hits=1, start_ms=START_MS)
    t_a = _add_clip(folder, "GC_20261203-101500_A1", "A1", seed=6, n_hits=2, start_ms=START_MS + 10 * 60_000)
    rows, summary = build_session(folder)
    warm_s = json.loads((folder / "phone" / "GC_20261203-100000_warmup.json").read_text())["recording"]["duration_s"]
    a1 = [r for r in rows if r["block"] == "A1"]
    expect = (10 * 60 + t_a["racket"][0] - warm_s) / 60.0
    assert a1[0]["minutes_since_warmup"] == pytest.approx(expect, abs=0.001)
    assert summary["warmup_end"] == "the end of the last warmup clip"
    warm = [r for r in rows if r["block"] == "warmup"]
    assert warm[0]["minutes_since_warmup"] < 0  # hit during the warm-up itself


def test_only_prints_and_writes_nothing(tmp_path, capsys, monkeypatch):
    folder = _session(tmp_path)
    _add_clip(folder, "GC_20261203-101500_A1", "A1", seed=6, n_hits=2)
    _add_clip(folder, "GC_20261203-103000_B2", "B2", seed=7, n_hits=2)
    monkeypatch.setattr(build, "PROCESSED_SESSIONS", tmp_path / "processed")
    assert main([str(folder), "--only", "GC_20261203-103000_B2"]) == 0
    printed = capsys.readouterr()
    assert "2 hits in 1 clips" in printed.out and "nothing written" in printed.out
    # One progress line per clip goes to stderr, so a long build with pose never looks stuck.
    assert printed.err.startswith("[1/1] GC_20261203-103000_B2.wav: 2 hits, ") and printed.err.count("\n") == 1
    assert not (tmp_path / "processed").exists()
    assert main([str(folder), "--only", "nope"]) == 2


def test_a_session_with_no_session_yaml_points_at_the_court_questions(tmp_path, capsys):
    folder = tmp_path / "raw" / "2026-12-03-pilot"
    (folder / "phone").mkdir(parents=True)
    assert main([str(folder)]) == 2
    err = capsys.readouterr().err
    assert "no session.yaml" in err and f"python -m measure.pilot ask {folder}" in err


def test_a_slowed_clip_is_reported_and_the_rest_still_measured(tmp_path, capsys):
    from scipy.signal import resample_poly

    folder = _session(tmp_path)
    _add_clip(folder, "GC_20261203-101500_A1", "A1", seed=6, n_hits=2)
    audio, _ = drive_session(n_hits=2, rate=48000, seed=8)
    _write_wav(folder / "phone" / "slowed.wav", resample_poly(audio.samples, 4, 1), audio.rate)
    rows, summary = build_session(folder)
    assert len(rows) == 2
    problems = {p["clip"]: p["problem"] for p in summary["clips_with_problems"]}
    assert problems["slowed.wav"].startswith("slowed-down sound")


def test_no_hits_writes_a_summary_but_no_table(tmp_path, capsys):
    folder = _session(tmp_path)
    rng = np.random.default_rng(0)
    _write_wav(folder / "phone" / "quiet.wav", 0.001 * rng.standard_normal(48000 * 3), 48000)
    out = tmp_path / "out"
    assert main([str(folder), "--out", str(out)]) == 1
    assert (out / "summary.json").is_file() and not (out / "hits.parquet").exists()


def test_finish_rows_orders_clips_by_their_clock(tmp_path):
    folder = _session(tmp_path)
    (folder / "phone" / "a.wav").write_bytes(b"")
    s = load_session(folder)

    def row(clip, start, t):
        r = empty_row()
        r.update(clip=clip, event="drive", t_contact_s=t, block="A1", src_contact="auto", src_wall_time="auto")
        r.update(_reasons=[], _start_utc_s=start)
        return r

    rows = finish_rows(s, [row("b.mov", 200.0, 1.0), row("a.mov", 100.0, 5.0), row("a.mov", 100.0, 2.0)], None)
    assert [(r["clip"], r["t_contact_s"], r["hit_no"]) for r in rows] == [("a.mov", 2.0, 1), ("a.mov", 5.0, 2),
                                                                           ("b.mov", 1.0, 3)]


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_a_real_clip_without_a_sidecar_uses_its_container_frame_times(tmp_path):
    folder = _session(tmp_path)
    audio, truth = drive_session(n_hits=2, rate=48000, seed=6)
    wav = _write_wav(tmp_path / "sound.wav", audio.samples, audio.rate)
    clip = folder / "phone" / "IMG_0001.mov"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c=gray:s=32x32:r=240:d={audio.duration_s:.3f}",
                    "-i", str(wav), "-c:v", "mpeg4", "-q:v", "31", "-c:a", "pcm_s16le", "-shortest", str(clip)],
                   check=True, timeout=120)
    from measure.tests.test_body import skeleton
    from measure.body import Pose

    # The racket sound reaches the phone t2 after contact (measure/timing.py): about 14.6 ms from this session's
    # hitting spot, 3.5 frames at 240 fps. The synthetic swing makes contact then, the sound is heard at truth.
    t2, t3 = travel_s(load_geometry(folder / "session.yaml"))
    assert 0.0140 < t2 < 0.0150 and 0.0280 < t3 < 0.0290

    def fake_pose(clip, plans, times):  # the frames' own times, a synthetic swing at each moment of contact
        assert clip.name == "IMG_0001.mov" and len(plans) == 2
        for p, tc in zip(plans, truth["racket"]):  # posed round the moment of contact, not the heard time
            assert times[p].min() < tc - t2 - 0.140 and times[p].max() > tc - t2 + 0.090
        return [Pose(p, times[p], skeleton(times[p], tc - t2)[0], np.full((p.size, 33), 0.95))
                for p, tc in zip(plans, truth["racket"])]

    rows, summary = build_session(folder, pose_fn=fake_pose)
    assert len(rows) == 2
    rep = summary["recordings"][0]
    assert rep["frames_source"].startswith("container") and rep["fps_real"] == pytest.approx(240.0, abs=0.5)
    assert rep["body"]["measured"] == 2 and rep["body"]["scale_source"] == ["height"]
    assert rep["sound_travel_ms"]["racket"] == pytest.approx(1000 * t2, abs=0.01)
    assert rep["sound_travel_ms"]["wall"] == pytest.approx(1000 * t3, abs=0.01)
    for r, t in zip(rows, truth["racket"]):
        assert r["t_contact_s"] == pytest.approx(t, abs=0.003)  # still the heard time
        assert r["contact_frame"] == pytest.approx(round((t - t2) * 240), abs=2)  # the frame at the moment of contact
        assert abs(r["contact_frame"] - (r["t_contact_s"] - t2) * 240) <= 0.6  # nearest the heard time less t2
        assert "no video (sound only)" not in r["flags"]
        assert r["elbow_deg"] is not None and r["scale_source"] == "height"
        assert "body not measured yet" not in r["flags"] and "contact spot not measured yet" in r["flags"]
    rows, summary = build_session(folder, pose=False)  # --no-pose
    assert "body" not in summary["recordings"][0] and all("body not measured yet" in r["flags"] for r in rows)

    # With skeleton files: the same hits, the same body numbers, and one skeleton per hit at the moment of contact.
    plain = build_session(folder, pose_fn=fake_pose)[0]
    swings: dict = {}
    rows, summary = build_session(folder, pose_fn=fake_pose, swings=swings)
    assert summary["skeletons"] == {"posed_hits": 2, "records": 2, "not_written": []}
    assert sorted(swings) == [r["hit_id"] for r in rows]
    for r, p in zip(rows, plain):
        assert {c: r[c] for c in r if c != "flags"} == {c: p[c] for c in p if c != "flags"}
        sw = swings[r["hit_id"]]
        at = sw["frames"][sw["contactFrame"]]
        assert at["clipFrame"] == r["contact_frame"]  # the row's frame at the moment of contact
        meta = sw["metadata"]
        assert meta["t_contact_s"] == pytest.approx(r["t_contact_s"], abs=1e-6)  # the heard time, as in the table
        assert meta["sound_travel_s"] == pytest.approx(t2, abs=1e-6)
        assert meta["t_hit_s"] == pytest.approx(r["t_contact_s"] - t2, abs=1e-6)
        assert meta["src_contact"] == "auto" and meta["scale_source"] == "height" and meta["session"] == summary["session"]
        assert meta["contact_frame"] == r["contact_frame"] and meta["clip"] == "IMG_0001.mov"
        ts = np.array([f["t"] for f in sw["frames"]])
        assert ts[0] < meta["t_hit_s"] - 0.55 and ts[-1] > meta["t_hit_s"] + 0.38  # 0.6 s before to 0.4 s after
        lo, hi = meta["full_rate_frames"]
        assert lo < sw["contactFrame"] < hi and np.all(np.diff([f["clipFrame"] for f in sw["frames"][lo:hi + 1]]) == 1)
        hips = np.subtract(at["joints"][23], at["joints"][24])
        assert np.linalg.norm(hips) == pytest.approx(0.2 * meta["scale"], abs=1e-4)  # scaled like the body numbers
        assert len(at["visibility"]) == 33
    written = build.write_swings(summary["session"], swings, tmp_path / "swings")
    assert len(written) == 2 and json.loads(written[0].read_text())["id"] == rows[0]["hit_id"]
