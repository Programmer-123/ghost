"""Sensor Logger exports into measure.build: the pilot's fallback when the watch app won't install. Owner: aryan.

Every export here is a small synthetic CSV set written by the test, in Sensor Logger's own layout
(column order as the app writes it, `time` in Unix nanoseconds). They say MOCK in Metadata.csv.

- A phone's export (Accelerometer.csv, Gyroscope.csv, Orientation.csv) in watch/ counts as the
  session's watch file, and its hits get the columns that don't need the watch's axes.
- With several exports in watch/ (one per block, Sensor Logger's own date names), each clip gets the
  one recorded over it, by clock time.
- A pause in the recording is a gap, and no number comes from inside one.
- macOS "._" copies in a zip never stand in for the real CSV.
"""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from measure.build import build_session
from measure.session import load_session
from measure.tests.test_build import START_MS, _add_clip, _session, _sidecar, _write_wav
from measure.watch import PHONE_ROLL_REASON, Track, calibration_poses, clock_fit_from_sync, watch_numbers, Zero
from reference.hands import geometry_for
from sync.run import sound_delay
from sync.synth import integrate_attitude, watch_recording, write_watch_export
from wrist.impact import G
from wrist.load import Recording, find_gaps, load_recording
from wrist.watch_export import export_span_unix_s, sensor_layout

META = ("version,device name,recording epoch time,recording time,recording timezone,platform,appVersion,device id,"
        "sensors,sampleRateMs,standardisation,platform version\n"
        "3,SYNTHETIC phone (mock),{epoch_ms},2026-12-03_10-15-00,Europe/London,ios,1.68.1,test,"
        "Accelerometer|Gyroscope|Orientation,10|10|10,false,27.0.1\n")


def write_phone_export(folder: Path, rec: Recording, start_unix_s: float, drop: tuple[float, float] | None = None,
                       as_zip: bool = False) -> Path:
    """rec as a Sensor Logger phone export: user acceleration (m/s^2), rotation rate and orientation.

    drop: (start, end) seconds of rows left out, as when the app stopped writing for a while.
    """
    keep = np.ones(rec.t.size, bool) if drop is None else ~((rec.t > drop[0]) & (rec.t < drop[1]))
    quat = integrate_attitude(rec.t, rec.gyro)
    ypr = Rotation.from_quat(quat).as_euler("ZXY")  # yaw, pitch, roll as iOS orders them
    user = rec.acc - np.array([0.0, 0.0, G])
    ns = (start_unix_s * 1e9 + rec.t * 1e9).astype(np.int64)
    files = {
        "Accelerometer.csv": (["time", "seconds_elapsed", "z", "y", "x"],
                              lambda i: [user[i, 2], user[i, 1], user[i, 0]]),
        "Gyroscope.csv": (["time", "seconds_elapsed", "z", "y", "x"],
                          lambda i: [rec.gyro[i, 2], rec.gyro[i, 1], rec.gyro[i, 0]]),
        "Orientation.csv": (["time", "seconds_elapsed", "yaw", "qx", "qz", "roll", "qw", "qy", "pitch"],
                            lambda i: [ypr[i, 0], quat[i, 0], quat[i, 2], ypr[i, 2], quat[i, 3], quat[i, 1], ypr[i, 1]]),
    }
    texts = {"Metadata.csv": META.format(epoch_ms=int(start_unix_s * 1000)), "Annotation.csv": ""}
    for name, (header, row) in files.items():
        lines = [",".join(header)]
        for i in np.flatnonzero(keep):
            lines.append(",".join([str(ns[i]), f"{rec.t[i]:.6f}"] + [f"{v:.6f}" for v in row(i)]))
        texts[name] = "\n".join(lines) + "\n"
    if as_zip:
        path = folder.with_suffix(".zip")
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as z:
            for name, text in texts.items():
                z.writestr(name, text)
        return path
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (folder / name).write_text(text)
    return folder


def _still(duration_s: float) -> Recording:
    t = np.arange(0.0, duration_s, 0.01)
    acc = np.zeros((t.size, 3))
    acc[:, 2] = G
    return Recording(t=t, acc=acc, gyro=np.zeros((t.size, 3)), quat=None, rate_hz=100.0, orientation="none",
                     mock=True, source="still (MOCK)")


# ---- finding the export -------------------------------------------------------------------------------

def test_a_phone_export_in_watch_is_the_sessions_watch_file(tmp_path):
    folder = _session(tmp_path)
    _add_clip(folder, "GC_20261203T101500Z_A1", "A1", seed=1, n_hits=2)
    export = write_phone_export(folder / "watch" / "2026-12-03_10-15-00", _still(30.0), START_MS / 1000.0 - 5.0,
                                as_zip=True)
    assert sensor_layout(export) == "phone"
    (take,) = load_session(folder).takes
    assert take.watch == export and take.watch_source == "the session's one watch export"


def test_the_one_export_is_not_given_to_a_clip_recorded_hours_away(tmp_path):
    """14 Nov: morning clips and an evening Sensor Logger export in one folder. Given the export anyway, the
    clock fit searched the whole recording and matched 23 knocks by chance. The clock times rule it out."""
    folder = _session(tmp_path)
    _add_clip(folder, "GC_20261203T101500Z_A1", "A1", seed=1, n_hits=1)
    _add_clip(folder, "GC_20261203T161500Z_A2", "A2", seed=1, n_hits=1, start_ms=START_MS + 6 * 3600_000.0)
    _write_wav(folder / "phone" / "loose.wav", np.zeros(48000), 48000)  # no clock time: nothing rules it out
    export = write_phone_export(folder / "watch" / "2026-12-03_10-14-50", _still(90.0), START_MS / 1000.0 - 10.0,
                                as_zip=True)
    by = {t.clip.stem: t for t in load_session(folder).takes}
    assert by["GC_20261203T101500Z_A1"].watch == export
    assert by["loose"].watch == export and by["loose"].watch_source == "the session's one watch export"
    far = by["GC_20261203T161500Z_A2"]
    assert far.watch is None
    assert far.watch_source == "none: the session's one watch export was recording 6.0 h away from this clip's clock time"
    rows, summary = build_session(folder, only=["GC_20261203T161500Z_A2"])
    assert summary["recordings"][0]["watch_problem"].startswith("no watch file: the session's one watch export")
    assert rows and all(r["sync_unc_ms"] is None for r in rows)


def test_several_exports_each_clip_gets_the_one_recorded_over_it(tmp_path):
    folder = _session(tmp_path)
    s0 = START_MS / 1000.0
    for stem, block, at_s in (("GC_20261203T101500Z_A1", "A1", 0.0), ("GC_20261203T102500Z_A2", "A2", 600.0),
                              ("GC_20261203T110000Z_A3", "A3", 2700.0)):
        _add_clip(folder, stem, block, seed=2, n_hits=1, start_ms=START_MS + 1000.0 * at_s)
    _write_wav(folder / "phone" / "loose.wav", np.zeros(48000), 48000)  # no sidecar, no clock time
    # One recording per block, as Sensor Logger names them: a zip, and an unzipped folder.
    first = write_phone_export(folder / "watch" / "2026-12-03_10-14-50", _still(90.0), s0 - 10.0, as_zip=True)
    second = write_phone_export(folder / "watch" / "2026-12-03_10-24-55", _still(120.0), s0 + 595.0)
    assert export_span_unix_s(first) == pytest.approx((s0 - 10.0, s0 + 79.99), abs=1e-3)
    by = {t.clip.stem: t for t in load_session(folder).takes}
    assert by["GC_20261203T101500Z_A1"].watch == first
    assert by["GC_20261203T102500Z_A2"].watch == second
    assert by["GC_20261203T101500Z_A1"].watch_source == "the watch export recorded over this clip (clock times)"
    assert by["GC_20261203T110000Z_A3"].watch is None
    assert by["GC_20261203T110000Z_A3"].watch_source == "none: no watch export was recording at this clip's clock time"
    assert by["loose"].watch is None and "no clock time" in by["loose"].watch_source
    # measure.build says why in the hit's flags, under the countable words "no watch file".
    rows, summary = build_session(folder, only=["GC_20261203T110000Z_A3"])
    assert summary["recordings"][0]["watch_problem"].startswith("no watch file: no watch export was recording")
    assert all("no watch file: no watch export" in (r["flags"] or "") for r in rows)


def test_a_clip_with_its_own_watch_file_keeps_it_and_the_rest_are_matched(tmp_path):
    folder = _session(tmp_path)
    s0 = START_MS / 1000.0
    _add_clip(folder, "GC_20261203T101500Z_A1", "A1", seed=3, n_hits=1)
    _add_clip(folder, "GC_20261203T102500Z_A2", "A2", seed=3, n_hits=1, start_ms=START_MS + 600_000.0)
    own = write_phone_export(folder / "phone" / "GC_20261203T101500Z_A1_watch", _still(60.0), s0 - 5.0)
    other = write_phone_export(folder / "watch" / "2026-12-03_10-24-55", _still(60.0), s0 + 595.0)
    by = {t.clip.stem: t for t in load_session(folder).takes}
    assert by["GC_20261203T101500Z_A1"].watch == own and by["GC_20261203T101500Z_A1"].watch_source == "beside the clip"
    assert by["GC_20261203T102500Z_A2"].watch == other


def test_export_span_from_the_time_column_or_the_metadata_epoch(tmp_path):
    rec = _still(10.0)
    folder = write_watch_export(tmp_path / "w", rec, start_unix_s=1_796_300_000.0)
    assert export_span_unix_s(folder) == pytest.approx((1_796_300_000.0, 1_796_300_009.99), abs=1e-3)
    combined = write_watch_export(tmp_path / "c", rec, combined=True)  # secondsElapsed only, no Unix time
    assert export_span_unix_s(combined) is None  # nothing says when it started
    (combined / "Metadata.csv").write_text("version,device name,recording epoch time,mock\n3,SYNTHETIC,1796300000000,true\n")
    assert export_span_unix_s(combined) == pytest.approx((1_796_300_000.0, 1_796_300_009.99), abs=1e-3)


# ---- reading it -----------------------------------------------------------------------------------

def test_sensor_loggers_documented_wristmotion_columns_load(tmp_path):
    """Sensor Logger's WristMotion.csv: rotation rate (rad/s), gravity and acceleration (g), the quaternion,
    and since app version 1.44 pitch, roll and yaw too. The quaternion is used."""
    t = np.arange(0.0, 5.0, 0.01)
    rot = Rotation.from_euler("x", 30.0 * np.sin(t)[:, None], degrees=True)
    q = rot.as_quat()
    lines = ["time,seconds_elapsed,rotationRateX,rotationRateY,rotationRateZ,gravityX,gravityY,gravityZ,"
             "accelerationX,accelerationY,accelerationZ,quaternionW,quaternionX,quaternionY,quaternionZ,pitch,roll,yaw"]
    for i, ti in enumerate(t):
        lines.append(",".join([str(int(1_796_300_000e9 + ti * 1e9)), f"{ti:.4f}", f"{np.radians(30.0 * np.cos(ti)):.6f}",
                               "0", "0", "0", "0", "-1", "0.1", "0", "0", f"{q[i, 3]:.6f}", f"{q[i, 0]:.6f}",
                               f"{q[i, 1]:.6f}", f"{q[i, 2]:.6f}", "0.5", "0.2", "0.1"]))
    export = tmp_path / "2026-12-03_10-15-00"
    export.mkdir()
    (export / "WristMotion.csv").write_text("\n".join(lines) + "\n")
    (export / "Metadata.csv").write_text("version,device name,standardisation,mock\n3,SYNTHETIC watch,false,true\n")
    rec = load_recording(export)
    assert rec.device == "watch" and rec.orientation == "quaternion" and rec.gaps == ()
    assert rec.acc[10, 0] == pytest.approx(0.1 * G, rel=1e-4)  # g, from the gravity columns' length of 1
    n = min(400, rec.t.size)
    assert np.allclose(np.abs(np.einsum("ij,ij->i", rec.quat[:n], q[:n])), 1.0, atol=1e-5)  # the same rotations


def test_macos_appledouble_copies_never_stand_in_for_the_csv(tmp_path):
    folder = write_phone_export(tmp_path / "x", _still(5.0), 1_796_300_000.0)
    path = tmp_path / "2026-12-03_10-15-00.zip"
    with zipfile.ZipFile(path, "w") as z:
        for name in sorted(p.name for p in folder.iterdir()):
            z.writestr(f"2026-12-03_10-15-00/{name}", (folder / name).read_text())
            # Finder's Compress adds these; sorted after the real file, so a careless lookup would take them.
            z.writestr(f"__MACOSX/2026-12-03_10-15-00/._{name}", b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X")
    (folder / "._Accelerometer.csv").write_bytes(b"\x00\x05\x16\x07\x00\x02")
    for export in (path, folder):
        rec = load_recording(export)
        assert rec.device == "phone" and rec.t.size > 400


# ---- gaps -------------------------------------------------------------------------------------------

def test_a_pause_in_the_rows_is_a_gap():
    t = np.r_[np.arange(0.0, 20.0, 0.01), np.arange(30.0, 40.0, 0.01)]
    assert find_gaps(t) == ((pytest.approx(19.99), pytest.approx(30.0)),)
    assert find_gaps(np.arange(0.0, 10.0, 0.01)) == ()
    assert find_gaps(np.r_[np.arange(0.0, 1.0, 0.01), np.arange(1.05, 2.0, 0.01)]) == ()  # 60 ms: under GAP_MIN_S
    a = np.r_[np.arange(0.0, 5.0, 0.01), np.arange(6.0, 9.0, 0.01)]
    b = np.r_[np.arange(0.0, 5.5, 0.01), np.arange(7.0, 9.0, 0.01)]
    assert find_gaps(a, b) == ((pytest.approx(4.99), pytest.approx(7.0)),)  # overlapping gaps merge


def test_no_watch_number_and_no_calibration_pose_comes_from_a_gap(tmp_path):
    rec = _still(40.0)
    rec.gyro[(rec.t > 5.0) & (rec.t < 15.0), 2] = np.radians(80.0)  # turning about the vertical, face up
    export = write_phone_export(tmp_path / "e", rec, 1_796_300_000.0, drop=(10.0, 30.0))
    loaded = load_recording(export)
    (gap,) = loaded.gaps
    assert gap[0] == pytest.approx(10.0, abs=0.02) and gap[1] == pytest.approx(30.0, abs=0.02)
    rots = Rotation.from_quat(loaded.quat)
    # The grid is interpolated straight across the gap: it looks still and level there, but is made up.
    assert calibration_poses(loaded.t, loaded.gyro, rots, 16.0, 29.0) != []  # what the made-up stretch would give
    assert calibration_poses(loaded.t, loaded.gyro, rots, 16.0, 29.0, loaded.gaps) == []
    sync = {"pairs": [{"phone_s": 1.0, "watch_s": 1.0}, {"phone_s": 39.0, "watch_s": 39.0}], "drift_fitted": False,
            "drift_ppm": 0.0}
    loaded.device = "watch"
    track = Track(rec=loaded, fit=clock_fit_from_sync(sync), rots=rots, orientation="test", sign=1, sync=sync)
    zero = Zero(None, None, None, [])
    out, why = watch_numbers(track, 20.0, zero)
    assert out == {} and why[0].startswith("contact in a gap in the watch recording: no samples from 10.0")
    out, why = watch_numbers(track, 30.5, zero)  # the backswing second before it reaches into the gap
    assert out == {} and why[0].startswith("contact in a gap")
    out, _ = watch_numbers(track, 35.0, zero)
    assert "peak_rot_dps" in out and "roll_rate_dps" in out


# ---- end to end -----------------------------------------------------------------------------------

def _phone_session(tmp_path, drop_hit: int | None = None):
    """One clip whose claps and hits a MOCK phone, strapped to the forearm, felt (as test_watch's watch session)."""
    folder = _session(tmp_path)
    stem = "GC_20261203T101500Z_A1"
    truth = _add_clip(folder, stem, "A1", seed=21, n_hits=4)
    delay = sound_delay(geometry_for(load_session(folder).geo, "right"), None)[0]
    offset = 10.0
    heard = sorted(truth["clap"] + truth["racket"])
    kinds = ["swing" if h in truth["racket"] else "still" for h in heard]
    rec = watch_recording(offset + np.array(heard) - delay, kinds=kinds, duration_s=offset + max(heard) + 10.0, seed=5)
    rec.gyro[:, 0] = np.random.default_rng(6).normal(0, np.radians(2.0), rec.t.size)
    for h in truth["racket"]:
        rec.gyro[:, 2] -= np.radians(300.0) * np.exp(-0.5 * ((rec.t - (offset + h - delay - 0.35)) / 0.1) ** 2)
    drop = None
    if drop_hit is not None:
        w = offset + truth["racket"][drop_hit] - delay
        drop = (w - 0.6, w + 0.4)
    write_phone_export(folder / "watch" / "2026-12-03_10-14-55", rec, START_MS / 1000.0 - offset, drop=drop, as_zip=True)
    return folder, truth


def test_a_phone_export_fills_the_columns_that_do_not_need_the_watchs_axes(tmp_path):
    folder, truth = _phone_session(tmp_path)
    rows, summary = build_session(folder)
    rep = summary["recordings"][0]
    assert "watch_problem" not in rep, rep.get("watch_problem")
    assert rep["watch_device"] == "phone" and rep["watch_gaps_s"] == [] and rep["watch_sync"]["label"] == "MOCK"
    assert summary["label"] == "MOCK" and len(rows) == 4
    for row in rows:
        assert 0.0 < row["sync_unc_ms"] < 5.0
        assert 850.0 < row["peak_rot_dps"] < 950.0
        assert 80.0 < row["heading_change_deg"] < 130.0  # about the vertical: the same on a phone
        assert row["forearm_roll_deg"] is None and row["roll_rate_dps"] is None
        assert PHONE_ROLL_REASON in row["flags"] and "calibration pose" not in row["flags"]


def test_a_hit_inside_a_gap_in_the_phone_recording_says_so(tmp_path):
    folder, truth = _phone_session(tmp_path, drop_hit=2)
    rows, summary = build_session(folder)
    rep = summary["recordings"][0]
    assert len(rep["watch_gaps_s"]) == 1 and "watch_problem" not in rep
    by_time = sorted(rows, key=lambda r: r["t_contact_s"])
    assert len(by_time) == 4
    hit = by_time[2]
    assert hit["peak_rot_dps"] is None and hit["sync_unc_ms"] is None and hit["heading_change_deg"] is None
    assert "contact in a gap in the watch recording" in hit["flags"]
    for other in by_time[:2] + by_time[3:]:
        assert other["peak_rot_dps"] is not None and "gap" not in (other["flags"] or "")
    # The summary's top reasons are capped (TOP_REASONS). With every hit also flagged for numbers not measured yet,
    # a gap that touches one hit can fall off that list, so the gap is checked in the clip's own report above.
    json.dumps(summary, default=str)  # the summary still writes


def test_the_check_command_says_what_the_measuring_step_will_read(tmp_path, capsys):
    from wrist.watch_export import main as check

    watch = write_watch_export(tmp_path / "2026-12-03_10-15-00", _still(30.0), start_unix_s=1_796_300_000.0)
    phone = write_phone_export(tmp_path / "2026-12-03_10-20-00", _still(40.0), 1_796_300_300.0, drop=(10.0, 20.0),
                               as_zip=True)
    (tmp_path / "notes.zip").write_bytes(b"not a zip")
    assert check([str(watch), str(phone)]) == 0
    out = capsys.readouterr().out
    assert "2026-12-03_10-15-00: watch sensors (motion layout) MOCK" in out
    assert "100 samples a second" in out and "acceleration in g" in out and "no gaps" in out
    assert "recorded 2026-12-03 " in out
    assert "phone sensors (phone layout)" in out and "1 gap(s) with no samples: 10.0-20.0 s" in out
    assert "no forearm roll" in out
    assert check([str(tmp_path / "notes.zip")]) == 1
