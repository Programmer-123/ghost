"""measure.watch: the hit table's watch columns, from an analytic swing and from MOCK files. Owner: aryan.

The analytic swing turns the watch as R(t) = Rz(psi) Rx(phi): a backswing about the vertical, then
the forward swing, with the forearm rolling 25 deg into contact. For that motion the twist about the
watch's x axis is phi exactly, the turn rate about the vertical is psi', and the body rates are
(phi', psi' sin phi, psi' cos phi), so every column has a closed-form answer.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from measure.build import build_session, main
from measure.session import load_session
from measure.tests.test_build import START_MS, _add_clip, _session
from measure.watch import (Pose, Track, backswing_top, calibration_poses, clock_fit_from_sync, roll_zero, sync_unc_s,
                           twist_about_x_deg, watch_numbers)
from reference.hands import geometry_for
from sync.clocks import fit_clocks
from sync.interp import time_unc_s
from sync.run import sound_delay
from sync.synth import watch_recording, write_watch_export
from wrist.load import Recording

OFFSET_S = 100.0  # in the analytic tests the watch clock reads 100 s more than the phone's
ROOT = Path(__file__).resolve().parents[3]  # the repo


def _about(axis: str, deg) -> Rotation:
    d = np.asarray(deg, float)
    return Rotation.from_euler(axis, d[:, None] if d.ndim else d, degrees=True)  # one angle per rotation


def _rx(deg) -> Rotation:
    return _about("x", deg)


def _rz(deg) -> Rotation:
    return _about("z", deg)


def _step(t: np.ndarray, t0: float, t1: float, size: float) -> tuple[np.ndarray, np.ndarray]:
    """0 before t0, `size` after t1, a raised-cosine step between; and its rate per second."""
    u = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    rate = np.where((t > t0) & (t < t1), size * np.pi / (t1 - t0) * np.sin(np.pi * u) / 2, 0.0)
    return size * (1 - np.cos(np.pi * u)) / 2, rate


def _analytic_track(sign: int = 1, with_rots: bool = True) -> Track:
    t = (np.arange(801) + 10000) / 100.0  # the watch clock at 100 Hz, 100-108 s; 103.5 s is a sample
    tau = t - OFFSET_S  # the same moments on the phone's clock
    psi1, dpsi1 = _step(tau, 3.0, 3.5, -90.0)  # backswing: turning clockwise seen from above
    psi2, dpsi2 = _step(tau, 3.5, 4.1, 150.0)  # forward swing, through contact at 3.9 s
    phi1, dphi1 = _step(tau, 3.6, 4.0, 25.0)  # the forearm pronates into contact
    phi2, dphi2 = _step(tau, 4.2, 4.6, -25.0)  # and rolls back after it
    psi, dpsi, phi, dphi = psi1 + psi2, dpsi1 + dpsi2, phi1 + phi2, dphi1 + dphi2
    p = np.radians(phi)
    gyro = np.column_stack([np.radians(dphi), np.radians(dpsi) * np.sin(p), np.radians(dpsi) * np.cos(p)])
    rots = _rz(psi) * _rx(phi)
    rec = Recording(t=t, acc=np.zeros((t.size, 3)), gyro=gyro, quat=None, rate_hz=100.0, orientation="quaternion",
                    mock=True, source="analytic swing (MOCK)", device="watch")
    scatter = [0.001, -0.002, 0.0, 0.002, -0.001]
    pairs = [{"phone_s": x, "watch_s": x + OFFSET_S + e, "residual_ms": 1000 * e}
             for x, e in zip((0.5, 2.0, 4.0, 6.0, 7.5), scatter)]
    sync = {"pairs": pairs, "drift_fitted": False, "drift_ppm": 0.0, "label": "MOCK"}
    poses = calibration_poses(t, gyro, rots, float(t[0]), float(t[-1]))
    return Track(rec=rec, fit=clock_fit_from_sync(sync), rots=rots if with_rots else None, orientation="test",
                 sign=sign, sync=sync, poses=poses if with_rots else [], span_w=(float(t[0]), float(t[-1])))


# The closed-form answers at contact (phone 3.9 s).
ROLL_DEG = 25 * (1 - np.cos(0.75 * np.pi)) / 2  # 21.34
ROLL_RATE_DPS = 25 * np.pi / 0.4 / 2 * np.sin(0.75 * np.pi)  # 69.42
HEADING_DEG = 150 * (1 - np.cos(np.pi * 0.4 / 0.6)) / 2  # 112.5: from the backswing top at 3.5 s
PEAK_DPS = float(np.hypot(150 * np.pi / 0.6 / 2, 25 * np.pi / 0.4 / 2))  # 404.8, both rates peak at 3.8 s


# ---- the clock ------------------------------------------------------------------------------------

def test_the_clock_fit_is_rebuilt_from_the_sync_pairs():
    rng = np.random.default_rng(3)
    phone = np.sort(rng.uniform(2.0, 200.0, 30))
    watch = 12.5 + (1 + 40e-6) * phone + rng.normal(0, 0.001, phone.size)
    res = fit_clocks(phone, watch, guess=12.5)
    fit = res["fit"]
    again = clock_fit_from_sync({"pairs": res["pairs"], "drift_fitted": fit.drift_fitted, "drift_ppm": fit.drift_ppm})
    assert again.drift_fitted and again.n == fit.n
    for t in (0.0, 100.0, 199.0):
        assert float(again.to_watch(t)) == pytest.approx(float(fit.to_watch(t)), abs=2e-5)  # the pairs are rounded to 10 us
        assert float(time_unc_s(again, t)[0]) == pytest.approx(float(time_unc_s(fit, t)[0]), rel=0.02)


def test_the_motion_fallback_keeps_its_offset_and_its_uncertainty():
    sync = {"pairs": [], "offset_s": 12.0, "drift_ppm": 0.0, "t_mid_s": 30.0, "offset_mid_unc_ms": 8.0}
    track = Track(rec=None, fit=clock_fit_from_sync(sync), rots=None, orientation="none", sign=1, sync=sync)
    assert float(track.fit.to_watch(30.0)) == pytest.approx(42.0)
    assert 1000 * sync_unc_s(track, 30.0) == pytest.approx(8.0)  # its stated uncertainty, not counted twice
    assert 1000 * sync_unc_s(track, 130.0) == pytest.approx(np.hypot(8.0, 50e-6 * 100.0 * 1000))  # the drift prior grows


# ---- poses, twist and the zero ----------------------------------------------------------------------

def test_calibration_poses_are_still_level_holds_long_enough():
    t = np.arange(0.0, 12.0, 0.01)
    gyro = np.random.default_rng(1).normal(0, np.radians(1.0), (t.size, 3))
    tilt = np.zeros_like(t)
    moving = ((t >= 3.0) & (t < 4.0)) | ((t >= 7.0) & (t < 8.0)) | ((t >= 9.2) & (t < 9.5))
    gyro[moving, 1] += np.radians(60.0)
    tilt[(t >= 3.5) & (t < 7.0)] = 40.0  # still from 4 to 7 s, but with the face 40 deg from up
    rots = _about("y", tilt)
    poses = calibration_poses(t, gyro, rots, 0.0, 12.0)  # 8-9.2 s is level and still but only 1.2 s long
    assert len(poses) == 2
    assert poses[0].t0 == 0.0 and 2.8 < poses[0].t1 < 3.0
    assert 9.5 < poses[1].t0 < 9.7 and poses[1].t1 == pytest.approx(11.99)
    assert all(p.tilt_deg < 1.0 for p in poses)
    assert [p.t0 for p in calibration_poses(t, gyro, rots, 8.0, 12.0)] == [poses[1].t0]  # only inside the window


def test_the_twist_about_the_forearm():
    assert twist_about_x_deg(_rx(30.0)) == pytest.approx(30.0)
    assert twist_about_x_deg(_rx(-170.0)) == pytest.approx(-170.0)
    assert twist_about_x_deg(_rx(190.0)) == pytest.approx(-170.0)
    assert twist_about_x_deg(_rz(70.0)) == pytest.approx(0.0, abs=1e-9)  # a turn about the vertical is no roll
    assert twist_about_x_deg(_rz(70.0) * _rx(25.0)) == pytest.approx(25.0)


def _track_with(poses, rots=Rotation.identity(), span=(0.0, 100.0)) -> Track:
    return Track(rec=None, fit=None, rots=rots, orientation="test", sign=1, sync={}, poses=list(poses), span_w=span)


def _pose(t0: float, t1: float, roll_deg: float = 0.0, yaw_deg: float = 0.0) -> Pose:
    return Pose(t0=t0, t1=t1, rot=_rz(yaw_deg) * _rx(roll_deg), tilt_deg=abs(roll_deg))


def test_the_roll_zero_and_what_it_warns_about():
    start, end = _pose(2.0, 4.5), _pose(95.0, 97.5, yaw_deg=120.0)  # the heading drifted, the strap didn't move
    z = roll_zero(_track_with([start, end]))
    assert z.pose is start and z.reasons == [] and z.slip_deg == pytest.approx(0.0, abs=1e-9)
    z = roll_zero(_track_with([start, _pose(95.0, 97.5, roll_deg=15.0)]))
    assert z.pose is start and z.slip_deg == pytest.approx(15.0)
    assert z.reasons == ["strap may have slipped: the calibration poses differ by 15 deg"]
    z = roll_zero(_track_with([end]))
    assert z.pose is end and z.reasons == ["only one calibration pose"]
    assert roll_zero(_track_with([])).reasons == ["no calibration pose"]
    assert roll_zero(_track_with([_pose(50.0, 52.5)])).reasons == ["no calibration pose"]  # mid-block holds don't count
    assert roll_zero(_track_with([start], rots=None)).reasons == ["watch has no orientation"]


def test_the_backswing_top_is_found_when_the_turn_stops_on_a_sample():
    t = np.arange(11) / 10.0
    y = 20.0 * np.array([0.0, -1.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.5])  # deg/s, exactly 0 at 0.4 s
    assert backswing_top(t, y, 1.0) == pytest.approx(0.4)
    assert backswing_top(t, 20.0 * np.array([-2.0, -1.0, 1.0, 2.0] + [3.0] * 7), 1.0) == pytest.approx(0.15)
    assert backswing_top(t, -y, 1.0) == pytest.approx(0.4)  # a left-hander's: forwards is clockwise
    assert backswing_top(t, np.abs(y) + 1.0, 1.0) is None  # never turned back
    assert backswing_top(t, y, 1.0 + 0.45) is None  # 0.4 s is more than BACKSWING_S before this contact
    noise = 5.0 * np.sin(np.arange(11) * 2.1)  # crosses zero often, never faster than 15 deg/s backwards
    assert backswing_top(t, noise + np.where(t > 0.7, 200.0, 0.0), 1.0) is None


# ---- the columns ----------------------------------------------------------------------------------

def test_the_watch_columns_match_the_analytic_swing():
    track = _analytic_track()
    assert [round(p.t0, 2) for p in track.poses] == [100.0, pytest.approx(104.68, abs=0.03)]
    zero = roll_zero(track)
    assert zero.pose is track.poses[0] and zero.reasons == [] and zero.slip_deg == pytest.approx(0.0, abs=1e-6)
    out, why = watch_numbers(track, 3.9, zero)
    assert why == []
    assert out["forearm_roll_deg"] == pytest.approx(ROLL_DEG, abs=0.05)
    assert out["roll_rate_dps"] == pytest.approx(ROLL_RATE_DPS, abs=0.05)
    assert out["heading_change_deg"] == pytest.approx(HEADING_DEG, abs=0.05)
    assert out["peak_rot_dps"] == pytest.approx(PEAK_DPS, abs=0.1)
    assert out["sync_unc_ms"] == pytest.approx(round(1000 * float(time_unc_s(track.fit, 3.9)[0]), 3))
    assert out["sync_unc_ms"] == pytest.approx(1000 * np.sqrt(3e-6), abs=0.01)  # line 0.71 ms and scatter 1.58 ms


def test_the_roll_sign_turns_both_roll_columns_and_nothing_else():
    plus, minus = _analytic_track(sign=1), _analytic_track(sign=-1)
    a, _ = watch_numbers(plus, 3.9, roll_zero(plus))
    b, _ = watch_numbers(minus, 3.9, roll_zero(minus))
    assert b["forearm_roll_deg"] == -a["forearm_roll_deg"] and b["roll_rate_dps"] == -a["roll_rate_dps"]
    for c in ("heading_change_deg", "peak_rot_dps", "sync_unc_ms"):
        assert b[c] == a[c]


def test_what_is_left_empty_and_why():
    track = _analytic_track()
    zero = roll_zero(track)
    assert watch_numbers(track, 7.95, zero) == ({}, ["contact outside the watch recording"])
    out, why = watch_numbers(track, 4.8, zero)  # the forward swing ended at 4.1 s: no turn to start from
    assert "heading_change_deg" not in out and why == ["no backswing top in the second before contact"]
    assert out["forearm_roll_deg"] == pytest.approx(0.0, abs=0.01)
    bare = _analytic_track(with_rots=False)
    out, why = watch_numbers(bare, 3.9, roll_zero(bare))
    assert sorted(out) == ["peak_rot_dps", "roll_rate_dps", "sync_unc_ms"] and why == ["watch has no orientation"]
    assert out["roll_rate_dps"] == pytest.approx(ROLL_RATE_DPS, abs=0.05)


def test_the_watch_is_read_at_the_moment_of_contact_not_the_heard_time():
    # sync.run fits the clock to the heard sounds less their travel to the phone (sound_delay_ms), so the hit
    # table's t_contact_s, the heard time, is read that much earlier: where the clock line put the contact.
    plain = _analytic_track()
    at_contact, _ = watch_numbers(plain, 3.9, roll_zero(plain))
    fitted = _analytic_track()
    fitted.sync["sound_delay_ms"] = 14.6
    heard, why = watch_numbers(fitted, 3.9 + 0.0146, roll_zero(fitted))
    assert why == []
    for c in ("forearm_roll_deg", "roll_rate_dps", "heading_change_deg", "peak_rot_dps"):
        assert heard[c] == pytest.approx(at_contact[c], abs=0.02), c
    late, _ = watch_numbers(plain, 3.9 + 0.0146, roll_zero(plain))  # read when the sound was heard
    assert abs(late["roll_rate_dps"] - at_contact["roll_rate_dps"]) > 2.0
    assert abs(late["heading_change_deg"] - at_contact["heading_change_deg"]) > 2.0


# ---- end to end -----------------------------------------------------------------------------------

def _mock_watch_session(tmp_path):
    """A session folder with one clip and a MOCK watch export that feels each of its claps and hits."""
    folder = _session(tmp_path)
    stem = "GC_20261203T101500Z_A1"
    truth = _add_clip(folder, stem, "A1", seed=21, n_hits=4)
    delay = sound_delay(geometry_for(load_session(folder).geo, "right"), None)[0]
    offset = 10.0
    heard = sorted(truth["clap"] + truth["racket"])
    kinds = ["swing" if h in truth["racket"] else "still" for h in heard]
    # The watch feels each clap and each hit when it happens, before the sound reaches the phone.
    rec = watch_recording(offset + np.array(heard) - delay, kinds=kinds, duration_s=offset + max(heard) + 10.0, seed=5)
    rec.gyro[:, 0] = np.random.default_rng(6).normal(0, np.radians(2.0), rec.t.size)  # claps without a roll: face up
    for h in truth["racket"]:  # a backswing before each hit: 300 deg/s back, peaking 0.35 s before contact
        rec.gyro[:, 2] -= np.radians(300.0) * np.exp(-0.5 * ((rec.t - (offset + h - delay - 0.35)) / 0.1) ** 2)
    write_watch_export(folder / "phone" / f"{stem}_watch", rec, start_unix_s=START_MS / 1000.0 - offset)
    return folder, stem, truth, heard, offset, delay


def test_a_mock_watch_export_fills_every_watch_column(tmp_path):
    folder, stem, truth, heard, offset, delay = _mock_watch_session(tmp_path)
    rows, summary = build_session(folder)
    assert summary["label"] == "MOCK"
    rep = summary["recordings"][0]
    assert "watch_problem" not in rep, rep.get("watch_problem")
    assert rep["watch_sync"]["label"] == "MOCK" and rep["watch_orientation"] == "the watch's own orientation"
    assert rep["roll_zero"]["watch_s"][0] < offset + heard[0] - delay  # the hold before the first clap
    assert abs(rep["roll_zero"]["slip_deg"]) < 3.0
    assert len(rows) == 4
    for row in rows:
        assert 0.0 < row["sync_unc_ms"] < 5.0
        assert 850.0 < row["peak_rot_dps"] < 950.0  # watch_recording's 900 deg/s turn
        assert abs(row["roll_rate_dps"]) < 10.0 and abs(row["forearm_roll_deg"]) < 5.0
        assert 80.0 < row["heading_change_deg"] < 130.0  # most of the 180 deg turn comes before contact
        assert row["event"] == "drive"
        flags = row["flags"] or ""
        assert "watch" not in flags and "calibration pose" not in flags and "backswing" not in flags, flags


def test_each_clips_clock_fit_is_saved_where_the_virtual_watch_check_finds_it(tmp_path):
    folder, stem, *_ = _mock_watch_session(tmp_path)
    sessions = tmp_path / "sessions"
    assert main([str(folder), "--out", str(sessions / folder.name)]) == 0
    path = sessions / folder.name / "sync" / f"{stem}.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    for key in ("offset_s", "drift_ppm", "drift_fitted", "t_mid_s", "rms_ms", "n_impacts"):
        assert key in saved, key
    assert saved["label"] == "MOCK" and saved["n_impacts"] >= 4
    assert Path(saved["source"]["clip"]).name == f"{stem}.wav" and Path(saved["source"]["watch"]).exists()
    summary = json.loads((sessions / folder.name / "summary.json").read_text(encoding="utf-8"))
    assert "_sync" not in summary["recordings"][0]  # the whole fit goes in sync/, never in the summary
    assert summary["recordings"][0]["watch_sync"]["n_impacts"] == saved["n_impacts"]

    spec = importlib.util.spec_from_file_location("virtual_watch_check", ROOT / "scripts" / "virtual_watch_check.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    found = check.find_syncs(folder.name, [], sessions)
    assert list(found) == [f"{stem}.wav".lower()] and found[f"{stem}.wav".lower()][0] == path
    assert check.clock_from_sync(saved).offset_s == pytest.approx(saved["offset_s"])

    (folder / "phone" / f"{stem}_watch").rename(folder / f"{stem}_watch_set_aside")  # no watch this time
    assert main([str(folder), "--out", str(sessions / folder.name)]) == 0
    assert not path.exists()  # the old clock fit is removed, never left to be read as this run's
