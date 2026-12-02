"""The GhostCapture watch app's files load with the existing readers, and its clock pings fit.

The motion fixture is built here, never stored as a file: its header and row format are read
from the Swift writer itself (MotionRecorder.swift), so a change there that the readers can't
follow fails this test.
"""

from __future__ import annotations

import json
import re
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest

from acoustic.synth import court_audio
from sync.synth import integrate_attitude, watch_recording
from sync.watch import export_start_unix_s, watch_events
from wrist import watch_app
from wrist.impact import G
from wrist.load import load_recording
from wrist.watch_export import (ACC_COLS, GRAVITY_COLS, GYRO_COLS, QUAT_COLS, column_key, is_sensor_export,
                                start_unix_s, watch_layout)

REPO = Path(__file__).resolve().parents[3]
WATCH_SRC = REPO / "apps" / "GhostCapture" / "GhostCaptureWatch"

UPTIME_ZERO = 81_234.5  # watch uptime when the recording started
UPTIME_TO_UNIX = 1_796_900_000.25  # Unix time minus watch uptime
CLAPS = [2.0, 2.5, 3.0]
SWINGS = [8.0, 12.0, 16.5]


def _swift_static(name: str) -> str:
    src = (WATCH_SRC / "MotionRecorder.swift").read_text()
    m = re.search(rf'static let {name} = "([^"\n]*)"', src)
    assert m, f"MotionRecorder.swift has no one-line static let {name}"
    return m.group(1)


HEADER = _swift_static("csvHeader").split(",")
ROW_FORMAT = _swift_static("rowFormat").replace("%lld", "%d").replace("\\n", "\n")


def write_watch_folder(folder: Path, rec, exchanges: list[dict] | None = None, lead_s: float = 0.004) -> Path:
    """A folder as the phone saves it: WristMotion.csv (written the Swift writer's way) and watch.json.

    lead_s: the first sample comes this long after the recording's zero (rec.t = 0 is written there)."""
    folder.mkdir(parents=True)
    user = (rec.acc - np.array([0.0, 0.0, G])) / G  # Core Motion: user acceleration in g
    gravity = np.tile([0.0, 0.0, -1.0], (rec.t.size, 1))
    quat = integrate_attitude(rec.t, rec.gyro)  # x, y, z, w
    lines = [",".join(HEADER) + "\n"]
    for i, ti in enumerate(rec.t):
        uptime = UPTIME_ZERO + lead_s + ti
        ns = int(round((uptime + UPTIME_TO_UNIX) * 1e9))
        lines.append(ROW_FORMAT % (ns, uptime - UPTIME_ZERO, *rec.gyro[i], *user[i], *gravity[i],
                                   quat[i, 3], quat[i, 0], quat[i, 1], quat[i, 2]))
    (folder / "WristMotion.csv").write_text("".join(lines))
    sidecar = {
        "schema": "ghostcapture-watch/1", "app": "GhostCaptureWatch", "app_version": "1.0",
        "recording_id": folder.name.removesuffix("_watch"), "block": "B01", "started_by": "phone",
        "stopped_by": "phone: button", "started_utc": "2026-12-09T10:00:00.000Z", "device_model": "Watch4,2",
        "watchos_version": "10.6.2", "session_type": "squash workout",
        "motion": {"file": "WristMotion.csv", "reference_frame": "xArbitraryZVertical", "requested_rate_hz": 100.0,
                   "achieved_rate_hz": 100.0, "sample_count": int(rec.t.size), "duration_s": float(rec.t[-1] - rec.t[0]),
                   "gap_count": 0, "longest_gap_s": 0.0, "gaps": [], "units": "g, rad/s"},
        "clock": {"watch_clock": "watch uptime", "phone_clock": "capture clock", "uptime_at_zero_s": UPTIME_ZERO,
                  "uptime_to_unix_s": UPTIME_TO_UNIX, "exchanges": exchanges or [], "note": ""},
    }
    (folder / "watch.json").write_text(json.dumps(sidecar, sort_keys=True))
    return folder


@pytest.fixture()
def truth():
    return watch_recording(CLAPS + SWINGS, ["still"] * 3 + ["swing"] * 3, duration_s=20.0, seed=7)


def test_the_swift_header_is_sensor_loggers_watch_layout():
    assert HEADER[:2] == ["time", "seconds_elapsed"]
    keys = {column_key(h) for h in HEADER}
    for options in (GYRO_COLS, ACC_COLS, GRAVITY_COLS, QUAT_COLS):
        assert set(options[0]) <= keys  # the readers' first choice for each stream
    assert ROW_FORMAT.count("%") == len(HEADER)


@pytest.mark.parametrize("as_zip", [False, True])
def test_a_watch_app_recording_loads_with_the_existing_readers(tmp_path, truth, as_zip):
    path = write_watch_folder(tmp_path / "GC_20261209T100000Z_B01_watch", truth)
    if as_zip:  # what the phone's Share button sends
        path = Path(shutil.make_archive(str(tmp_path / "shared" / path.name), "zip", root_dir=tmp_path,
                                        base_dir=path.name))
    assert watch_layout(path) == "motion" and is_sensor_export(path)
    rec = load_recording(path)
    assert rec.device == "watch" and rec.rate_hz == 100.0 and rec.orientation == "quaternion"
    assert any("in g" in n for n in rec.notes)
    n = min(rec.t.size, truth.t.size)
    user = truth.acc - np.array([0.0, 0.0, G])
    assert np.allclose(rec.acc[:n], user[:n], atol=2e-5 * G)  # back in m/s^2, gravity removed
    assert np.allclose(rec.gyro[:n], truth.gyro[:n], atol=2e-6)
    zero_unix = UPTIME_ZERO + UPTIME_TO_UNIX
    assert start_unix_s(path) == pytest.approx(zero_unix, abs=1e-5)
    assert export_start_unix_s(path) == pytest.approx(zero_unix, abs=1e-5)  # sync.run's first guess still works
    # The clap check stays: the claps and the swings are found in the watch app's file.
    ev = watch_events(rec)
    assert [e.kind for e in ev] == ["still"] * 3 + ["swing"] * 3
    assert np.allclose([e.t for e in ev], np.array(CLAPS + SWINGS) + 0.004, atol=0.006)
    assert watch_app.is_watch_app_export(path)
    info = watch_app.summary(path)
    assert info["rows_in_csv"] == info["samples"] == truth.t.size and not info["problems"][1:]


def _pings(offset_at, starts, rng, n=12, legs=(0.008, 0.02)):
    """Pings with one-way legs of `legs[0]` plus an exponential of mean `legs[1]` each way."""
    out = []
    for burst, u0 in starts:
        for k in range(n):
            t1 = u0 + 0.06 * k
            fwd = legs[0] + rng.exponential(legs[1])
            back = legs[0] + rng.exponential(legs[1])
            t2 = t1 + fwd + offset_at(t1 + fwd)
            t3 = t2 + 0.0004
            u4 = t3 + back - offset_at(t3 + back - offset_at(t1))
            out.append({"burst": burst, "watch_send_s": t1, "phone_receive_s": t2, "phone_reply_s": t3,
                        "watch_receive_s": u4})
    return out


def test_pings_close_together_give_an_offset_within_their_bound_and_no_drift():
    rng = np.random.default_rng(3)
    true = lambda u: -71_000.123 + 25e-6 * (u - 1000.0)  # noqa: E731 (phone minus watch)
    ex = _pings(true, [("start", 1000.0), ("end", 1240.0)], rng)
    fit = watch_app.fit_pings(watch_app.pings({"clock": {"exchanges": ex}}))
    assert fit.pings_used == 2 and fit.pings_total == 24 and fit.drift_ppm == 0.0
    assert fit.drift_bound_ppm > watch_app.DRIFT_BOUND_PPM  # 4 minutes apart: drift is not measurable
    for u in (1000.0, 1120.0, 1240.0):
        assert abs(fit.offset_at(u) - true(u)) <= fit.unc_s
    assert fit.unc_s < 0.05  # tens of ms: a first guess, never the 3 ms sync


def test_pings_an_hour_apart_measure_the_drift():
    rng = np.random.default_rng(5)
    true = lambda u: 12.5 + 25e-6 * (u - 500.0)  # noqa: E731
    ex = _pings(true, [("start", 500.0), ("end", 4100.0)], rng, n=20, legs=(0.004, 0.003))
    fit = watch_app.fit_pings(watch_app.pings({"clock": {"exchanges": ex}}))
    assert fit.drift_bound_ppm <= watch_app.DRIFT_BOUND_PPM
    assert abs(fit.drift_ppm - 25.0) <= fit.drift_bound_ppm
    assert abs(fit.offset_at(4100.0) - true(4100.0)) <= fit.unc_s + 1e-9


def test_the_first_guess_is_in_sync_runs_model():
    rng = np.random.default_rng(11)
    drift = 40e-6
    true = lambda u: -80_000.0 + drift * (u - UPTIME_ZERO)  # noqa: E731
    ex = _pings(true, [("start", UPTIME_ZERO + 0.2)], rng, legs=(0.01, 0.0))  # equal legs: the offset is exact
    sidecar = {"schema": watch_app.SCHEMA, "clock": {"uptime_at_zero_s": UPTIME_ZERO, "uptime_to_unix_s": UPTIME_TO_UNIX,
                                                     "exchanges": ex}}
    a = 1234.5  # the clip's first sound sample on the phone's capture clock
    # The truth: phone a = u + true(u), so u = (a + 80000 + drift * Z) / (1 + drift).
    u_true = (a + 80_000.0 + drift * UPTIME_ZERO) / (1 + drift)
    clip = {"clock": {"first_audio_pts_s": a, "first_audio_sample_utc_ms": (u_true + UPTIME_TO_UNIX) * 1000.0}}
    g = watch_app.sync_guess(sidecar, clip)
    fit = watch_app.fit_pings(watch_app.pings(sidecar))
    for phone_s in (0.0, 30.0):
        host = a + phone_s
        u = host - fit.offset_at(host - fit.offset_s)  # the watch uptime of that phone moment, by the fit
        u = host - fit.offset_at(u)
        assert u - UPTIME_ZERO == pytest.approx(g["guess_s"] + (1 + g["drift_ppm"] / 1e6) * phone_s, abs=1e-6)
    assert g["guess_s"] == pytest.approx(u_true - UPTIME_ZERO, abs=2e-5)  # one burst: no drift, 40 ppm over 0.2 s
    assert g["pings_minus_wall_clock_ms"] == pytest.approx(0.0, abs=0.05)


def test_the_sidecar_keys_this_module_reads_are_in_the_swift_struct():
    src = (WATCH_SRC / "WatchSidecar.swift").read_text()
    for key in watch_app.SIDECAR_KEYS:
        head, *rest = key.split("_")
        camel = head + "".join(w[:1].upper() + w[1:] for w in rest)
        assert re.search(rf"\bvar {camel}\b", src), f"{key} ({camel}) is not in WatchSidecar.swift"


def test_other_files_are_refused(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "watch.json").write_text(json.dumps({"schema": "something-else"}))
    with pytest.raises(watch_app.WatchAppError):
        watch_app.load_sidecar(tmp_path / "x")
    assert not watch_app.is_watch_app_export(tmp_path / "x")
    with pytest.raises(watch_app.WatchAppError):
        watch_app.fit_pings([])
    with pytest.raises(watch_app.WatchAppError):
        watch_app.sync_guess({"clock": {"exchanges": []}}, {"clock": {"first_audio_pts_s": 1.0}})


def test_the_command_line_prints_the_guess(tmp_path, truth, capsys):
    rng = np.random.default_rng(2)
    true = lambda u: -80_000.0  # noqa: E731
    ex = _pings(true, [("start", UPTIME_ZERO + 0.2), ("end", UPTIME_ZERO + 19.0)], rng)
    folder = write_watch_folder(tmp_path / "GC_20261209T100000Z_B01_watch", truth, ex)
    clip_json = tmp_path / "GC_20261209T100000Z_B01.json"
    clip_json.write_text(json.dumps({"clock": {"first_audio_pts_s": 1234.5, "first_audio_sample_utc_ms": 1.0e12}}))
    assert watch_app.main([str(folder), "--clip", str(clip_json), "--json", str(tmp_path / "out.json")]) == 0
    out = capsys.readouterr().out
    assert "--guess-s" in out and "squash workout" in out and "PROBLEM" not in out
    assert json.loads((tmp_path / "out.json").read_text())["sync_guess"]["guess_s"] == pytest.approx(
        1234.5 + 80_000.0 - UPTIME_ZERO, abs=0.05)


def test_the_phone_keys_this_module_reads_are_in_the_swift_structs():
    src = (REPO / "apps" / "GhostCapture" / "GhostCapture" / "Sidecar.swift").read_text()
    for key in watch_app.PHONE_CLOCK_KEYS:
        head, *rest = key.split("_")
        camel = head + "".join(w[:1].upper() + w[1:] for w in rest)
        assert re.search(rf"\bvar {camel}\b", src), f"{key} ({camel}) is not in Sidecar.swift"


# ---- The bench test: the pings against the claps -------------------------------------------

A = 5000.0  # the clip's first sound sample on the phone's capture clock
O_TRUE, DRIFT = 3.21, 30.0  # truth in sync.run's model: watch_s = O_TRUE + (1 + DRIFT / 1e6) * phone_s
DIST = 1.5  # phone to the claps, metres
BENCH_CLAPS = [2.0, 2.45, 2.9, 92.0, 92.45, 92.9]  # on the phone's audio clock, when the hands meet


def true_watch_s(phone_s):
    return O_TRUE + (1 + DRIFT * 1e-6) * np.asarray(phone_s, float)


def true_offset(u):
    """Phone capture clock minus watch uptime, at watch uptime u."""
    return A + (u - UPTIME_ZERO - O_TRUE) / (1 + DRIFT * 1e-6) - u


def phone_copy(exchanges: list[dict], rec_id: str) -> dict:
    """<clip base>.watchclock.json as GhostCapture's WatchClockFile.merge writes it."""
    chosen = []
    for b in dict.fromkeys(e["burst"] for e in exchanges):
        ps = [watch_app.Ping(b, e["watch_send_s"], e["phone_receive_s"], e["phone_reply_s"], e["watch_receive_s"])
              for e in exchanges if e["burst"] == b]
        best = min((p for p in ps if 0 < p.delay_s <= 0.5 and p.t3 >= p.t2), key=lambda p: p.delay_s)
        chosen.append({"burst": b, "offset_s": best.offset_s, "bound_s": best.delay_s / 2, "round_trip_s": best.delay_s,
                       "watch_s": best.watch_s, "pings_in_burst": len(ps)})
    top = min(chosen, key=lambda c: c["bound_s"])
    return {"schema": watch_app.PHONE_CLOCK_SCHEMA, "recording_id": rec_id, "block": "B01",
            "clock": {"watch_clock": "watch uptime", "phone_clock": "capture clock", "uptime_at_zero_s": UPTIME_ZERO,
                      "uptime_to_unix_s": UPTIME_TO_UNIX, "exchanges": exchanges, "chosen": chosen,
                      "offset_s": top["offset_s"], "bound_s": top["bound_s"], "offset_burst": top["burst"], "note": ""}}


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    """One MOCK bench recording: 3 claps, 90 s of standing and shadow swings, 3 claps; the clip, its sidecar,
    the phone's copy of the pings and the watch's folder, all on known clocks."""
    folder = tmp_path_factory.mktemp("bench")
    base = "GC_20261209T100000Z_B01"
    delay = DIST / 343.0
    audio = court_audio([t + delay for t in BENCH_CLAPS], [0.25] * len(BENCH_CLAPS), duration_s=95.0, seed=21)
    x = np.clip(audio.samples / np.abs(audio.samples).max() * 0.9, -1, 1)
    with wave.open(str(folder / f"{base}.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(audio.rate)
        w.writeframes((x * 32767).astype(np.int16).tobytes())
    swings = [30.0, 45.0, 60.0]  # shadow swings: the watch feels them, the phone hears nothing
    knocks = np.r_[true_watch_s(BENCH_CLAPS), true_watch_s(swings)]
    rec = watch_recording(knocks, ["still"] * len(BENCH_CLAPS) + ["swing"] * len(swings), duration_s=O_TRUE + 97.0,
                          seed=8)
    rng = np.random.default_rng(13)
    ex = _pings(true_offset, [("start", UPTIME_ZERO + 0.3), ("end", UPTIME_ZERO + O_TRUE + 96.0)], rng,
                legs=(0.004, 0.003))
    watch = write_watch_folder(folder / f"{base}_watch", rec, ex, lead_s=0.0)
    # Where sync.watch times these knocks in the file as loaded (gravity removed, as Core Motion writes it).
    # That is a few ms after each starts, and it depends on where the 100 Hz samples fall: the clap fit
    # carries it, the pings do not.
    found = np.array([e.t for e in watch_events(load_recording(watch))])
    knocks_found = [float(found[np.argmin(np.abs(found - k))]) for k in true_watch_s(BENCH_CLAPS)]
    clock_file = f"{base}{watch_app.PHONE_CLOCK_SUFFIX}"
    (folder / clock_file).write_text(json.dumps(phone_copy(ex, base)))
    clip_json = folder / f"{base}.json"
    clip_json.write_text(json.dumps({
        "schema": "ghostcapture-sidecar/1", "video_file": f"{base}.wav", "block": "B01",
        "clock": {"first_audio_pts_s": A, "first_audio_sample_utc_ms": (A - true_offset(UPTIME_ZERO) + UPTIME_TO_UNIX) * 1e3},
        "watch": {"recording_id": base, "start_sent": True, "note": "", "clock_file": clock_file,
                  "motion_folder": f"{base}_watch"}}))
    return {"folder": folder, "clip_json": clip_json, "watch": watch, "exchanges": ex, "base": base,
            "knocks_found": knocks_found}


def test_the_bench_comparison_puts_both_on_one_scale(bench):
    r = watch_app.compare(bench["clip_json"], bench["watch"], distance_m=DIST)
    h, c, d = r["handshake"], r["claps"], r["difference"]
    assert "watch.json" in h["source"] and h["pings"] == 24 and r["problems"] == []
    # The claps: 6 matched, the drift fitted (3 at each end, 90 s apart), the knock lag in the offset.
    assert c["n"] == 6 and c["drift_fitted"] and c["sound_delay_ms"] == pytest.approx(DIST / 343.0 * 1000, abs=1e-3)
    # Known: the claps' line is the least-squares line through the clap times and where the knocks were found.
    drift_known, offset_known = np.polyfit(BENCH_CLAPS, bench["knocks_found"], 1)
    assert c["offset_s"] == pytest.approx(offset_known, abs=3e-4)
    assert c["drift_ppm"] == pytest.approx((drift_known - 1) * 1e6, abs=3.0)
    lag_ms = (np.array(bench["knocks_found"]) - true_watch_s(BENCH_CLAPS)) * 1000
    assert np.all((lag_ms > 2.0) & (lag_ms < 12.0))  # the knock lag the clap fit carries
    # The pings: within their stated bound of the truth over the recording; no drift measurable in 96 s.
    t = np.array(d["clap_phone_s"])
    h_map = h["offset_s"] + (1 + h["drift_ppm"] * 1e-6) * t
    assert np.all(np.abs(h_map - true_watch_s(t)) <= h["unc_ms"] / 1000)
    # Handshake minus claps: the pings' line against the claps' known line, at every clap.
    expect = (h_map - (offset_known + drift_known * t)) * 1000
    assert np.allclose(d["at_claps_ms"], expect, atol=0.3)
    assert np.max(np.abs(expect)) > 4.0  # here the knock lag alone is over the 3 ms target...
    # ...and the rule takes the lag as a constant, counting only the distance from the usual gap. In this MOCK the
    # gap still moves 7 ms from the first clap to the last: 2.7 ms of it is the 30 ppm the pings can't see in 96 s,
    # the rest is the knock lag itself moving with where the 100 Hz samples fall. So this recording keeps the claps.
    assert lag_ms[3:].mean() - lag_ms[:3].mean() > 3.0
    v = r["verdict"]
    assert v["usual_gap_ms"] == pytest.approx(np.median(d["at_claps_ms"]), abs=1e-3)
    assert d["median_ms"] == pytest.approx(v["usual_gap_ms"])
    assert v["worst_ms"] == pytest.approx(np.max(np.abs(expect - np.median(expect))), abs=0.3)
    assert v["recordings"] == 1 and not v["steady"] and not v["within"] and "claps stay" in v["line"]
    assert "constant" in r["note"]


def test_the_phone_copy_stands_in_when_the_watch_file_has_no_pings(bench, tmp_path):
    folder = tmp_path / "copy"
    shutil.copytree(bench["folder"], folder)
    sc = json.loads((folder / f"{bench['base']}_watch" / "watch.json").read_text())
    sc["clock"]["exchanges"] = []
    (folder / f"{bench['base']}_watch" / "watch.json").write_text(json.dumps(sc))
    seen = {}

    def fake_claps(media, watch, **kw):  # the clap fit itself is tested above and in sync/tests
        seen.update(kw, media=media)
        return {"offset_s": O_TRUE + 0.002, "drift_ppm": DRIFT, "drift_fitted": True, "offset_unc_ms": 0.5,
                "rms_ms": 0.4, "worst_ms": 0.7, "sound_delay_ms": 4.373, "label": "MEASURED",
                "pairs": [{"phone_s": t} for t in BENCH_CLAPS]}

    r = watch_app.compare(folder / f"{bench['base']}.json", folder / f"{bench['base']}_watch", distance_m=DIST,
                          sync_fn=fake_claps)
    assert "phone" in r["handshake"]["source"] and r["handshake"]["phone_copy"].endswith(".watchclock.json")
    assert seen["events"] == "claps" and seen["guess_s"] == pytest.approx(r["handshake"]["offset_s"])
    assert seen["media"].suffix == ".wav"
    want = watch_app.difference_ms((r["handshake"]["offset_s"], r["handshake"]["drift_ppm"]), (O_TRUE + 0.002, DRIFT),
                                   BENCH_CLAPS)
    assert r["difference"]["at_claps_ms"] == pytest.approx(want, abs=1e-3)
    # A phone copy whose chosen offset disagrees with its own pings is reported.
    bad = json.loads((folder / f"{bench['base']}.watchclock.json").read_text())
    bad["clock"]["chosen"][0]["offset_s"] += 0.01
    assert watch_app.phone_clock_problems(bad) and not watch_app.phone_clock_problems(phone_copy(bench["exchanges"], "x"))


def test_the_difference_and_the_bench_rule():
    d = watch_app.difference_ms((1.0, 10.0), (0.999, 0.0), [0.0, 100.0])
    assert d == pytest.approx([1.0, 2.0])  # 1 ms, plus 10 ppm over 100 s
    # A knock lag of about -6 ms on every recording: over 3 ms, but steady, and the rule takes it as a constant.
    steady = [[-6.0, -5.5, -6.4], [-7.1, -6.2, -5.9], [-5.2, -6.0, -6.6], [-6.3, -6.1, -5.8], [-4.5, -6.0, -7.4]]
    v = watch_app.bench_verdict(steady)
    assert v["usual_gap_ms"] == pytest.approx(-6.0) and v["worst_ms"] == pytest.approx(1.5)
    assert v["within"] and v["steady"] and v["enough"] and "can replace the claps" in v["line"]
    assert [e["worst_from_usual_ms"] for e in v["each"]] == pytest.approx([0.5, 1.1, 0.8, 0.3, 1.5])
    # 3 ms from the usual gap passes; 3.2 ms on one clap of one recording keeps the claps, and names it.
    assert watch_app.bench_verdict(steady[:4] + [[-3.0, -6.0, -9.0]])["within"]
    v = watch_app.bench_verdict(steady[:4] + [[-2.8, -6.0, -9.2]], ["a", "b", "c", "d", "e"])
    assert not v["within"] and not v["steady"] and v["worst_ms"] == pytest.approx(3.2)
    assert v["worst_recording"] == "e" and "on e" in v["line"] and "claps stay" in v["line"]
    # Steady but too few recordings to show it: not yet.
    v = watch_app.bench_verdict(steady[:2])
    assert v["steady"] and not v["enough"] and not v["within"] and "record 3 more" in v["line"]
    assert watch_app.bench_verdict(steady[:2], need=2)["within"]
    for bad in ([], [[]], [[1.0], []], [[1.0, float("nan")]]):
        with pytest.raises(watch_app.WatchAppError):
            watch_app.bench_verdict(bad)
    with pytest.raises(watch_app.WatchAppError):
        watch_app.bench_verdict(steady, ["only one name"])


def test_the_compare_command_prints_the_verdict(bench, tmp_path, capsys):
    out = tmp_path / "compare.json"
    assert watch_app.main(["compare", str(bench["clip_json"]), str(bench["watch"]), "--distance-m", str(DIST),
                           "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "handshake minus claps" in text and "Usual gap" in text and "VERDICT" in text and "claps stay" in text
    saved = json.loads(out.read_text())
    assert saved["verdict"]["target_ms"] == 3.0 and len(saved["recordings"]) == 1
    assert watch_app.main(["compare", str(bench["clip_json"]), str(tmp_path / "missing")]) == 1
    with pytest.raises(SystemExit):  # neither a folder nor a clip followed by its watch files
        watch_app.main(["compare", str(bench["clip_json"])])


def _copy_recording(bench, folder: Path, base: str, zip_watch: bool = False) -> None:
    """The MOCK bench recording again under another clip's name, its files named the way the phone names them."""
    old = bench["base"]
    folder.mkdir(exist_ok=True)
    shutil.copy(bench["folder"] / f"{old}.wav", folder / f"{base}.wav")
    clip = json.loads(bench["clip_json"].read_text())
    clip["video_file"] = f"{base}.wav"
    clip["watch"].update(recording_id=base, clock_file=f"{base}{watch_app.PHONE_CLOCK_SUFFIX}",
                         motion_folder=f"{base}_watch")
    (folder / f"{base}.json").write_text(json.dumps(clip))
    clock = json.loads((bench["folder"] / f"{old}{watch_app.PHONE_CLOCK_SUFFIX}").read_text())
    clock["recording_id"] = base
    (folder / f"{base}{watch_app.PHONE_CLOCK_SUFFIX}").write_text(json.dumps(clock))
    watch = folder / f"{base}_watch"
    shutil.copytree(bench["watch"], watch)
    sc = json.loads((watch / "watch.json").read_text())
    sc["recording_id"] = base
    (watch / "watch.json").write_text(json.dumps(sc))
    if zip_watch:  # as the phone's Share button sends it
        shutil.make_archive(str(watch), "zip", root_dir=folder, base_dir=watch.name)
        shutil.rmtree(watch)


def _fake_claps(shift_ms: dict[str, float], no_claps: frozenset[str] = frozenset()):
    """A clap fit that finds the same claps in every recording (the real one is tested above and in sync/tests),
    with the knock lag moved by shift_ms on the named clips, and no claps at all on no_claps."""
    def fit(media, watch, **kw):
        stem = Path(media).stem
        if stem in no_claps:
            return {"offset_s": None, "pairs": [], "method": "no claps found"}
        return {"offset_s": O_TRUE + 0.006 + shift_ms.get(stem, 0.0) / 1000, "drift_ppm": DRIFT, "drift_fitted": True,
                "offset_unc_ms": 0.5, "rms_ms": 0.4, "worst_ms": 0.7, "sound_delay_ms": 4.373, "label": "MEASURED",
                "pairs": [{"phone_s": t} for t in BENCH_CLAPS]}
    return fit


def test_the_bench_folder_takes_every_clip_with_its_watch_files(bench, tmp_path, monkeypatch, capsys):
    folder = tmp_path / "bench-watch"
    bases = [f"GC_20261209T10{m:02d}00Z_B01" for m in range(1, 6)]
    for i, base in enumerate(bases):
        _copy_recording(bench, folder, base, zip_watch=i == 2)
    lone = json.loads(bench["clip_json"].read_text())
    del lone["watch"]  # recorded with the phone's Watch switch off
    (folder / "GC_20261209T110000Z_B02.json").write_text(json.dumps(lone))
    (folder / "notes.json").write_text(json.dumps({"not": "a clip"}))
    pairs, left_out = watch_app.bench_pairs(folder)
    assert [c.stem for c, _ in pairs] == bases
    assert pairs[2][1].name == f"{bases[2]}_watch.zip" and all(w.is_dir() for i, (_, w) in enumerate(pairs) if i != 2)
    assert [Path(x["clip"]).name for x in left_out] == ["GC_20261209T110000Z_B02.json"]
    monkeypatch.setattr("sync.run.sync_files", _fake_claps({}))
    out = tmp_path / "bench.json"
    assert watch_app.main(["compare", "--folder", str(folder), "--distance-m", str(DIST), "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "can replace the claps" in text and "left out" in text
    assert sum(ln.startswith("  handshake minus claps:") for ln in text.splitlines()) == 5
    b = json.loads(out.read_text())
    v = b["verdict"]
    assert v["within"] and v["recordings"] == 5 and [e["recording"] for e in v["each"]] == bases
    # The same recording five times, so the same gap at every clap: the usual gap is that recording's median.
    assert v["usual_gap_ms"] == pytest.approx(b["recordings"][0]["difference"]["median_ms"], abs=1e-3)
    with pytest.raises(watch_app.WatchAppError):
        watch_app.bench_pairs(tmp_path / "missing")
    assert watch_app.main(["compare", "--folder", str(tmp_path)]) == 1  # no clips in it


def test_the_bench_rule_keeps_the_claps_when_one_recording_moves(bench, tmp_path):
    folder = tmp_path / "bench-watch"
    bases = [f"GC_20261209T10{m:02d}00Z_B01" for m in range(1, 7)]
    for base in bases:
        _copy_recording(bench, folder, base)
    pairs, _ = watch_app.bench_pairs(folder)
    b = watch_app.compare_bench(pairs, distance_m=DIST,
                                sync_fn=_fake_claps({bases[3]: 4.0}, no_claps=frozenset({bases[5]})))
    v = b["verdict"]
    assert not v["within"] and not v["steady"] and v["worst_recording"] == bases[3] and v["worst_ms"] > 3.0
    assert "claps stay" in v["line"] and bases[3] in v["line"]
    assert [Path(f["clip"]).stem for f in b["not_compared"]] == [bases[5]] and "no claps" in b["not_compared"][0]["why"]
    # The other four are steady, but one short of the five the rule needs.
    rest = watch_app.compare_bench([p for p in pairs if p[0].stem not in (bases[3], bases[5])], distance_m=DIST,
                                   sync_fn=_fake_claps({}))
    assert rest["verdict"]["steady"] and not rest["verdict"]["within"] and "record 1 more" in rest["verdict"]["line"]
