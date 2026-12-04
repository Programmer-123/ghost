"""fusion.io, fusion.real and the validate command, on files written into pytest's tmp_path. Owner: aryan.

The watch reader is an adapter written before any court session with a watch existed. It is tested here against
a made-up session in the layout the measuring code reads: session.yaml, a clip, a Sensor Logger watch export
written by the repo's own MOCK writer (sync.synth.write_watch_export) and a clock fit as sync.run saves it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.stats import binomtest

from fusion import checks, io, real, synth, validate
from fusion.config import FusionError, nominal_mounting
from fusion.tests.helpers import swing_dict

SESSION = "2026-12-05-data1"
SESSION_YAML = """session: 2026-12-05-data1
hand: right
phone: {from_front_wall_m: 9.5, from_forehand_wall_m: 3.2, height_m: 1.3}
hitting_spot: {from_front_wall_m: 5.0, from_forehand_wall_m: 1.0}
watch: {crown: right}
"""
CLOCK_GAP_S = 3.2  # the made-up watch started recording this long before the phone's clock began


# ---- swing files ------------------------------------------------------------------------------------------------

def small_swing(frames: int = 6) -> dict:
    rng = np.random.default_rng(0)
    joints = rng.normal(size=(frames, 33, 3))
    joints[2, 7] = 0.0  # a swing file writes a missing joint as 0, 0, 0
    return {"fps": 120, "contactFrame": 3, "hand": "left",
            "frames": [{"joints": J.tolist(), "visibility": [0.9] * 33} for J in joints]}


def test_a_swing_dict_becomes_arrays() -> None:
    arrays = io.load_swing_json(small_swing())
    assert arrays.joints.shape == (6, 33, 3) and arrays.visibility.shape == (6, 33)
    assert np.allclose(arrays.times, np.arange(6) / 120) and np.isclose(arrays.t_contact, 3 / 120)
    assert np.isnan(arrays.joints[2, 7]).all() and np.isfinite(arrays.joints[2, 8]).all()
    assert arrays.hand == "L" and arrays.label == "MEASURED" and arrays.full_rate is None


def test_frame_times_and_the_moment_of_contact_come_from_the_file(tmp_path: Path) -> None:
    swing = small_swing()
    for k, frame in enumerate(swing["frames"]):
        frame["t"] = 20.0 + 0.01 * k * k
    swing["metadata"] = {"t_hit_s": 20.05, "hand": "R", "label": "mock"}
    del swing["frames"][0]["visibility"]
    path = tmp_path / "swing.json"
    path.write_text(json.dumps(swing), encoding="utf-8")
    arrays = io.load_swing_json(path)
    assert np.allclose(arrays.times, 20.0 + 0.01 * np.arange(6) ** 2) and arrays.t_contact == 20.05
    assert arrays.hand == "R" and arrays.label == "MOCK" and arrays.visibility is None
    assert arrays.source == str(path) and arrays.swing["fps"] == 120


def test_a_bad_swing_file_is_refused_in_plain_words(tmp_path: Path) -> None:
    with pytest.raises(FusionError, match="cannot read"):
        io.load_swing_json(tmp_path / "nothing.json")
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(FusionError, match="cannot read"):
        io.load_swing_json(tmp_path / "broken.json")
    with pytest.raises(FusionError, match="at least 4 frames"):
        io.load_swing_json({"frames": []})
    with pytest.raises(FusionError, match="33 joints"):
        io.load_swing_json({"fps": 60, "frames": [{"t": 0.1 * k} for k in range(5)]})
    with pytest.raises(FusionError, match="not .frames, 33, 3."):
        io.load_swing_json({"fps": 60, "frames": [{"joints": [[0.0, 0.0, 0.0]] * 12} for _ in range(5)]})
    swing = small_swing()
    del swing["fps"]
    with pytest.raises(FusionError, match="no time t"):
        io.load_swing_json(swing)
    swing = small_swing()
    for frame in swing["frames"]:
        frame["t"] = 1.0
    with pytest.raises(FusionError, match="must increase"):
        io.load_swing_json(swing)


def test_the_repo_sample_swing_is_read_and_fused() -> None:
    path = Path(__file__).resolve().parents[3] / "data" / "samples" / "swing_sample.json"
    if not path.is_file():
        pytest.skip("data/samples/swing_sample.json is not in this checkout")
    table, extra = real.run([str(path)])
    lines = {c.id: c for c in table}
    assert lines["R1b"].verdict == "PASS" and lines["R1a"].value > lines["R1b"].value
    assert lines["R3c"].value < 1.0 and lines["R4a"].value > 0 and lines["R4b"].value > 0
    assert lines["R2"].value == "not run" and lines["R2"].label == "" and extra["inputs_label"] in ("MEASURED", "MOCK")
    assert extra["r2_status"] == "no_session" and extra["notes"] == []
    json.dumps(extra)


# ---- the professional pose files --------------------------------------------------------------------------------

def test_pro_windows_are_cut_and_turned_into_the_swing_file_axes(tmp_path: Path) -> None:
    swing = synth.make_swing(3)
    t = np.arange(90) / 30.0
    truth = swing.motion.landmarks(t - 1.5)
    (tmp_path / "raw").mkdir()
    np.savez(tmp_path / "raw" / "clipA.npz", t=t, world=truth * io.Y_UP, vis=np.full((90, 33), 0.8))
    listing = [
        {"clip": "clipA", "swings": [{"id": "clipA-0", "hand": "right", "peak_frame": 45, "quality": {"ok": False}},
                                     {"id": "clipA-1", "hand": "right", "peak_frame": 45, "quality": {"ok": True}},
                                     {"id": "clipA-2", "hand": "right", "peak_frame": 70, "quality": {"ok": True}}]},
        {"clip": "no_pose_file", "swings": [{"id": "x", "hand": "left", "peak_frame": 5, "quality": {"ok": True}}]},
        {"clip": "clipB", "swings": []},
    ]
    (tmp_path / "swings.json").write_text(json.dumps(listing), encoding="utf-8")
    windows = io.load_pro_windows(tmp_path, count=5)
    assert len(windows) == 1
    window = windows[0]
    assert window.source == "clipA-1" and window.hand == "R" and np.isclose(window.t_contact, 1.5)
    assert np.isclose(window.times[0], 0.9) and np.isclose(window.times[-1], 1.9) and len(window.times) == 31
    assert np.allclose(window.joints, swing.motion.landmarks(window.times - 1.5), atol=1e-12)
    assert window.visibility.shape == (31, 33) and window.label == "MEASURED"
    assert io.load_pro_windows(tmp_path, count=0) == []
    with pytest.raises(FusionError, match="cannot read the list"):
        io.load_pro_windows(tmp_path / "raw")


# ---- a made-up session with a watch -----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def session(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, synth.SynthSwing]:
    """(the folder of processed sessions, the folder of raw sessions, the simulated swing in it). All MOCK."""
    from sync.synth import write_watch_export
    from wrist.load import Recording

    root = tmp_path_factory.mktemp("sessions")
    processed, raw = root / "processed", root / "raw"
    swing = synth.make_swing(1)
    (raw / SESSION / "phone").mkdir(parents=True)
    (raw / SESSION / "session.yaml").write_text(SESSION_YAML, encoding="utf-8")
    (raw / SESSION / "phone" / "GC_clip.mov").write_bytes(b"")
    # The watch's own clock runs CLOCK_GAP_S ahead of the phone's. Its recording is one long file at 100 a second;
    # the simulated gyro samples are laid on that grid and the rest is a still wrist.
    step = 0.01
    on_watch = swing.watch.t + CLOCK_GAP_S
    start = on_watch[0] - step * np.floor(on_watch[0] / step)
    t = start + step * np.arange(int(np.ceil((on_watch[-1] + 2.0) / step)))
    gyro = np.zeros((len(t), 3))
    first = int(round((on_watch[0] - start) / step))
    gyro[first:first + len(on_watch)] = swing.watch.gyro
    acc = np.zeros((len(t), 3))
    acc[:, 2] = 9.80665
    recording = Recording(t=t, acc=acc, gyro=gyro, quat=None, rate_hz=100.0, orientation="none", mock=True,
                          source="fusion test (MOCK)", device="watch")
    write_watch_export(raw / SESSION / "watch" / "GC_clip_watch", recording)
    (processed / SESSION / "sync").mkdir(parents=True)
    pairs = [{"phone_s": p, "watch_s": p + CLOCK_GAP_S} for p in (2.0, 30.0, 70.0)]
    (processed / SESSION / "sync" / "GC_clip.json").write_text(
        json.dumps({"pairs": pairs, "drift_fitted": False, "drift_ppm": 0.0, "label": "MOCK"}), encoding="utf-8")
    (processed / SESSION / "swings").mkdir()
    (processed / SESSION / "swings" / "h001.json").write_text(json.dumps(swing_dict(swing)), encoding="utf-8")
    rows = [{"hit_id": "h001", "hit_no": 1, "clip": "GC_clip.mov", "t_contact_s": float(swing.t_contact)},
            {"hit_id": "h002", "hit_no": 2, "clip": "GC_clip.mov", "t_contact_s": float(swing.t_contact) + 5.0}]
    pq.write_table(pa.Table.from_pylist(rows), processed / SESSION / "hits.parquet")
    return processed, raw, swing


def test_a_session_gives_its_hits_that_have_a_swing_file(session: tuple[Path, Path, synth.SynthSwing]) -> None:
    processed, raw, swing = session
    hits = io.load_session_hits(SESSION, processed, raw)
    assert len(hits) == 1  # h002 has no swing file
    row, arrays = hits[0]
    assert row["hit_id"] == "h001" and row["clip"] == "GC_clip.mov"
    assert np.array_equal(arrays.times, swing.times) and arrays.label == "MOCK" and arrays.hand == "R"
    with pytest.raises(FusionError, match="no hit table"):
        io.load_session_hits("2026-12-06-data2", processed, raw)


def test_the_watch_window_comes_back_on_the_swing_clock(session: tuple[Path, Path, synth.SynthSwing]) -> None:
    processed, raw, swing = session
    row = {"hit_id": "h001", "clip": "GC_clip.mov", "t_contact_s": float(swing.t_contact)}
    window = io.load_watch_window(SESSION, row, times=swing.times, processed=processed, raw=raw)
    assert window is not None and window.mock and window.range_dps == 2000.0
    assert window.t[0] >= swing.times[0] - io.WATCH_MARGIN_S - 1e-6
    assert window.t[-1] <= swing.times[-1] + io.WATCH_MARGIN_S + 1e-6
    assert window.t[0] < swing.times[0] and window.t[-1] > swing.times[-1]
    assert np.allclose(np.diff(window.t), 0.01, atol=1e-6)
    # The same samples the simulator made, at the same moments on the phone's clock, in rad/s.
    i = np.searchsorted(swing.watch.t, window.t[0] - 1e-6)
    n = min(len(window.t), len(swing.watch.t) - i)
    assert n > 100
    assert np.allclose(window.t[:n], swing.watch.t[i:i + n], atol=1e-6)
    assert np.allclose(window.gyro[:n], swing.watch.gyro[i:i + n], atol=1e-6)
    assert np.allclose(window.mounting, nominal_mounting("R")) and 0.0 <= window.sync_unc_s < 0.05
    # Without the frame times, the window is cut around the hit's moment of contact.
    around = io.load_watch_window(SESSION, row, processed=processed, raw=raw)
    assert around is not None and around.t[0] < swing.t_contact - 0.6 and around.t[-1] > swing.t_contact + 0.4
    stated = io.load_watch_window(SESSION, {**row, "sync_unc_ms": 4.0}, times=swing.times, processed=processed,
                                  raw=raw)
    assert np.isclose(stated.sync_unc_s, 0.004)


def test_no_usable_watch_gives_none_not_an_error(session: tuple[Path, Path, synth.SynthSwing], tmp_path: Path
                                                 ) -> None:
    processed, raw, swing = session
    kwargs = {"times": swing.times, "processed": processed, "raw": raw}
    assert io.load_watch_window(SESSION, {"hit_id": "h001"}, **kwargs) is None  # the row names no clip
    assert io.load_watch_window(SESSION, {"clip": "other.mov"}, **kwargs) is None  # no clock fit for that clip
    assert io.load_watch_window(SESSION, {"clip": "GC_clip.mov"}, processed=processed, raw=raw) is None  # no time
    assert io.load_watch_window(SESSION, {"clip": "GC_clip.mov"}, times=swing.times, processed=processed,
                                raw=tmp_path) is None  # no raw session folder
    far = swing.times + 500.0  # a stretch the recording does not reach
    assert io.load_watch_window(SESSION, {"clip": "GC_clip.mov"}, times=far, processed=processed, raw=raw) is None
    # A crown on the other side turns the watch's axes; the nominal mounting would be wrong, so no window.
    other = tmp_path / "raw"
    (other / SESSION / "phone").mkdir(parents=True)
    (other / SESSION / "session.yaml").write_text(SESSION_YAML.replace("crown: right", "crown: left"), "utf-8")
    (other / SESSION / "phone" / "GC_clip.mov").write_bytes(b"")
    (other / SESSION / "watch").mkdir()
    (other / SESSION / "watch" / "GC_clip_watch").symlink_to(raw / SESSION / "watch" / "GC_clip_watch")
    assert io.load_watch_window(SESSION, {"clip": "GC_clip.mov"}, times=swing.times, processed=processed,
                                raw=other) is None


def test_r2_runs_end_to_end_on_a_session(session: tuple[Path, Path, synth.SynthSwing],
                                         runs: list[dict[str, checks.Score]]) -> None:
    """The pre-registered court check, through the files: the exact code path of
    `python -m fusion.validate --real --session NAME`, on a made-up session (MOCK)."""
    processed, raw, swing = session
    table, extra = real.run(None, session=SESSION, processed=str(processed), raw=str(raw))
    lines = {c.id: c for c in table}
    # One hit gives a share but no verdict: a verdict needs real.R2_MIN_HITS hits.
    assert lines["R2a"].value == 1.0 and lines["R2a"].verdict == "REPORT" and lines["R2a"].bar == ">= 0.8 on >= 10 hits"
    assert "1 of 1 hits had a usable watch window" in lines["R2a"].words and "too few" in lines["R2a"].words
    assert "1 of 1 hits" in lines["R2f"].words
    assert extra["r2_status"] == "too_few" and extra["r2_hits"] == extra["r2_hits_tried"] == 1
    assert lines["R2b"].value < 0.5 * lines["R2c"].value
    assert extra["inputs_label"] == "MOCK"  # a made-up watch: never PREDICTED, never MEASURED
    assert {c.id for c in table if c.label != "MOCK"} == {"R5e"} and lines["R5e"].label == ""  # a run time
    assert extra["swings"][0]["held_out"]["frames"] >= 30
    # Through the files, the check gives what it gives straight from the simulator's arrays.
    direct = runs[swing.seed]["camera"].held_out
    assert np.isclose(lines["R2b"].value, direct["fused_rms_dps"], rtol=1e-3)
    assert np.isclose(lines["R2c"].value, direct["raw_rms_dps"], rtol=1e-3)


def hits(wins: int, losses: int) -> list[dict[str, float]]:
    won = {"fused_rms_dps": 100.0, "raw_rms_dps": 300.0, "fused_corr": 0.9, "raw_corr": 0.5, "frames": 40.0}
    lost = {"fused_rms_dps": 300.0, "raw_rms_dps": 100.0, "fused_corr": 0.4, "raw_corr": 0.8, "frames": 40.0}
    return [won] * wins + [lost] * losses


def test_r2_verdict_is_the_registered_bar_whatever_the_number_of_hits() -> None:
    """Fusion must win in at least 80% of hits. The verdict never depends on how many hits there are; a small
    session is only marked as a first look, with the range its share is known to."""
    assert real.R2_BAR == 0.80 and real.R2_MIN_HITS == 10
    passed = {c.id: c for c in real.held_out_lines(hits(16, 4), "MEASURED")}
    assert passed["R2a"].verdict == "PASS" and passed["R2a"].value == 0.8 and "first look" not in passed["R2a"].words
    assert "20 of 20 hits had a usable watch window" in passed["R2a"].words
    assert [c.verdict for c in passed.values()] == ["PASS"] + ["REPORT"] * 5
    assert passed["R2b"].value == 100.0 and passed["R2c"].value == 300.0 and passed["R2d"].value == 0.9
    assert {i for i, c in passed.items() if c.label == "MEASURED"} == {"R2c", "R2e"}  # the raw joints' lines
    assert all(c.label == "PREDICTED" for i, c in passed.items() if i not in ("R2c", "R2e"))  # the fused ones
    failed = {c.id: c for c in real.held_out_lines(hits(15, 5), "MEASURED", of_hits=26)}
    assert failed["R2a"].verdict == "FAIL" and failed["R2a"].value == 0.75
    assert "20 of 26 hits had a usable watch window" in failed["R2a"].words
    # From 10 hits the verdict stands, marked as a first look; below 10 there is a share but no verdict.
    first = {c.id: c for c in real.held_out_lines(hits(8, 2), "MEASURED")}
    assert first["R2a"].verdict == "PASS" and "a first look on 10 hits" in first["R2a"].words
    assert real.held_out_lines(hits(7, 3), "MEASURED")[0].verdict == "FAIL"
    small = {c.id: c for c in real.held_out_lines(hits(3, 2), "MOCK")}
    assert small["R2a"].verdict == "REPORT" and small["R2a"].value == 0.6
    assert "too few for a verdict" in small["R2a"].words
    assert real.held_out_lines(hits(9, 0), "MEASURED")[0].verdict == "REPORT"  # 9 wins of 9 is still no verdict
    assert "3 of 5 hits" in small["R2f"].words and small["R2f"].label == "MOCK"
    with pytest.raises(FusionError, match="at least one hit"):
        real.held_out_lines([], "MEASURED")
    with pytest.raises(FusionError, match="cannot be fewer"):
        real.held_out_lines(hits(3, 2), "MEASURED", of_hits=4)


def test_the_range_of_a_share_is_wilsons() -> None:
    for wins, count in ((16, 20), (0, 7), (7, 7), (1, 1), (33, 60)):
        ours = real.share_range(wins, count)
        theirs = binomtest(wins, count).proportion_ci(confidence_level=0.95, method="wilson")
        assert np.allclose(ours, (theirs.low, theirs.high), atol=2e-4), (wins, count)
    assert "0.58 and 0.92" in real.held_out_lines(hits(16, 4), "MOCK")[-1].words
    with pytest.raises(FusionError, match="hits > 0"):
        real.share_range(3, 0)
    with pytest.raises(FusionError, match="hits > 0"):
        real.share_range(5, 4)


def test_real_refuses_to_run_on_nothing() -> None:
    with pytest.raises(FusionError, match="nothing to check"):
        real.run([])


# ---- the command ------------------------------------------------------------------------------------------------

def test_validate_prints_one_line_per_check_and_writes_labelled_json(
        runs: list[dict[str, checks.Score]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(checks, "run_seed", lambda seed: runs[seed])  # the swings conftest.py already fused
    out = tmp_path / "deep" / "table.json"
    code = validate.main(["--synthetic", "--swings", "15", "--json", str(out)])
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == "fusion.validate --synthetic: report only; inputs MOCK"
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["report_only"] is True and payload["mode"] == "synthetic" and payload["swings"] == 15
    ids = [c["id"] for c in payload["checks"]]
    assert {"F1a", "F1b", "F2", "F3a", "F4.1", "F6a", "F7a", "F9a", "F10a", "F11", "F13", "M1.1"} <= set(ids)
    assert len(ids) == len(set(ids)) == len(printed) - 3  # a heading, the lines, a count and the file's name
    assert all(c["label"] == "MOCK" and c["report_only"] is True for c in payload["checks"])
    assert all(c["verdict"] in ("PASS", "FAIL", "REPORT") for c in payload["checks"])
    failed = [c["id"] for c in payload["checks"] if c["verdict"] == "FAIL"]
    assert payload["failed"] == failed and code == (1 if failed else 0)
    assert all(line.split()[1] in ("PASS", "FAIL", "REPORT") for line in printed[1:-2])
    with pytest.raises(FusionError, match="never replaces a file"):
        validate.write_json(out, "synthetic", [])
    assert json.loads(out.read_text(encoding="utf-8")) == payload


def test_validate_real_reads_files_and_labels_them(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    swing = swing_dict(synth.make_swing(4, synth.SynthConfig(gyro=False)))
    made_up = tmp_path / "made_up.json"
    made_up.write_text(json.dumps(swing), encoding="utf-8")  # the file says it is MOCK, so every line must too
    assert validate.main(["--real", str(made_up)]) == 0  # plain swing files: R2 is "not run", and that is no error
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == "fusion.validate --real: report only; inputs MOCK"
    unlabelled = [line.split()[0] for line in printed[1:-1] if not line.endswith("]")]
    assert unlabelled == ["R2", "R5e"]  # a check that did not run and a run time carry no number about a swing
    assert all(line.endswith("[MOCK]") for line in printed[1:-1] if line.split()[0] not in unlabelled)
    assert "MEASURED" not in "".join(printed) and "PREDICTED" not in "".join(printed)
    del swing["metadata"]["mock"]  # as a recorded swing file would come: nothing in it says MOCK
    path = tmp_path / "hit.json"
    path.write_text(json.dumps(swing), encoding="utf-8")
    code = validate.main(["--real", str(path), "--out", str(tmp_path / "reports")])
    printed = capsys.readouterr().out
    heading = printed.splitlines()[0]
    assert heading == ("fusion.validate --real: report only; inputs MEASURED; lines that read the fused estimate "
                       "are PREDICTED")
    assert code == 0 and "R1a" in printed and "R4.1" in printed and "[MOCK]" not in printed
    payload = json.loads((tmp_path / "reports" / "fusion_validate_real.json").read_text(encoding="utf-8"))
    assert payload["report_only"] is True and payload["inputs_label"] == "MEASURED" and "label" not in payload
    label = {c["id"]: c["label"] for c in payload["checks"]}
    assert label["R1a"] == label["R3a"] == "MEASURED"  # read off the recorded joints alone
    assert label["R2"] is None and label["R5e"] is None  # no number about a swing
    fused = ["R1b", "R3b", "R3c", "R4a", "R4b", "R4.1", "R5a", "R5b", "R5c", "R5d"]
    assert all(label[i] == "PREDICTED" for i in fused)  # the estimator's output for a real swing
    assert all(c["report_only"] is True for c in payload["checks"])
    assert validate.main(["--real", str(tmp_path / "missing.json")]) == 2
    with pytest.raises(SystemExit):
        validate.main([])
    with pytest.raises(SystemExit):
        validate.main(["--synthetic", "--real"])


def test_the_court_test_exits_3_when_it_gives_no_verdict(session: tuple[Path, Path, synth.SynthSwing], tmp_path: Path,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    """`--real --session` asks for the court test R2. When no hit gives it a result, it says so hit by hit and
    exits 3, never 0. A made-up session in tmp_path (MOCK), no real data."""
    processed, raw, _ = session
    args = ["--real", "--session", SESSION, "--processed", str(processed)]
    # 1. The watch was worn with its crown on the left: the window is refused, with the reason.
    left = tmp_path / "left"
    (left / SESSION / "phone").mkdir(parents=True)
    (left / SESSION / "session.yaml").write_text(SESSION_YAML.replace("crown: right", "crown: left"), "utf-8")
    (left / SESSION / "phone" / "GC_clip.mov").write_bytes(b"")
    (left / SESSION / "watch").mkdir()
    (left / SESSION / "watch" / "GC_clip_watch").symlink_to(raw / SESSION / "watch" / "GC_clip_watch")
    assert validate.main(args + ["--raw", str(left)]) == 3
    printed = capsys.readouterr().out.splitlines()
    assert "R2 NOT RUN: 0 of 1 hits had a usable watch window" in printed
    assert any(line.startswith("  h001: ") and "crown is 'left'" in line for line in printed)
    assert any(line.startswith("R2    REPORT      NOT RUN") for line in printed)
    assert printed[-1].endswith("the court test R2 gave no verdict (exit code 3)")
    # 2. No raw session folder at all: the same, with that reason.
    assert validate.main(args + ["--raw", str(tmp_path / "nothing")]) == 3
    printed = capsys.readouterr().out.splitlines()
    assert "R2 NOT RUN: 0 of 1 hits had a usable watch window" in printed
    assert any(line.startswith("  h001: no raw session folder") for line in printed)
    # 3. A usable window on one hit: a share, but no verdict below 10 hits; still exit 3.
    out = tmp_path / "r2.json"
    assert validate.main(args + ["--raw", str(raw), "--json", str(out)]) == 3
    printed = capsys.readouterr().out.splitlines()
    assert "R2 NO VERDICT: 1 of 1 hits had a usable watch window; a verdict needs 10" in printed
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["r2_status"] == "too_few" and payload["failed"] == [] and payload["report_only"] is True


def test_watch_crown_reads_session_yaml_without_the_reference_package():
    """The crown is read here, not imported from reference/watch.py: only coach/reference_tools.py and measure may
    import the reference package (reference/tests/test_mirror.py). Same rules as reference's watch_wear."""
    assert io.watch_crown({}) == "right"  # not given: the default
    assert io.watch_crown({"watch": {"crown": " Left "}}) == "left"
    assert io.watch_crown({"watch": None}) == "right"
    for bad in ({"watch": "right"}, {"watch": {"crown": "up"}}):
        with pytest.raises(ValueError):
            io.watch_crown(bad)
    from types import SimpleNamespace
    assert io.watch_crown(SimpleNamespace(raw={"watch": {"crown": "right"}})) == "right"


def test_this_package_never_imports_the_reference_package():
    import re
    importer = re.compile(r"^[ \t]*(?:from|import)[ \t]+reference\b", re.M)
    package = Path(io.__file__).resolve().parent
    users = [p.name for p in package.rglob("*.py") if importer.search(p.read_text(encoding="utf-8"))]
    assert users == []
