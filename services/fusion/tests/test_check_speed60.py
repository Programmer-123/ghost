"""fusion.check_speed60: fused 60 fps hand speed against the full-rate one. Owner: aryan.

Every swing here comes from fusion.synth or is a committed file read as it is, and every session is made up in
pytest's tmp_path, so every number these tests make is MOCK.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fusion import check_speed60 as cs
from measure.check_speed60 import hit_speeds

SESSION = "2026-12-05-sat"
SESSION_YAML = """session: 2026-12-05-sat
hand: right
phone: {from_front_wall_m: 9.5, from_forehand_wall_m: 3.2, height_m: 1.3}
hitting_spot: {from_front_wall_m: 5.0, from_forehand_wall_m: 1.0}
watch: {crown: right}
"""
CLOCK_GAP_S = 3.2  # the made-up watch's clock runs this far ahead of the phone's
REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def sim() -> tuple[dict, object, dict, dict]:
    """(the swing file, its MOCK watch, the truth, hit_numbers with the watch) of one simulated 240 fps swing."""
    swing, watch, truth = cs.synthetic_swing_file(0)
    return swing, watch, truth, cs.hit_numbers(swing, watch, label="MOCK")


def test_a_simulated_240_fps_swing_is_cut_to_60_at_every_phase(sim) -> None:
    swing, _, _, _ = sim
    cut = cs.cut60(swing)
    lo, hi = swing["metadata"]["full_rate_frames"]
    clip = np.array([f["clipFrame"] for f in swing["frames"]])
    t = np.array([f["t"] for f in swing["frames"]])
    assert cut.step == 4 and sorted(cut.phases) == [0, 1, 2, 3]
    together = np.sort(np.concatenate(list(cut.phases.values())))
    assert np.array_equal(together, np.arange(lo, hi + 1))  # the full-rate stretch, each frame in one phase
    for p, idx in cut.phases.items():
        assert 14 <= len(idx) <= 16 and np.all(np.diff(clip[idx]) == 4) and (clip[idx[0]] - clip[lo]) % 4 == p
    phase, span = cut.span
    assert len(span) > 2 * len(cut.phases[phase]) and np.allclose(np.diff(t[span]), 4 / 240.0, rtol=1e-6)
    assert set(cut.phases[phase]) <= set(span)


def test_a_simulated_swing_is_fused_with_and_without_its_watch_near_the_truth(sim) -> None:
    swing, watch, truth, hit = sim
    assert hit["label"] == "MOCK" and hit["watch"] and hit["step"] == 4 and hit["problems"] == []
    assert hit["v_full"] == hit_speeds(swing)["v_full"] and hit["plain"] == hit_speeds(swing)["v60"]
    for way in ("watch", "camera"):
        assert sorted(hit["fused"][way]) == [0, 1, 2, 3]
        for value, sd in hit["fused"][way].values():
            assert sd > 0 and abs(value - truth["v_true"]) / truth["v_true"] < 0.25
        assert hit["full"][way][1] > 0 and hit["span"][way][1] > 0
    assert hit["fused"]["watch"] != hit["fused"]["camera"]  # the gyro was used
    assert {kind for kind, _, _ in hit["seconds"]} == {"60 fps", "full rate", "whole span"}
    assert len(hit["seconds"]) == 2 * (4 + 1 + 1)
    # The truth: the noise-free wrist, fitted the way measure fits it, is close to the instantaneous speed.
    assert abs(truth["v_fit_clean"] - truth["v_true"]) / truth["v_true"] < 0.1


def _write_swings(folder: Path, seeds: list[int]) -> list[dict]:
    (folder / "swings").mkdir(parents=True)
    out = []
    for seed in seeds:
        swing, watch, truth = cs.synthetic_swing_file(seed)
        swing["metadata"]["clip"] = "GC_clip.mov"
        (folder / "swings" / f"{swing['id']}.json").write_text(json.dumps(swing), encoding="utf-8")
        out.append({"swing": swing, "watch": watch, "truth": truth})
    rows = [{"hit_id": s["swing"]["id"], "clip": "GC_clip.mov", "t_contact_s": s["swing"]["metadata"]["t_hit_s"],
             "hand_speed_mps": round(hit_speeds(s["swing"])["v_full"], 3)} for s in out]
    pq.write_table(pa.Table.from_pylist(rows), folder / "hits.parquet")
    (folder / "summary.json").write_text(json.dumps({"label": "MOCK"}), encoding="utf-8")
    return out


def test_the_command_reads_a_small_swings_folder(tmp_path: Path, capsys) -> None:
    folder = tmp_path / "processed" / SESSION
    _write_swings(folder, [1, 2])
    (tmp_path / "raw").mkdir()
    assert cs.main([str(folder), "--raw", str(tmp_path / "raw")]) == 0
    out = capsys.readouterr().out
    assert f"{SESSION} (summary label MOCK): 2 swing files at 240 fps; 60 fps = every 4th frame, 4 phases" in out
    assert "labels: inputs MOCK; v_ref and the plain 60 fps fit MOCK (measuring code); fused speeds MOCK" in out
    assert "v_ref against hits.parquet's hand_speed_mps: 2 hits, largest difference 0.00" in out
    assert "hits: 2 read, 2 with v_ref, 0 with a watch window" in out
    assert "fused+watch: no pairs (no hit has a watch window)" in out
    assert "fused camera-only, 8 pairs from 2 hits: median |rel|" in out and "plain 60 fps fit, 8 pairs" in out
    assert "no watch window (2 hits):" in out and "no clock fit GC_clip.json" in out
    assert "[MEASURED]" not in out and "[PREDICTED]" not in out  # a MOCK session is MOCK everywhere


def _session_with_watch(root: Path) -> tuple[Path, Path]:
    """A made-up session with one simulated hit and its watch, laid out as measure.build and sync leave it."""
    from sync.synth import write_watch_export
    from wrist.load import Recording

    processed, raw = root / "processed", root / "raw"
    made = _write_swings(processed / SESSION, [3])[0]
    (raw / SESSION / "phone").mkdir(parents=True)
    (raw / SESSION / "session.yaml").write_text(SESSION_YAML, encoding="utf-8")
    (raw / SESSION / "phone" / "GC_clip.mov").write_bytes(b"")
    watch = made["watch"]
    step = 0.01
    on_watch = watch.t + CLOCK_GAP_S
    start = on_watch[0] - step * np.floor(on_watch[0] / step)
    t = start + step * np.arange(int(np.ceil((on_watch[-1] + 2.0) / step)))
    gyro = np.zeros((len(t), 3))
    first = int(round((on_watch[0] - start) / step))
    gyro[first:first + len(on_watch)] = watch.gyro
    acc = np.zeros((len(t), 3))
    acc[:, 2] = 9.80665
    write_watch_export(raw / SESSION / "watch" / "GC_clip_watch",
                       Recording(t=t, acc=acc, gyro=gyro, quat=None, rate_hz=100.0, orientation="none", mock=True,
                                 source="fusion test (MOCK)", device="watch"))
    pairs = [{"phone_s": p, "watch_s": p + CLOCK_GAP_S} for p in (2.0, 30.0, 70.0)]
    (processed / SESSION / "sync").mkdir()
    (processed / SESSION / "sync" / "GC_clip.json").write_text(
        json.dumps({"pairs": pairs, "drift_fitted": False, "drift_ppm": 0.0, "label": "MOCK"}), encoding="utf-8")
    return processed / SESSION, raw


def test_a_session_with_a_watch_fuses_each_cut_with_the_gyro(tmp_path: Path, capsys) -> None:
    """The exact path U1 takes on aryan's Mac, on a made-up session: the watch read the way fusion.validate --real
    --session reads it, every phase fused with it, and no verdict on one hit."""
    folder, raw = _session_with_watch(tmp_path)
    assert cs.main([str(folder), "--raw", str(raw), "--per-hit"]) == 0
    out = capsys.readouterr().out
    assert "hits: 1 read, 1 with v_ref, 1 with a watch window, 0 with a fuse that did not run" in out
    assert "fused+watch, 4 pairs from 1 hits" in out
    assert f"NO VERDICT, numbers REPORT only: 1 hits with a watch window, a verdict needs {cs.MIN_WATCH_HITS}" in out
    assert "no watch window" not in out and "[PREDICTED]" not in out
    assert "fused+watch at 60 fps against itself at full rate: 4 pairs from 1 hits" in out
    hit_line = next(line for line in out.splitlines() if line.startswith("  sim-0003:"))
    assert "fused+watch " in hit_line and "fused camera-only " in hit_line


def test_a_trials_path_is_refused_before_anything_is_opened(tmp_path: Path, monkeypatch, capsys) -> None:
    held = tmp_path / "data" / "processed" / "trials" / SESSION
    _write_swings(held, [4])
    free = tmp_path / "data" / "processed" / "sessions" / SESSION
    free.mkdir(parents=True)

    def never(*a, **k):
        raise AssertionError("the held-out folder was touched")

    for name in ("glob", "iterdir", "read_text", "read_bytes", "is_dir", "is_file", "exists", "open", "rglob"):
        monkeypatch.setattr(Path, name, never)
    assert cs.main([str(held)]) == 2
    assert "held out and never read" in capsys.readouterr().err
    assert cs.main([str(free), "--raw", str(tmp_path / "trials")]) == 2  # a held-out raw folder too
    assert "held out and never read" in capsys.readouterr().err
    assert cs.main(["--swing-files", str(held / "swings" / "sim-0004.json")]) == 2
    assert "held out and never read" in capsys.readouterr().err
    monkeypatch.undo()
    link = tmp_path / "session-link"
    link.symlink_to(held)  # a link into it is refused too
    assert cs.main([str(link)]) == 2
    assert cs.main(["--swing-files", str(link / "swings" / "sim-0004.json")]) == 2


def test_the_bars_and_their_verdicts() -> None:
    assert cs.BARS == {"median_abs": 0.05, "p90_abs": 0.10, "mean": 0.03, "coverage": 0.90}
    s = cs.stats([0.04, -0.04, 0.02, -0.02, 0.0], [True] * 5)
    assert s["n"] == 5 and np.isclose(s["median_abs"], 0.02) and np.isclose(s["mean"], 0.0)
    assert cs.verdict(s) == "PASS"
    assert cs.verdict({**s, "coverage": 0.8}) == "FAIL" and cs.verdict({**s, "mean": 0.031}) == "FAIL"
    assert cs.verdict({**s, "p90_abs": 0.11}) == "FAIL" and cs.verdict({**s, "median_abs": 0.051}) == "FAIL"
    no_interval = cs.stats([0.01, -0.01])
    assert "coverage" not in no_interval and cs.verdict(no_interval) == "PASS"
    assert cs.stats([]) is None


def test_a_committed_120_fps_swing_is_read_at_its_contact_frame(capsys) -> None:
    path = REPO / "public" / "swings" / "swing_fh_over_rotation.json"
    if not path.is_file():
        pytest.skip("public/swings/swing_fh_over_rotation.json is not in this checkout")
    assert cs.main(["--swing-files", str(path)]) == 0
    out = capsys.readouterr().out
    assert "1 swing files at 120 fps; 60 fps = every 2nd frame, 2 phases" in out
    assert ("labels: inputs MEASURED; v_ref and the plain 60 fps fit MEASURED (measuring code); fused speeds "
            "PREDICTED") in out
    assert "contact is contactFrame 48's time" in out and "fused camera-only, 2 pairs from 1 hits" in out
    assert "fused+watch: no pairs (no hit has a watch window)" in out
    with pytest.raises(SystemExit):  # no mode given: argparse says so and stops
        cs.main([])
