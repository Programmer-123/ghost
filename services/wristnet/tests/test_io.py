"""A real session's windows from the repo's own watch alignment, on a MOCK session written to tmp_path. Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from coach.hit_table import HIT_TABLE_COLUMNS
from sync.synth import write_watch_export
from wrist.load import Recording
from wristnet import io as wio
from wristnet import simulate as sim
from wristnet.windows import G


def _row(hit_id: str, clip: str, t: float, scalars: dict[str, float]) -> dict:
    row = {c: None for c in HIT_TABLE_COLUMNS}
    row.update({"hit_id": hit_id, "block": "normal", "clip": clip, "t_contact_s": t, "player_id": "player1",
                "event": "drive", "clean": True, "wall_y_m": 1.8, **scalars})
    return row


def _session(tmp_path: Path) -> tuple[Path, Path, sim.Hit]:
    hit = sim.simulate_session(77, blocks=("normal",), hits_per_block=1).hits[0]
    rec = hit.recording
    assert rec is not None
    export = tmp_path / "raw" / "S1" / "watch" / "export1"
    with_gravity = Recording(t=rec.t, acc=rec.acc + np.array([0.0, 0.0, G]), gyro=rec.gyro, quat=rec.quat,
                             rate_hz=rec.rate_hz, orientation="quaternion", mock=True, source="test", device="watch")
    write_watch_export(export, with_gravity, units="g")
    processed = tmp_path / "processed"
    (processed / "S1" / "sync").mkdir(parents=True)
    sync = {"label": "MOCK", "offset_s": 0.0, "drift_ppm": 0.0, "drift_fitted": False, "t_mid_s": 0.0,
            "offset_mid_unc_ms": 1.0, "sound_delay_ms": 0.0, "pairs": [],
            "source": {"clip": "clip1.mov", "watch": str(export)}}
    (processed / "S1" / "sync" / "clip1.json").write_text(json.dumps(sync))
    rows = [_row("h1", "clip1.mov", hit.t_contact_s, hit.scalars), _row("h2", "clip2.mov", 5.0, hit.scalars)]
    pq.write_table(pa.Table.from_pylist(rows), processed / "S1" / "hits.parquet")
    return processed, tmp_path / "raw", hit


def test_windows_reuse_the_clock_fit_and_say_what_is_missing(tmp_path: Path):
    processed, raw, hit = _session(tmp_path)
    sw = wio.windows("S1", sessions_dir=processed, raw_dir=raw)
    assert sw.windows.hit_ids == ["h1"] and sw.label == "MOCK"
    assert np.allclose(sw.windows.X[0], hit.window.data, atol=2e-3)
    assert sw.windows.left_out == [{"hit": "h2", "why": "no watch clock fit for clip clip2.mov"}]
    assert sw.windows.windows[0].sync_unc_ms is not None


def test_a_missing_watch_file_is_named(tmp_path: Path):
    processed, raw, _ = _session(tmp_path)
    path = processed / "S1" / "sync" / "clip1.json"
    sync = json.loads(path.read_text())
    sync["source"]["watch"] = "gone/export9"
    path.write_text(json.dumps(sync))
    sw = wio.windows("S1", sessions_dir=processed, raw_dir=raw)
    why = {d["hit"]: d["why"] for d in sw.windows.left_out}
    assert not sw.windows.windows and "export9" in why["h1"] and sw.label == "MOCK"
    assert sw.missing and "no hit had a usable watch window" in sw.missing[0]


def test_no_session_means_a_plain_error_never_the_mock_table(tmp_path: Path):
    with pytest.raises(wio.SessionDataError, match="measure/build.py"):
        wio.windows("2026-12-05-data1", sessions_dir=tmp_path)
    with pytest.raises(wio.SessionDataError, match="name a session"):
        wio.windows("", sessions_dir=tmp_path)
    assert not wio.session_exists("2026-12-05-data1", sessions_dir=tmp_path)
