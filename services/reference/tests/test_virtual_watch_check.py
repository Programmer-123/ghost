"""scripts/virtual_watch_check.py end to end on made-up hits: it writes c3.virtual_watch, and never from MOCK."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import coach.hits as hits_module
from reference.synth import synthetic_swing
from reference.tests.helpers import rows_with, watch_from

ROOT = Path(__file__).resolve().parents[3]
SESSION = "2026-01-01-vwtest"  # a name no real session has


def _script():
    spec = importlib.util.spec_from_file_location("virtual_watch_check", ROOT / "scripts" / "virtual_watch_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def session(tmp_path, monkeypatch):
    """Five of player1's hits, one clip each: three with a skeleton and a sync.json, one without a skeleton
    and one whose clip has no sync.json. Returns (script module, processed, raw, recordings by path, rows)."""
    mod = _script()
    processed, raw = tmp_path / "processed", tmp_path / "raw"
    folder = processed / SESSION
    (folder / "swings").mkdir(parents=True)
    (folder / "sync").mkdir()
    (raw / SESSION).mkdir(parents=True)
    rows = rows_with(5, player="player1", block="Normal-1", clip=[f"IMG_000{i}.MOV" for i in range(5)])
    for r in rows:
        r["session"] = SESSION
    pq.write_table(pa.Table.from_pylist(rows), folder / "hits.parquet")
    recordings = {}
    for i, row in enumerate(rows):
        swing = synthetic_swing(t_contact_s=float(row["t_contact_s"]), seed=i, swing_id=row["hit_id"])
        swing["metadata"] = {"hand": "R"}  # as the pipeline writes it: no MOCK label
        if i != 3:
            (folder / "swings" / f"{row['hit_id']}.json").write_text(json.dumps(swing), encoding="utf-8")
        if i == 4:
            continue  # its clip has no sync.json
        rec, fit = watch_from(swing)
        watch_path = str(tmp_path / f"watch{i}")
        recordings[watch_path] = rec
        sync = {"label": "MEASURED", "offset_s": fit.offset_s, "drift_ppm": fit.drift_ppm, "rms_ms": 1.0,
                "n_impacts": 20, "source": {"clip": f"/Volumes/phone/{row['clip'].lower()}", "watch": watch_path}}
        (folder / "sync" / f"clip{i}.json").write_text(json.dumps(sync), encoding="utf-8")
    (folder / "sync" / "broken.json").write_text("{", encoding="utf-8")
    monkeypatch.setattr(mod, "load_recording", lambda path: recordings[str(path)])
    monkeypatch.setattr(hits_module, "RAW_SESSIONS", raw)
    monkeypatch.delenv("GHOST_SESSION", raising=False)
    return mod, processed, raw, recordings, rows


def test_the_check_agrees_with_a_watch_that_read_the_same_arm(session):
    mod, processed, raw, _, rows = session
    entry = mod.run(SESSION, block="Normal", sessions_dir=processed, raw_dir=raw)
    assert entry["label"] == "MEASURED" and entry["n_hits"] == 3 and entry["session"] == SESSION
    assert entry["median_correlation"] > 0.99 and entry["trusted"] is True
    assert abs(entry["median_peak_dt_ms"]) < 3.0
    assert 0.85 < entry["median_peak_ratio"] <= 1.0  # the virtual watch is smoothed (20 ms), the made-up one not
    assert [h["hit"] for h in entry["per_hit"]] == [r["hit_id"] for r in rows[:3]]
    whys = {s["hit"]: s["why"] for s in entry["skipped"]}
    assert "no skeleton file" in whys[rows[3]["hit_id"]] and "no sync.json for clip" in whys[rows[4]["hit_id"]]


def test_the_command_writes_c3_and_keeps_everything_else(session, tmp_path):
    mod, processed, raw, _, _ = session
    mod.PROCESSED_SESSIONS, mod.RAW_SESSIONS = processed, raw
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"c1": {"kept": True}, "c3": {"other": 1}}), encoding="utf-8")
    assert mod.main([SESSION, "--block", "Normal", "--results", str(results)]) == 0
    data = json.loads(results.read_text(encoding="utf-8"))
    assert data["c1"] == {"kept": True} and data["c3"]["other"] == 1
    assert data["c3"]["virtual_watch"]["n_hits"] == 3 and data["c3"]["virtual_watch"]["label"] == "MEASURED"
    assert data["c3"]["virtual_watch"]["script"] == "scripts/virtual_watch_check.py"


def test_named_hits_and_a_given_sync_file(session, tmp_path):
    mod, processed, raw, _, rows = session
    entry = mod.run(SESSION, hit_ids=[rows[1]["hit_id"]], sessions_dir=processed, raw_dir=raw)
    assert entry["n_hits"] == 1 and entry["blocks"] == "all"
    with pytest.raises(SystemExit, match="no such hits"):
        mod.run(SESSION, hit_ids=["nope"], sessions_dir=processed, raw_dir=raw)
    # A sync.json given by hand wins over the session's own for the same clip.
    other = tmp_path / "given.json"
    other.write_text(json.dumps({"label": "MEASURED", "error": "no knocks matched",
                                 "source": {"clip": rows[0]["clip"], "watch": "x"}}), encoding="utf-8")
    entry = mod.run(SESSION, hit_ids=[rows[0]["hit_id"]], sync_files=[other], sessions_dir=processed, raw_dir=raw)
    assert entry["n_hits"] == 0 and "no clock fit" in entry["skipped"][0]["why"]


def test_a_mock_watch_or_no_hits_is_never_written(session, tmp_path):
    mod, processed, raw, recordings, _ = session
    for rec_path, rec in list(recordings.items()):
        recordings[rec_path] = rec.__class__(**{**rec.__dict__, "mock": True})
    mod.PROCESSED_SESSIONS, mod.RAW_SESSIONS = processed, raw
    results = tmp_path / "results.json"
    assert mod.main([SESSION, "--block", "Normal", "--results", str(results)]) == 2
    assert not results.exists()
    assert mod.main([SESSION, "--block", "Normal", "--results", str(results), "--no-write"]) == 0
    assert not results.exists()


def test_the_mock_hit_table_is_never_written(tmp_path, monkeypatch, capsys):
    mod = _script()
    mod.PROCESSED_SESSIONS = tmp_path / "none"  # no session on file: the MOCK hit table
    monkeypatch.delenv("GHOST_SESSION", raising=False)
    results = tmp_path / "results.json"
    assert mod.main(["--results", str(results)]) == 2
    assert not results.exists() and "MOCK" in capsys.readouterr().err
