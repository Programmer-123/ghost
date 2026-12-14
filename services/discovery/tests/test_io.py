"""File reading and writing, the days this package refuses, and the package's isolation. Owner: aryan."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from discovery import io as dio
from discovery.errors import DataError
from physics.tests.swing_factory import make_swing

SERVICES = Path(__file__).resolve().parents[2]
PACKAGE = SERVICES / "discovery"
FRONTIER = ("fusion", "twoview", "racket", "ghostgen", "mechanics", "onboarding", "population", "wristnet",
            "strike", "causal", "autocal", "balltrack")


def test_lines_json_and_small_files_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "r.jsonl"
    assert dio.file_size(path) == -1
    added = dio.append_line(path, '{"a":1}') + dio.append_line(path, '{"b":2}', durable=False)
    assert dio.read_lines(path) == ['{"a":1}', '{"b":2}', ""] and added == dio.file_size(path)
    dio.write_text(tmp_path / "h.json", '{"x": 1}\n')
    assert dio.read_json(tmp_path / "h.json") == {"x": 1}
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    with pytest.raises(DataError, match="not valid JSON"):
        dio.read_json(tmp_path / "bad.json")
    with pytest.raises(DataError, match="does not exist"):
        dio.read_json(tmp_path / "none.json")
    dio.write_json(tmp_path / "out" / "report.json", {"v": float("nan") if False else None, "report_only": True})
    assert json.loads((tmp_path / "out" / "report.json").read_text())["report_only"] is True


def test_blind_trial_tables_and_held_out_discovery_days_are_refused(monkeypatch) -> None:
    import coach.analysis as analysis

    monkeypatch.setattr(analysis, "read_heldout", lambda *a, **k: analysis.HeldOut((), ("2026-12-06",), False, "t"))
    blind = SimpleNamespace(session="2026-12-09-trial", rows=[{"block": "T01"}])
    with pytest.raises(DataError, match="blind-trial"):
        dio.check_session(blind, "confirmation")
    sunday = SimpleNamespace(session="2026-12-06-data2", rows=[{"block": "B1"}])
    with pytest.raises(DataError, match="held-out day"):
        dio.check_session(sunday, "discovery")
    dio.check_session(sunday, "confirmation")
    dio.check_session(SimpleNamespace(session="2026-12-05-data1", rows=[{"block": "B1"}]), "discovery")


def test_a_missing_session_is_a_plain_error(tmp_path: Path) -> None:
    assert not dio.session_exists("2026-12-05-data1", tmp_path)
    with pytest.raises(DataError, match="no session"):
        dio.load_session("2026-12-05-data1", "discovery", sessions_dir=tmp_path)


def test_a_swing_file_is_read_on_a_clock_that_starts_at_contact(tmp_path: Path) -> None:
    swing = make_swing(y_up=True)
    swing["metadata"] = {"sound_travel_s": 0.01, "hand": "right"}
    path = tmp_path / "swing.json"
    path.write_text(json.dumps(swing), encoding="utf-8")
    t_contact = float(swing["frames"][95]["t"]) + 0.01
    got = dio.read_swing(path, t_contact, "right")
    assert got is not None and got["contact"] == 95 and got["hand"] == "right"
    assert got["joints"].shape == (len(swing["frames"]), 33, 3)
    assert abs(got["times"][95]) < 1e-9 and np.all(np.diff(got["times"]) > 0)
    assert dio.read_swing(tmp_path / "missing.json", t_contact, "right") is None
    assert dio.read_swing(path, None, "right")["contact"] == 95      # falls back to the file's contact frame


# visionprops (frontier build 17, report only) proposes instruments through this package's sandbox and registry by
# design; its own test keeps counted code from importing it. Nothing else may import discovery.
BUILT_ON_DISCOVERY = {"visionprops"}


def test_nothing_outside_this_package_imports_it() -> None:
    importer = re.compile(r"^\s*(?:from|import)\s+discovery\b", re.M)
    users = [p.relative_to(SERVICES) for p in SERVICES.rglob("*.py")
             if PACKAGE not in p.parents and ".venv" not in p.parts
             and p.relative_to(SERVICES).parts[0] not in BUILT_ON_DISCOVERY
             and importer.search(p.read_text(encoding="utf-8", errors="replace"))]
    assert users == []


def test_this_package_imports_no_forbidden_module_and_opens_no_trial_folder() -> None:
    forbidden = re.compile(r"^\s*(?:from|import)\s+(reference\b|coach\.reference_tools|coach\.watch_both|"
                           + "|".join(rf"{name}\b" for name in FRONTIER) + ")", re.M)
    for p in PACKAGE.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert not forbidden.search(text), p
        word = "tri" + "als"                                             # spelt so this file passes too
        assert f'{word}"' not in text and f'{word}/"' not in text and f"'{word}" not in text, p
        assert chr(0x2014) not in text, p                                  # no em-dashes
        assert all(len(line) <= 120 for line in text.splitlines()), p


def _write_swing(path: Path, swing: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(swing), encoding="utf-8")
    return path


def test_time_zero_is_the_files_moment_of_contact_in_every_mode(tmp_path: Path) -> None:
    swing = make_swing(y_up=True)
    t95 = float(swing["frames"][95]["t"])
    # a file whose contact came from an index: no sound_travel_s, no t_hit_s; t_contact_s is far from it
    swing["metadata"] = {"sound_travel_s": None, "t_hit_s": None, "contact_from": "index", "hand": "right"}
    got = dio.read_swing(_write_swing(tmp_path / "index.json", swing), t95 + 0.3, "right")
    assert got is not None and got["contact"] == 95 and abs(got["times"][95]) < 1e-9
    # a file from sound: t_hit_s is the moment of contact, which need not sit exactly on a frame
    swing["metadata"] = {"sound_travel_s": 0.015, "t_hit_s": t95 + 0.001, "hand": "right"}
    got = dio.read_swing(_write_swing(tmp_path / "sound.json", swing), t95 + 0.016, "right")
    assert got is not None and abs(got["times"][95] + 0.001) < 1e-9
    assert "_hit_s" not in got


def test_the_watch_is_read_at_contact_less_the_sync_files_sound_delay(tmp_path: Path, monkeypatch) -> None:
    import wrist.load

    rec_t = np.arange(100.0, 110.0, 0.01)
    rec = SimpleNamespace(t=rec_t, gyro=np.stack([rec_t] * 3, axis=1), acc=np.zeros((len(rec_t), 3)), quat=None,
                          gap_overlapping=lambda a, b: False)
    monkeypatch.setattr(wrist.load, "load_recording", lambda source: rec)
    sync = {"source": {"clip": "IMG_1.MOV", "watch": "watch.zip"}, "sound_delay_ms": 15.0,
            "pairs": [{"phone_s": 0.0, "watch_s": 100.0}, {"phone_s": 10.0, "watch_s": 110.0}]}
    _write_swing(tmp_path / "sess" / "sync" / "IMG_1.json", sync)
    rows = [{"clip": "IMG_1.MOV", "t_contact_s": 5.0}, {"clip": "IMG_1.MOV", "t_contact_s": None}]
    out, note = dio.watch_windows(SimpleNamespace(session="sess"), rows, tmp_path, 0.2)
    assert out[1] is None and "1 of 2" in note
    centre = out[0]["gyro"][:, 0] - out[0]["t"]                  # gyro holds the watch clock, t is from contact
    assert np.allclose(centre, 104.985, atol=1e-6)               # 5.0 s less 15 ms on the fitted watch clock


def test_the_sound_note_tells_a_refused_clip_from_a_missing_one(tmp_path: Path, monkeypatch) -> None:
    import acoustic.audio

    phone = tmp_path / "sess" / "phone"
    phone.mkdir(parents=True)
    (phone / "a.wav").write_bytes(b"not really a wav")

    def refuse(path, *args, **kwargs):
        raise ValueError("SlowedAudioError: this clip is not real time")

    monkeypatch.setattr(acoustic.audio, "load_audio", refuse)
    rows = [{"clip": "a.wav", "t_contact_s": 0.5}, {"clip": "b.wav", "t_contact_s": 0.5}]
    out, note = dio.sound_snippets(SimpleNamespace(session="sess"), rows, tmp_path, 0.02, 0.08)
    assert out == [None, None]
    assert "0 of 2 read, 1 refused by load_audio, 1 not on this machine" in note
    assert "a.wav: ValueError: SlowedAudioError" in note


def _tiny_table(tmp_path: Path, n: int) -> SimpleNamespace:
    from measure.hit_files import swing_path
    from model.data import FEATURES, OUTCOMES

    rng = np.random.default_rng(3)
    rows = []
    for i in range(n):
        swing = make_swing(y_up=True)
        t95 = float(swing["frames"][95]["t"])
        swing["metadata"] = {"sound_travel_s": 0.015, "t_hit_s": t95, "hand": "right"}
        row = {"hit_id": f"h{i:03d}", "event": "drive", "clean": True, "block": f"b{i % 4}", "clip": "IMG_1.MOV",
               "t_contact_s": t95 + 0.015, **{f: float(rng.normal()) for f in FEATURES},
               **{o: float(rng.normal()) for o in OUTCOMES}}
        if i == 0:
            row["speed_launch_mps"] = None                       # a hit without an outcome is still in the Day
        if i != 1:                                               # hit 1 has no swing file and is left out
            _write_swing(swing_path("tiny", row["hit_id"], tmp_path / "sessions"), swing)
        rows.append(row)
    rows.append({**rows[2], "hit_id": "x", "clean": False})      # not clean: left out
    return SimpleNamespace(session="tiny", rows=rows, mock=True, geometry=None)


def test_a_tiny_made_up_session_becomes_a_day(tmp_path: Path) -> None:
    from model.data import OUTCOMES

    table = _tiny_table(tmp_path, 33)
    day, outcomes = dio.day_from_table(table, tmp_path / "sessions", tmp_path / "raw", with_sound=True)
    assert day.n == 32 and day.label == "MOCK" and "h001" not in day.hit_ids and "x" not in day.hit_ids
    assert outcomes.values.shape == (32, len(OUTCOMES)) and np.isnan(outcomes.values[0, 0])
    swings, watch, sound = day.arrays
    assert all(abs(s["times"][s["contact"]]) < 1e-9 for s in swings)
    assert watch == [None] * 32 and sound == [None] * 32
    assert any("no sync files" in note for note in day.notes)
    assert any("1 not on this machine" in note for note in day.notes)
    with pytest.raises(DataError, match="at least 30"):
        dio.day_from_table(_tiny_table(tmp_path / "small", 30), tmp_path / "small" / "sessions", tmp_path / "raw")
