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


def test_nothing_outside_this_package_imports_it() -> None:
    importer = re.compile(r"^\s*(?:from|import)\s+discovery\b", re.M)
    users = [p.relative_to(SERVICES) for p in SERVICES.rglob("*.py")
             if PACKAGE not in p.parents and ".venv" not in p.parts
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
