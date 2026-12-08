"""The commands: SMOKE on the tiny plan, --real on a MOCK session in tmp_path, exit codes. Owner: aryan."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from coach.hit_table import HIT_TABLE_COLUMNS
from coach.hits import REPO_ROOT
from sync.synth import write_watch_export
from wrist.load import Recording
from wristlive import golden, validate, worlds
from wristnet.windows import G

SERVICES = Path(__file__).resolve().parents[2]
SESSION = "2026-12-05-data1"


def test_smoke_prints_smoke_never_pass_or_fail(tmp_path: Path, capsys):
    out = tmp_path / "smoke.json"
    assert validate.main(["--synthetic", "--smoke", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    results = re.findall(r"\s(PASS|MARGINAL|FAIL|SMOKE)$", text, re.M)
    assert results and set(results) == {"SMOKE"}
    report = json.loads(out.read_text())
    assert report["report_only"] is True and report["label"] == "MOCK"
    assert {c["id"] for c in report["checks"]} >= {"L1", "L2", "L2b", "L3", "L4", "L5", "L6", "M1", "G1", "A3"}
    assert all(len(line) <= 120 for line in text.splitlines())


def test_json_path_is_checked_before_the_run(tmp_path: Path, capsys):
    bad = REPO_ROOT / "data" / "raw" / "wristlive-test-never.json"
    assert validate.main(["--synthetic", "--smoke", "--json", str(bad)]) == 2
    assert not bad.exists() and "Can't validate" in capsys.readouterr().err


def _mock_session(tmp_path: Path) -> tuple[Path, Path, worlds.Stream]:
    w = replace(worlds.MAIN, hits_per_block=1, practice=1, walks=1, pickups=1)
    s = worlds.simulate_stream(4200, w)
    rec = Recording(t=s.t, acc=s.acc_g * G + np.array([0.0, 0.0, G]), gyro=s.gyro, quat=None, rate_hz=100.0,
                    orientation="none", mock=True, source="test", device="watch")
    raw = tmp_path / "raw"
    write_watch_export(raw / SESSION / "watch" / "export1", rec, units="g")
    processed = tmp_path / "processed"
    (processed / SESSION / "sync").mkdir(parents=True)
    sync = {"label": "MOCK", "offset_s": 0.0, "drift_ppm": 0.0, "drift_fitted": False, "t_mid_s": 0.0,
            "offset_mid_unc_ms": 1.0, "sound_delay_ms": 0.0, "pairs": [],
            "source": {"clip": "clip1.mov", "watch": "export1"}}
    (processed / SESSION / "sync" / "clip1.json").write_text(json.dumps(sync))
    rows = []
    rng = np.random.default_rng(3)
    for i, e in enumerate(s.hits):
        row = {c: None for c in HIT_TABLE_COLUMNS}
        row.update({"hit_id": e.hit_id, "block": e.block, "clip": "clip1.mov", "t_contact_s": e.t_s,
                    "player_id": "player1", "event": "drive", "clean": True, "wall_y_m": 1.7 + 0.1 * rng.normal(),
                    "hit_no": i + 1})
        rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows), processed / SESSION / "hits.parquet")
    return processed, raw, s


def test_real_on_a_mock_session_finds_the_hits_and_says_n_of_m(tmp_path: Path, capsys):
    processed, raw, s = _mock_session(tmp_path)
    out = tmp_path / "real.json"
    code = validate.main(["--real", "--sessions-dir", str(processed), "--raw-dir", str(raw), "--json", str(out)])
    text = capsys.readouterr().out
    assert code == 0, text
    assert f"{len(s.hits)} of {len(s.hits)} hits found" in text and "[MOCK]" in text
    report = json.loads(out.read_text())
    assert report["report_only"] is True and report["exit_code"] == 0


def test_real_with_nothing_to_compare_exits_3_and_says_0_of_0(tmp_path: Path, capsys):
    assert validate.main(["--real", "--sessions-dir", str(tmp_path / "none")]) == 3
    text = capsys.readouterr().out
    assert "0 of 0 hits found" in text and "NOT RUN" in text and "exit 3" in text


def test_real_with_hits_but_no_watch_fit_is_not_run(tmp_path: Path, capsys):
    processed, raw, _ = _mock_session(tmp_path)
    (processed / SESSION / "sync" / "clip1.json").unlink()
    assert validate.main(["--real", "--sessions-dir", str(processed), "--raw-dir", str(raw)]) == 3
    assert "0 of 0 hits found" in capsys.readouterr().out


@pytest.mark.parametrize("damage", ["parquet", "sync", "trial"])
def test_real_input_errors_exit_2(tmp_path: Path, damage: str, capsys):
    processed, raw, _ = _mock_session(tmp_path)
    args = ["--real", "--sessions-dir", str(processed), "--raw-dir", str(raw)]
    if damage == "parquet":
        (processed / SESSION / "hits.parquet").write_bytes(b"not parquet")
    elif damage == "sync":
        (processed / SESSION / "sync" / "clip1.json").write_text("{")
    else:
        args += ["--session", "2026-12-09-Trial3"]
    assert validate.main(args) == 2
    assert "exit 2" in capsys.readouterr().out


def test_golden_command_writes_new_files_only(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(golden, "make", lambda n, f: ({"report_only": True, "m": 1}, {"report_only": True,
                                                                                      "vectors": [], "fires": [],
                                                                                      "samples": 0}))
    folder = tmp_path / "g"
    assert golden.main(["--out", str(folder)]) == 0
    assert (folder / "model.json").exists() and (folder / "golden.json").exists()
    assert golden.main(["--out", str(folder)]) == 2


def test_golden_vectors_are_deterministic_and_self_consistent():
    d1, g1 = golden.make(2, 336, 2, stretch_s=60.0)
    d2, g2 = golden.make(2, 336, 2, stretch_s=60.0)
    assert json.dumps(g1) == json.dumps(g2) and json.dumps(d1) == json.dumps(d2)
    assert g1["vectors"] and g1["fires"]
    v = g1["vectors"][0]
    counts, pred = golden.plain_predict(d1, golden.from_bits(v["window_bits"], (6, 71)))
    assert counts == v["counts"] and int(np.array([pred], dtype=np.float32).view(np.uint32)[0]) == v["prediction_bits"]


def test_nothing_outside_the_package_imports_it_and_it_imports_nothing_forbidden():
    importer = re.compile(r"^\s*(?:from|import)\s+wristlive\b", re.M)
    users = [p for p in SERVICES.rglob("*.py") if "wristlive" not in p.parts and ".venv" not in p.parts
             and importer.search(p.read_text(encoding="utf-8", errors="replace"))]
    assert users == []
    forbidden = re.compile(r"^\s*(?:from|import)\s+(reference|coach\.reference_tools|coach\.watch_both)\b", re.M)
    for p in (SERVICES / "wristlive").rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert not forbidden.search(text), p
        assert chr(0x2014) not in text, p
        assert all(len(line) <= 120 for line in text.splitlines()), p
