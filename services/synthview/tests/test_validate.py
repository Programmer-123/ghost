"""validate --real's exit codes and its court test on scratch sessions. Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from synthview import validate
from synthview.render import render_clip
from synthview.settings import TRAIN, dev_seeds

NAME = "2026-12-05-data1"


def _rows(n: int, clip: str = "c1.mov", start: int = 30) -> list[dict]:
    from coach.hits import load_mock

    base = dict(load_mock().rows[0])
    rows = []
    for i in range(n):
        r = dict(base)
        r.update({"hit_id": f"{NAME}-{i:03d}", "session": NAME, "player_id": "player1", "block": "B01",
                  "event": "drive", "clean": True, "clip": clip, "contact_frame": start + 40 * i, "fps_real": 240.0})
        rows.append(r)
    return rows


def _session(tmp_path: Path, rows: list[dict], yaml_text: str | None = "player: player1\nhand: right\n") -> tuple:
    import pyarrow as pa
    import pyarrow.parquet as pq

    sdir, rdir = tmp_path / "processed", tmp_path / "raw"
    (sdir / NAME).mkdir(parents=True)
    (rdir / NAME / "phone").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), sdir / NAME / "hits.parquet")
    if yaml_text is not None:
        (rdir / NAME / "session.yaml").write_text(yaml_text)
    return sdir, rdir


def _run(args: list[str], capsys) -> tuple[int, str]:
    code = validate.main(args)
    return code, capsys.readouterr().out


def test_no_session_is_not_run_exit_3(tmp_path, capsys):
    (tmp_path / "processed").mkdir()
    out_json = tmp_path / "r.json"
    code, out = _run(["--real", "--sessions-dir", str(tmp_path / "processed"), "--raw-dir", str(tmp_path / "raw"),
                      "--json", str(out_json)], capsys)
    assert code == 3 and "0 of 0 hits compared" in out and "exit 3" in out
    table = json.loads(out_json.read_text())
    assert table["report_only"] is True and table["checks"][0]["result"] == "NOT RUN"
    assert table["checks"][0]["details"] == {}
    code, out = _run(["--real", "--sessions-dir", str(tmp_path / "processed"), "--json", str(out_json)], capsys)
    assert code == 2 and "0 of 0 hits compared" in out  # never overwrites


def test_missing_clips_are_not_run_with_n_of_m(tmp_path, capsys):
    sdir, rdir = _session(tmp_path, _rows(3))
    code, out = _run(["--real", "--sessions-dir", str(sdir), "--raw-dir", str(rdir)], capsys)
    assert code == 3 and "0 of 3 hits compared" in out


@pytest.mark.parametrize("problem", ["yaml", "video", "missing_dir", "trial_name"])
def test_input_errors_exit_2(tmp_path, capsys, problem):
    rows = _rows(2)
    sdir, rdir = _session(tmp_path, rows, "player: [unclosed\n  - : :" if problem == "yaml" else "hand: right\n")
    if problem == "video":
        (rdir / NAME / "phone" / "c1.mov").write_bytes(b"\x00" * 64)
    args = ["--real", "--sessions-dir", str(sdir), "--raw-dir", str(rdir)]
    if problem == "missing_dir":
        args = ["--real", "--sessions-dir", str(tmp_path / "nowhere")]
    if problem == "trial_name":
        args += ["--session", "2026-12-09-trial1"]
    code, out = _run(args, capsys)
    assert code == 2 and "hits compared; exit 2" in out


def test_court_test_runs_end_to_end_on_a_small_video(tmp_path, capsys, monkeypatch):
    rows = _rows(20, start=30)
    sdir, rdir = _session(tmp_path, rows)
    clip = render_clip(dev_seeds(1, offset=800)[0], TRAIN)
    writer = cv2.VideoWriter(str(rdir / NAME / "phone" / "c1.mov"), cv2.VideoWriter_fourcc(*"MJPG"), 240.0,
                             (640, 360))
    frames = np.concatenate([clip.frames] * 26)[:830]
    for f in frames:
        writer.write(f)
    writer.release()
    real = validate.real
    monkeypatch.setattr(validate, "real", lambda *a, **k: real(*a, **{**k, "n_train": 6}))
    out_json = tmp_path / "c1.json"
    code, out = _run(["--real", "--sessions-dir", str(sdir), "--raw-dir", str(rdir), "--json", str(out_json)], capsys)
    assert code in (0, 1)
    assert "20 of 20 hits compared" in out and f"exit {code}" in out
    table = json.loads(out_json.read_text())
    c1 = table["checks"][0]
    assert c1["id"] == "C1" and c1["details"]["compared"] == 20 and table["label"].startswith("PREDICTED")
