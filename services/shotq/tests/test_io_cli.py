"""Tests for files and the command line: input labels, guards, exit codes, no overwrite, no links. Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from shotq import io
from shotq import mock
from shotq import outcomes as oc
from shotq.__main__ import main


def _session(tmp: Path, m: dict, eye: dict | None = None) -> tuple[Path, Path, Path]:
    folder = tmp / "sess"
    (folder / "phone").mkdir(parents=True)
    (folder / "session.yaml").write_text(yaml.safe_dump(m["session"]), encoding="utf-8")
    if eye is not None:
        (folder / "pilot_eye.yaml").write_text(yaml.safe_dump(eye), encoding="utf-8")
    hits = tmp / "built" / "hits.parquet"
    hits.parent.mkdir()
    pd.DataFrame(m["rows"]).to_parquet(hits)
    bj = tmp / "bounces.json"
    bj.write_text(json.dumps(m["bounces"]), encoding="utf-8")
    return folder, hits, bj


def _real(m: dict) -> dict:
    """The MOCK session presented as a real one, with a bounces.json in bounce's fixed shape and a person-clicked
    floor map (labels are then decided by the inputs, not the mock flag)."""
    from shotq.tests.test_review_fixes import bounce_file

    m = dict(m)
    m["session"] = {k: v for k, v in m["session"].items() if k != "mock"}
    m["rows"] = [dict(r, flags="speed from the found wall point") for r in m["rows"]]
    m["bounces"] = bounce_file(m["bounces"]["bounces"], "MEASURED")
    return m


def test_label_command_writes_labels_and_never_overwrites(tmp_path, capsys):
    folder, hits, bj = _session(tmp_path, mock.make(1, 30, 2))
    out = tmp_path / "out"
    assert main(["label", "--session", str(folder), "--hits", str(hits), "--bounces", str(bj), "--out", str(out)]) == 0
    rep = json.loads((out / "labels.json").read_text())
    assert rep["report_only"] is True and rep["label"] == "MOCK" and rep["rule"]["applied"] == "full"
    assert sum(rep["counts"].values()) == 30 and (out / "labels.md").exists()
    assert all(s["data_label"] == "MOCK" for s in rep["shots"])
    before = (out / "labels.json").read_bytes()
    assert main(["label", "--session", str(folder), "--hits", str(hits), "--out", str(out)]) == 2
    assert (out / "labels.json").read_bytes() == before


def test_wall_points_are_predicted_unless_the_user_states_hand_clicks_and_the_map_maps_the_wall(tmp_path):
    m = _real(mock.make(2, 20, 2))
    outs, _, note = oc.build(m["session"], m["rows"], m["bounces"], {}, False, wall_hand_clicked=True)
    assert {o.wall_label for o in outs if o.wall_x_m is not None} == {"PREDICTED"}
    assert note["wall_maps"]["A"]["usable_clicks"] is False
    eye = {"wall_px": {"A": {"tin_left": [100, 800], "tin_right": [1800, 800], "service_left": [110, 500],
                             "service_right": [1790, 500]}}}
    outs, _, note = oc.build(m["session"], m["rows"], m["bounces"], eye, False)
    assert {o.wall_label for o in outs if o.wall_x_m is not None} == {"PREDICTED"}  # the default (review MUST 1a)
    outs, _, note = oc.build(m["session"], m["rows"], m["bounces"], eye, False, wall_hand_clicked=True)
    assert note["wall_maps"]["A"]["usable_clicks"] is True
    assert {o.wall_label for o in outs if o.wall_x_m is not None} == {"MEASURED"}
    assert {o.bounce_label for o in outs if o.bounce_x_m is not None} == {"MEASURED"}
    outs, _, _ = oc.build(m["session"], m["rows"], m["bounces"], eye, False, wall_predicted=True,
                          wall_hand_clicked=True)
    assert {o.wall_label for o in outs if o.wall_x_m is not None} == {"PREDICTED"}


def test_a_failed_wall_point_or_a_missing_bounce_is_unlabelled_with_its_reason(tmp_path):
    m = _real(mock.make(3, 10, 1))
    m["rows"][0].update(src_wall_point="failed", wall_x_m=None, wall_y_m=None,
                        flags="no watch file; wall point not found: no turn in the ball's track near the wall sound")
    outs, _, _ = oc.build(m["session"], m["rows"], m["bounces"], {}, False)
    assert outs[0].wall_x_m is None and "no turn" in outs[0].wall_why
    nf = [o for o, b in zip(outs, m["bounces"]["bounces"]) if not b["found"]]
    assert all(o.bounce_why for o in nf)


def test_bad_inputs_exit_2(tmp_path):
    m = mock.make(4, 12, 1)
    folder, hits, bj = _session(tmp_path, m)
    other = dict(m["bounces"], session="another-session")
    obj = tmp_path / "other.json"
    obj.write_text(json.dumps(other))
    args = ["label", "--session", str(folder), "--hits", str(hits), "--out", str(tmp_path / "o1")]
    assert main(args[:-2] + ["--bounces", str(obj), "--out", str(tmp_path / "o1")]) == 2
    assert main(["label", "--session", str(tmp_path / "nope"), "--hits", str(hits), "--out", str(tmp_path / "o2")]) == 2
    assert main(["label", "--session", str(folder), "--hits", str(tmp_path / "no.parquet"),
                 "--out", str(tmp_path / "o3")]) == 2
    assert main(["label", "--session", str(folder), "--hits", str(hits), "--rule", "full",
                 "--out", str(tmp_path / "o4")]) == 2  # the full rule needs bounces
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2]")
    assert main(args[:-2] + ["--bounces", str(bad), "--out", str(tmp_path / "o5")]) == 2


def test_never_writes_in_raw_trials_the_session_folder_or_through_a_link(tmp_path):
    folder, hits, bj = _session(tmp_path, mock.make(5, 12, 1))
    base = ["label", "--session", str(folder), "--hits", str(hits)]
    assert main(base + ["--out", str(tmp_path / "data" / "raw" / "x")]) == 2
    assert main(base + ["--out", str(tmp_path / "data" / "processed" / "trials" / "x")]) == 2
    assert main(base + ["--out", str(folder / "shotq")]) == 2
    rawdir = tmp_path / "data" / "raw" / "sessions"
    rawdir.mkdir(parents=True)
    (tmp_path / "innocent").symlink_to(rawdir, target_is_directory=True)
    assert main(base + ["--out", str(tmp_path / "innocent" / "x")]) == 2  # a link that leads into data/raw
    assert not any(rawdir.iterdir())
    (tmp_path / "into_session").symlink_to(folder, target_is_directory=True)
    assert main(base + ["--out", str(tmp_path / "into_session" / "x")]) == 2
    plain = tmp_path / "elsewhere"
    plain.mkdir()
    (tmp_path / "outlink").symlink_to(plain, target_is_directory=True)
    assert main(base + ["--out", str(tmp_path / "outlink")]) == 2  # the --out folder itself is a link
    assert not any(plain.iterdir())
    with pytest.raises(io.ShotqIOError):
        io.check_read(tmp_path / "data" / "processed" / "trials" / "predictions.jsonl")


def test_write_new_refuses_a_planted_link(tmp_path):
    target = tmp_path / "victim.txt"
    target.write_text("keep")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "labels.json").symlink_to(target)
    with pytest.raises(io.ShotqIOError):
        io.new_file(tmp_path / "out", "labels.json")
    with pytest.raises(io.ShotqIOError):
        io.write_new(tmp_path / "out" / "labels.json", "x")
    assert target.read_text() == "keep"
    with pytest.raises(io.ShotqIOError):
        io.new_file(tmp_path / "out", "../escape.json")


def test_contrast_exits_3_on_a_tiny_session_and_0_on_a_full_one(tmp_path):
    folder, hits, bj = _session(tmp_path, mock.make(6, 12, 1))
    out = tmp_path / "c1"
    assert main(["contrast", "--session", str(folder), "--hits", str(hits), "--bounces", str(bj),
                 "--out", str(out)]) == 3
    rep = json.loads((out / "contrast.json").read_text())
    assert rep["status"] == "not enough data" and rep["report_only"] is True
    t2 = tmp_path / "big"
    t2.mkdir()
    folder, hits, bj = _session(t2, mock.make(7, 150, 5, plant="elbow_deg", d=1.5))
    assert main(["contrast", "--session", str(folder), "--hits", str(hits), "--bounces", str(bj),
                 "--out", str(t2 / "c")]) == 0
    rep = json.loads((t2 / "c" / "contrast.json").read_text())
    assert rep["outcome_label"] == "MOCK" and (t2 / "c" / "contrast.md").exists()


def test_no_drive_rows_exit_3(tmp_path):
    m = mock.make(8, 5, 1)
    for r in m["rows"]:
        r["event"] = "shadow"
    folder, hits, _ = _session(tmp_path, m)
    assert main(["label", "--session", str(folder), "--hits", str(hits), "--out", str(tmp_path / "o")]) == 3


def test_a_target_off_the_wall_is_refused():
    with pytest.raises(oc.OutcomeError):
        oc.target_from({"target": {"from_forehand_wall_m": 0.8, "height_m": 9.0}})
    assert oc.target_from({}).source.endswith("ASSUMED")
