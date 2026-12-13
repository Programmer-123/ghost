"""The command line on a rendered session written to disk (MOCK): reads, labels, writes. Owner: aryan.

Labels: MOCK by the repo's rule, MEASURED only for a person's session clicks, PREDICTED otherwise. Writes only in
--out, never overwrites (checked before any work), never inside the session or a raw folder, symlinks included."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from bounce import io as bio
from bounce import synth
from bounce.__main__ import main, run

cv2 = pytest.importorskip("cv2")


def _session(tmp_path, mock=True, n_frames=None, t_wall=None):
    sc = synth.make_scene(1, 60.0)
    folder = tmp_path / "2026-12-20-bouncesynth"
    (folder / "phone").mkdir(parents=True)
    tmp = folder / "phone" / "clip.avi"
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"FFV1"), 60.0, (synth.W_PX, synth.H_PX), isColor=False)
    if not out.isOpened():
        pytest.skip("this OpenCV can't write FFV1")
    for f in sc.frames[:n_frames]:
        out.write(f)
    out.release()
    os.replace(tmp, folder / "phone" / "IMG_0001.MOV")
    phone_fh = 6.4 - float(sc.cam.C[0])
    (folder / "session.yaml").write_text(
        f"session: 2026-12-20-bouncesynth\nhand: right\nmock: {'true' if mock else 'false'}\nphone:\n  spot: A\n"
        f"  from_front_wall_m: {sc.cam.C[2]:.2f}\n  from_forehand_wall_m: {phone_fh:.2f}\n"
        f"  height_m: {sc.cam.C[1]:.2f}\n"
        "target:\n  from_forehand_wall_m: 0.8\n  height_m: 1.78\n", encoding="utf-8")
    import yaml
    (folder / "pilot_eye.yaml").write_text(yaml.safe_dump({"floor_px": {"A": sc.clicks}}), encoding="utf-8")
    import pandas as pd
    t0 = float(sc.clock.t[0])  # the file's clock starts at its first frame
    hits = tmp_path / "hits.parquet"
    tw = sc.t_wall_heard - t0 if t_wall is None else t_wall
    pd.DataFrame([{"hit_id": "synth-001", "clip": "IMG_0001.MOV", "t_wall_s": tw}]).to_parquet(hits)
    return sc, folder, hits


def test_cli_end_to_end_mock(tmp_path, capsys):
    sc, folder, hits = _session(tmp_path)
    out = tmp_path / "out"
    code = main(["--session", str(folder), "--hits", str(hits), "--out", str(out), "--no-sound", "--sheet"])
    assert code == 0, capsys.readouterr().err
    rep = json.loads((out / "bounces.json").read_text())
    assert rep["report_only"] is True and rep["label"] == "MOCK"
    b = rep["bounces"][0]
    assert b["found"] and b["label"] == "MOCK"
    assert abs(b["court_xz"][1] - sc.bounce_xz[1]) <= 0.15 and abs(b["court_xz"][0] - sc.bounce_xz[0]) <= 0.08
    assert abs(b["bounce_x_m"] - (6.4 - b["court_xz"][0])) < 1e-6  # from the forehand (right) wall
    assert rep["floor_map"]["label"] == "clicked floor map" and rep["floor_map"]["zone"]["zone_points"] == 25
    assert (out / "report.txt").is_file() and list(out.glob("bounce-sheet-*.jpg"))
    assert "MOCK" in capsys.readouterr().out
    # never overwrites
    assert main(["--session", str(folder), "--hits", str(hits), "--out", str(out), "--no-sound"]) == 2
    assert "never overwrites" in capsys.readouterr().err


def test_cli_refuses_to_write_inside_the_session_or_a_raw_folder(tmp_path):
    sc, folder, hits = _session(tmp_path)
    with pytest.raises(bio.BounceIOError, match="session folder"):
        run(folder, folder / "out", hits_path=hits, sound=False)
    with pytest.raises(bio.BounceIOError, match="raw"):
        bio.check_out(tmp_path / "data" / "raw" / "x")
    with pytest.raises(bio.BounceIOError, match="trials"):
        bio.check_read(tmp_path / "data" / "processed" / "trials" / "order.json")
    assert not (folder / "out").exists()


def test_cli_without_a_floor_map_says_what_to_do(tmp_path, capsys):
    sc, folder, hits = _session(tmp_path)
    (folder / "pilot_eye.yaml").unlink()
    assert main(["--session", str(folder), "--hits", str(hits), "--out", str(tmp_path / "o2"), "--no-sound"]) == 2
    assert "floor_px" in capsys.readouterr().err


def _label(folder, hits, out, *extra):
    assert main(["--session", str(folder), "--hits", str(hits), "--out", str(out), "--no-sound", *extra]) == 0
    rep = json.loads((out / "bounces.json").read_text())
    assert rep["report_only"] is True and all(b["label"] == rep["label"] for b in rep["bounces"])
    return rep


def test_cli_labels_measured_predicted_and_mock(tmp_path):
    """Fast: the wall time lies outside the 4-frame video, so nothing is measured; only the labelling runs."""
    import yaml

    sc, folder, hits = _session(tmp_path, mock=False, n_frames=4, t_wall=999.0)
    # a person's session clicks (4 or more floor points), a real session: MEASURED
    assert _label(folder, hits, tmp_path / "o1")["label"] == "MEASURED"
    # the same clicks from a file outside the session: PREDICTED
    ff = tmp_path / "clicks.yaml"
    ff.write_text(yaml.safe_dump({"floor_px": {"A": sc.clicks}}), encoding="utf-8")
    assert _label(folder, hits, tmp_path / "o2", "--floor-file", str(ff))["label"] == "PREDICTED"
    # an autocal camera: PREDICTED
    ac = tmp_path / "suggested.json"
    ac.write_text(json.dumps({"found": True, "camera": {"focal_px": float(sc.cam.f), "cx": sc.cam.cx, "cy": sc.cam.cy,
                                                        "yaw_deg": -10.0, "pitch_deg": -12.0, "roll_deg": 0.0},
                              "phone": {"from_front_wall_m": float(sc.cam.C[2]), "height_m": float(sc.cam.C[1]),
                                        "from_forehand_wall_m": 6.4 - float(sc.cam.C[0])}}), encoding="utf-8")
    assert _label(folder, hits, tmp_path / "o3", "--autocal", str(ac))["label"] == "PREDICTED"
    # a floor_px block that says a machine made it: PREDICTED, and its words are kept
    eye = folder / "pilot_eye.yaml"
    eye.write_text(yaml.safe_dump({"floor_px": {"A": {**sc.clicks, "source": "autocal suggestion",
                                                      "clicked_by": "agent"}}}), encoding="utf-8")
    rep = _label(folder, hits, tmp_path / "o4")
    assert rep["label"] == "PREDICTED" and rep["floor_map"]["provenance"]["clicked_by"] == "agent"
    eye.write_text(yaml.safe_dump({"floor_px": {"A": {**sc.clicks, "clicked_by": "aryan"}}}), encoding="utf-8")
    assert _label(folder, hits, tmp_path / "o5")["label"] == "MEASURED"
    # a build summary that says MOCK (beside the hit table), or holds a mock recording: MOCK
    (hits.parent / "summary.json").write_text(json.dumps({"label": "MOCK"}), encoding="utf-8")
    assert _label(folder, hits, tmp_path / "o6")["label"] == "MOCK"
    (hits.parent / "summary.json").write_text(json.dumps({"label": "MEASURED", "recordings": [{"mock": True}]}),
                                              encoding="utf-8")
    assert _label(folder, hits, tmp_path / "o7")["label"] == "MOCK"


def test_cli_refuses_a_used_out_before_any_work_and_a_symlink_into_raw(tmp_path, capsys):
    sc, folder, hits = _session(tmp_path, n_frames=4, t_wall=999.0)
    out = tmp_path / "used"
    out.mkdir()
    (out / "bounce-sheet-01.jpg").write_bytes(b"x")
    assert main(["--session", str(folder), "--hits", str(hits), "--out", str(out), "--no-sound"]) == 2
    err = capsys.readouterr().err
    assert "already holds bounce-sheet-01.jpg" in err and "never overwrites" in err
    assert sorted(q.name for q in out.iterdir()) == ["bounce-sheet-01.jpg"]
    raw = tmp_path / "data" / "raw" / "x"
    raw.mkdir(parents=True)
    link = tmp_path / "innocent"
    link.symlink_to(raw, target_is_directory=True)
    with pytest.raises(bio.BounceIOError, match="raw"):
        bio.check_out(link)
    assert main(["--session", str(folder), "--hits", str(hits), "--out", str(link / "o"), "--no-sound"]) == 2
    assert not any(raw.iterdir())
