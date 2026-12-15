"""Tests for python -m mapclick.walltest, and the MOCK end-to-end: marks, scorer, wall calibration, shotq. Owner: aryan.

Synthetic only: a drawn court seen by a known camera (mapclick.synth), a made-up hit table whose found wall points
are the hand point plus a known error, and wall marks saved through the page's own session. shotq is run as a
separate process (python -m shotq), never imported: mapclick and shotq stay apart.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from acoustic.geometry import load_geometry
from measure.fixes import _geometry, map_ball, wall_map
from measure.frames import FrameClock

from mapclick import io, synth
from mapclick import wallmarks as wm
from mapclick import walltest as wt
from mapclick.tests.conftest import NAME

SERVICES = Path(__file__).resolve().parents[2]
N_FRAMES = 16
WALL_NAMES = ("tin_left", "tin_right", "service_left", "service_right")
VECTOR = {"source": "hand-clicked", "clicked_by": "aryan", "frame": 3, "note": "x", "tin_left": [10, 300.5],
          "tin_right": [600.25, 300], "lines": {"short": [[1, 2], [3.5, 4.0004]]}}


def session_yaml(mock: bool, hitting_spot: bool = True) -> str:
    text = (f"session: {NAME}\nplayer: player1\nhand: right\n"
            "phone: {spot: A, from_front_wall_m: 9.5, from_forehand_wall_m: 3.0, height_m: 1.4}\n"
            "target: {from_forehand_wall_m: 0.8, height_m: 1.78}\n")
    if hitting_spot:
        text += "hitting_spot: {from_front_wall_m: 5.0, from_forehand_wall_m: 1.0}\n"
    return text + ("mock: true\n" if mock else "")


@dataclass
class Built:
    folder: Path
    hits: Path
    marks: Path
    rows: list[dict]
    errs: dict[str, np.ndarray]  # the known found-minus-hand error per auto hit, m (across, up)


def build(court, tmp: Path, *, mock: bool = True, noise: float = 0.6, n: int = 24, by: str = "aryan",
          block_extra: dict | None = None, seed: int = 0) -> Built:
    """A session whose n found wall points are each hand point plus an error of sd noise x wall_unc_m / 2.5 per axis,
    one hit where wall_point failed, and one the person could not see; all marked through WallMarkSession."""
    folder = court.folder
    (folder / "session.yaml").write_text(session_yaml(mock), encoding="utf-8")
    clicks = synth.true_clicks(court.cam)
    block = {"source": "hand-clicked", "clicked_by": "aryan", **{k: clicks[k] for k in WALL_NAMES},
             **(block_extra or {})}
    (folder / "pilot_eye.yaml").write_text(yaml.safe_dump({"wall_px": {"A": block}}), encoding="utf-8")
    synth.write_video(folder / "phone" / "long.avi", court.cam, N_FRAMES)
    eye = yaml.safe_load((folder / "pilot_eye.yaml").read_text())
    wmap, _ = wall_map(eye, "A")
    geo = _geometry(load_geometry(folder / "session.yaml"), "B01", "long.avi")
    rng = np.random.default_rng(seed)
    rows, pxs, errs = [], {}, {}
    for i in range(n + 2):
        hid = f"{NAME}-{i + 1:03d}"
        x_left, y = rng.uniform(1.0, 5.4), rng.uniform(1.0, 3.0)
        px = [float(v) for v in court.cam.project(np.array([[x_left, y, 0.0]]))[0]]
        hand = map_ball(wmap, px, geo)
        unc = float(rng.uniform(0.015, 0.05))
        err = rng.normal(0.0, noise * unc / 2.5, 2)
        row = {"hit_id": hid, "session": NAME, "player_id": "player1", "block": "B01", "hit_no": i + 1,
               "event": "drive", "clip": "long.avi", "cam_spot": "A", "t_contact_s": 0.1 * i,
               "t_wall_s": (2 + i % 12) / 30 + wm.LEAD_S, "wall_x_m": hand["wall_x_m"] + float(err[0]),
               "wall_y_m": hand["wall_y_m"] + float(err[1]), "wall_unc_m": unc, "src_wall_point": "auto",
               "flags": "MOCK" if mock else ""}
        if i == n:  # wall_point ran and found nothing
            row.update(wall_x_m=None, wall_y_m=None, wall_unc_m=None, src_wall_point="failed",
                       flags=row["flags"] + "; wall point: no streak near the wall time")
        else:
            errs[hid] = err
        rows.append(row)
        pxs[hid] = px
    hits = tmp / "built" / "hits.parquet"
    hits.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_parquet(hits)
    clock = FrameClock(t=np.arange(N_FRAMES) / 30.0, fps=30.0, source="test")
    found, left = wm.hits_from_table(rows, "long.avi", clock, N_FRAMES)
    ms = wm.WallMarkSession(io.Frames(folder / "phone" / "long.avi"), folder, "A", by, clip_name="long.avi",
                            hits=found, hits_from=str(hits), left_out=left, raw_root=court.raw_root,
                            processed_root=court.processed_root, replace=True)
    try:
        for h in found[:-1]:
            ms.mark(h.id, pxs[h.id], h.wall_frame)
        ms.set_status(found[-1].id, "not_visible")
        path = ms.save()["path"]
    finally:
        ms.frames.close()
    return Built(folder, hits, Path(path), rows, errs)


def _run(b: Built, out: Path, **kw) -> dict:
    return wt.run(b.folder, out, hits_path=b.hits, marks_path=b.marks, **kw)


# ---- the core ----------------------------------------------------------------------------------------------------

def test_the_pure_parts():
    assert wt.scale([]) == 1.0 and wt.scale([0.1, 0.2, 0.3]) == 1.0
    assert wt.scale([0.6745 * 2] * 5) == pytest.approx(2.0)
    assert wt.covered([2.5, -2.5], [1.0, 1.0]) and not wt.covered([2.6, 0.0], [1.0, 1.0])
    assert wt.covered([2.6, 0.0], [1.0, 1.0], factor=[1.1, 1.0])
    assert wt.verdict(0, 0, None)["verdict"] == "NOT RUN"
    assert wt.verdict(10, 6, 0.99)["verdict"] == "FAIL" and "found 6 of 10" in wt.verdict(10, 6, 0.99)["why"]
    assert wt.verdict(10, 8, None)["verdict"] == "NOT RUN"
    assert wt.verdict(10, 8, 0.85)["verdict"] == "FAIL" and wt.verdict(10, 7, 0.9)["verdict"] == "PASS"
    assert wt.BARS == {"A_coverage": 0.90, "A_found": 0.70} and wt.COVER_K == 2.5  # pre-registered 15 Dec


def test_map_hash_is_the_contracts_test_vector():
    no_lines = {k: v for k, v in VECTOR.items() if k != "lines"}
    assert wt.map_hash(no_lines, " a ") == {
        "of": "wall_px", "spot": "A", "sha256": "41d740165897d75861f0a496c27cd5879ef80bae36bd8f8e49d29aed82292a2c"}
    assert wt.map_hash(VECTOR, "A", "floor_px")["sha256"] == (
        "272f3e7e62a62322d80b56f7ee7570113b24019eb3deaff1025b78335840a0e5")
    assert wt.map_hash(None, "A") is None


# ---- runs on a drawn court ---------------------------------------------------------------------------------------

def test_a_wall_unc_that_covers_passes_with_scale_1(court, tmp_path):
    b = build(court, tmp_path, noise=0.6)
    rep = _run(b, tmp_path / "out")
    cal = rep["calibration"]
    assert rep["report_only"] is True and cal["label"] == "MOCK" and rep["verdict"]["verdict"] == "PASS"
    assert (cal["n_visible"], cal["n_found"], cal["n_scored"]) == (25, 24, 24)
    assert cal["image_scale"] == {"across": 1.0, "up": 1.0} and cal["coverage_before"]["A"] == 1.0
    hits = {h["hit_id"]: h for h in rep["metric_a"]["hits"]}
    scored = [h for h in hits.values() if h["scored"]]
    assert len(scored) == 24
    for h in scored:
        assert np.allclose(h["err_cm"], 100 * b.errs[h["hit_id"]], atol=0.02)  # the known error, back
    assert rep["metric_a"]["claimed_where_marked_not_visible"] == [b.rows[-1]["hit_id"]]
    assert wt.calibration_problems(cal, {NAME}) == []
    on_disk = json.loads((tmp_path / "out" / "wall-calibration.json").read_text())
    assert on_disk == json.loads(json.dumps(cal)) and set(on_disk) == set(wt.CAL_KEYS)
    md = (tmp_path / "out" / "walltest.md").read_text()
    assert "report only" in md and "map_hash" in md and "wall-calibration.json written" in md
    with pytest.raises(wt.WallTestError, match="never overwrites"):
        _run(b, tmp_path / "out")


def test_an_overconfident_wall_unc_fails_and_the_scale_says_by_how_much(court, tmp_path):
    b = build(court, tmp_path, noise=2.5, n=40, seed=3)
    cal = _run(b, tmp_path / "out")["calibration"]
    assert cal["verdict"] == {"A": "FAIL"} and cal["coverage_before"]["A"] < 0.9
    assert 1.7 < cal["image_scale"]["across"] < 3.5 and 1.7 < cal["image_scale"]["up"] < 3.5
    assert cal["coverage_after"]["A"] > cal["coverage_before"]["A"]


@pytest.mark.parametrize("mock, by, extra, label, words", [
    (False, "aryan", None, "MEASURED", "a person's wall marks"),
    (False, "Claude", None, "PREDICTED", "claude"),
    (False, "aryan", {"source": "autocal"}, "PREDICTED", "wall map is not a person's"),
    (False, "aryan", {"clicked_by": "agent"}, "PREDICTED", "wall map is not a person's"),
    (True, "aryan", None, "MOCK", "mock"),
])
def test_labels(court, tmp_path, mock, by, extra, label, words):
    b = build(court, tmp_path, mock=mock, by=by, block_extra=extra, n=6)
    rep = _run(b, tmp_path / "out")
    assert rep["label"] == label and rep["calibration"]["label"] == label and words in rep["label_why"].lower()
    assert _run(b, tmp_path / "out2", mock=True)["label"] == "MOCK"


def test_nothing_measured_writes_no_calibration(court, tmp_path):
    b = build(court, tmp_path, n=3)
    doc = yaml.safe_load(b.marks.read_text())
    for h in doc["hits"].values():
        h.update(status="unclear", frame=None, u=None, v=None)
    b.marks.write_text(yaml.safe_dump(doc), encoding="utf-8")
    rep = _run(b, tmp_path / "out")
    assert rep["verdict"]["verdict"] == "NOT RUN" and rep["calibration_file"]["written"] is False
    assert not (tmp_path / "out" / "wall-calibration.json").exists()
    assert "No wall-calibration.json written" in (tmp_path / "out" / "walltest.md").read_text()


def test_inputs_are_checked_in_plain_words(court, tmp_path):
    b = build(court, tmp_path, n=3)
    with pytest.raises(wt.WallTestError, match="never writes inside"):  # the session folder (here also under raw)
        _run(b, b.folder / "out")
    with pytest.raises(wt.WallTestError, match="raw folder"):
        _run(b, court.raw_root / "elsewhere")
    with pytest.raises(wt.WallTestError, match="no wall marks file"):
        wt.run(b.folder, tmp_path / "o1", hits_path=b.hits, marks_path=tmp_path / "none.yaml")
    doc = yaml.safe_load(b.marks.read_text())
    for i, (change, words) in enumerate((({"session": "another"}, "for session another"), ({"spot": "B"}, "spot B"),
                                         ({"schema": "mapclick-bounce-marks-v1"}, "not a mapclick wall marks file"),
                                         ({"clip": "other.mov"}, "no hits in clip"))):
        p = tmp_path / f"m{i}.yaml"
        p.write_text(yaml.safe_dump({**doc, **change}), encoding="utf-8")
        with pytest.raises(wt.WallTestError, match=words):
            wt.run(b.folder, tmp_path / f"o-{i}", hits_path=b.hits, marks_path=p)
    (b.folder / "session.yaml").write_text(session_yaml(True, hitting_spot=False), encoding="utf-8")
    with pytest.raises(wt.WallTestError, match="measure's geometry"):
        _run(b, tmp_path / "o2")
    (b.folder / "session.yaml").write_text(session_yaml(True), encoding="utf-8")
    (b.folder / "pilot_eye.yaml").write_text(yaml.safe_dump({"wall_px": {"B": {"tin_left": [1, 2]}}}),
                                             encoding="utf-8")
    with pytest.raises(wt.WallTestError, match="no wall map"):
        _run(b, tmp_path / "o3")
    assert wt.main(["--session", str(b.folder), "--hits", str(b.hits), "--marks", str(b.marks),
                    "--out", str(tmp_path / "o4")]) == 2


def test_calibration_problems_catch_a_broken_file():
    cal = {"schema": wt.CAL_SCHEMA, "session": NAME, "made_by": wt.MADE_BY, "report_only": True,
           "created_utc": "2026-12-15T10:00:00+00:00", "label": "MOCK", "n_visible": 3, "n_found": 3, "n_scored": 2,
           "cover_k": 2.5, "image_scale": {"across": 1.0, "up": 1.2}, "coverage_before": {"A": 0.5},
           "coverage_after": {"A": 1.0}, "bars": dict(wt.BARS), "verdict": {"A": "FAIL"}, "note": "x",
           "map_hash": wt.map_hash({"tin_left": [1, 2]}, "A")}
    assert wt.calibration_problems(cal, {NAME}) == []
    for change in ({"image_scale": {"across": 0.9, "up": 1.0}}, {"cover_k": 2}, {"n_scored": 4},
                   {"verdict": {"A": "NOT RUN"}}, {"bars": {"A_coverage": 0.8, "A_found": 0.7}},
                   {"map_hash": None}, {"session": "x"}, {"extra": 1}):
        assert wt.calibration_problems({**cal, **change}, {NAME}), change


# ---- the MOCK end-to-end: marks, scorer, calibration, shotq -------------------------------------------------------

def _py(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], cwd=SERVICES, capture_output=True, text=True, timeout=180)


def test_mock_end_to_end_marks_walltest_and_shotq(court, tmp_path):
    b = build(court, tmp_path, noise=2.5, n=30, seed=5)
    out = tmp_path / "walltest"
    done = _py("-m", "mapclick.walltest", "--session", str(b.folder), "--hits", str(b.hits), "--marks", str(b.marks),
               "--out", str(out))
    assert done.returncode == 0, done.stderr
    assert "report_only: true" in done.stdout and "MOCK" in done.stdout
    cal_path = out / "wall-calibration.json"
    cal = json.loads(cal_path.read_text())
    assert cal["label"] == "MOCK" and cal["schema"] == "wall-calibration-v1" and cal["map_hash"]["spot"] == "A"
    sc = cal["image_scale"]
    assert sc["across"] > 1.0 and sc["up"] > 1.0

    labels = tmp_path / "shotq"
    args = ["-m", "shotq", "label", "--session", str(b.folder), "--hits", str(b.hits), "--rule", "wall"]
    done = _py(*args, "--wall-calibration", str(cal_path), "--out", str(labels))
    assert done.returncode == 0, done.stderr
    rep = json.loads((labels / "labels.json").read_text())
    assert rep["report_only"] is True and rep["label"] == "MOCK" and {s["data_label"] for s in rep["shots"]} == {
        "MOCK"}
    used = rep["labels_how"]["wall_calibration"]
    assert used["image_scale"] == sc and used["map_hash"] == cal["map_hash"] and used["label"] == "MOCK"
    shots = [s for s in rep["shots"] if s["outcome"]["wall_x_m"] is not None]
    assert len(shots) == 31 and used["wall_points"] == {"widened": 31, "not_applied": 0, "other_spot": 0}
    for s in shots:
        rec = s["wall_unc_calibration"]
        stated = rec["stated_wall_unc_m"]
        want = [stated * sc["across"], stated * sc["up"]]
        assert rec["used_wall_unc_m"] == pytest.approx(want, abs=1e-5)  # labels.json rounds
        comps = {c["name"]: c["unc_m"] for c in s["components"]}
        assert comps["aim"] == pytest.approx(np.hypot(stated * sc["across"], 0.03), abs=1e-5)
        assert comps["height"] == pytest.approx(np.hypot(stated * sc["up"], 0.03), abs=1e-5)
        assert comps["aim"] >= np.hypot(stated, 0.03) - 1e-9  # never narrower

    eye = yaml.safe_load((b.folder / "pilot_eye.yaml").read_text())  # the wall map changes after the court test
    eye["wall_px"]["A"]["tin_left"] = [eye["wall_px"]["A"]["tin_left"][0] + 2.0, eye["wall_px"]["A"]["tin_left"][1]]
    (b.folder / "pilot_eye.yaml").write_text(yaml.safe_dump(eye), encoding="utf-8")
    done = _py(*args, "--wall-calibration", str(cal_path), "--out", str(tmp_path / "shotq2"))
    assert done.returncode == 2 and "wall calibration refused" in done.stderr
    assert "different wall_px spot A" in done.stderr and "rerun the court test" in done.stderr
    assert not (tmp_path / "shotq2" / "labels.json").exists()
