"""The court test on synthetic sessions with a known truth (MOCK). Owner: aryan.

Metric A and B, the calibration scales, NOT RUN, labels, the contract file and the guards. Hand marks are simulated
(the truth plus a small click error), never a person's."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import yaml

from bounce import court, synth
from bounce import courttest as ct
from bounce import floor as fl
from bounce.__main__ import floor_map as bounce_floor_map
from bounce.__main__ import run as bounce_run
from bounce.fit import BALL_R_M

cv2 = pytest.importorskip("cv2")
CONTRACT_KEYS = {"schema", "session", "made_by", "report_only", "created_utc", "label", "n_visible", "n_found",
                 "n_scored", "image_scale", "map_scale", "coverage_before", "coverage_after", "bars", "verdict", "note"}
NAME = "2026-12-20-courttest"
HELD = ("t_point", "box_left_front", "box_right_corner")


def _session(root, *, mock=True, n_frames=None, t_wall=None, seed=1):
    """A rendered session on disk (bounce's synth, as bounce/tests/test_cli.py makes one) and its bounces.json."""
    sc = synth.make_scene(seed, 60.0)
    folder = root / "data" / "raw" / "sessions" / NAME
    (folder / "phone").mkdir(parents=True)
    tmp = folder / "phone" / "clip.avi"
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"FFV1"), 60.0, (synth.W_PX, synth.H_PX), isColor=False)
    if not out.isOpened():
        pytest.skip("this OpenCV can't write FFV1")
    for f in sc.frames[:n_frames]:
        out.write(f)
    out.release()
    os.replace(tmp, folder / "phone" / "IMG_0001.MOV")
    (folder / "session.yaml").write_text(
        f"hand: right\nmock: {'true' if mock else 'false'}\nphone:\n  spot: A\n  from_front_wall_m: {sc.cam.C[2]:.2f}\n"
        f"  from_forehand_wall_m: {6.4 - float(sc.cam.C[0]):.2f}\n  height_m: {sc.cam.C[1]:.2f}\n"
        "target:\n  from_forehand_wall_m: 0.8\n  height_m: 1.78\n", encoding="utf-8")
    block = {**sc.clicks, "source": "hand-clicked", "clicked_by": "aryan"}
    (folder / "pilot_eye.yaml").write_text(yaml.safe_dump({"floor_px": {"A": block}}), encoding="utf-8")
    import pandas as pd
    hits = root / "hits.parquet"
    tw = sc.t_wall_heard - float(sc.clock.t[0]) if t_wall is None else t_wall
    pd.DataFrame([{"hit_id": "h1", "clip": "IMG_0001.MOV", "t_wall_s": tw}]).to_parquet(hits)
    rep = bounce_run(folder, root / "bounce", hits_path=hits, sound=False)
    return sc, folder, root / "bounce" / "bounces.json", rep


def _marks(sc, hits, held=None, **kw):
    base = {"schema": ct.MARKS_SCHEMA, "report_only": True, "source": "hand-clicked", "clicked_by": "aryan",
            "date": "2026-12-20T10:00:00+00:00", "session": NAME, "spot": "A", "clip": "IMG_0001.MOV",
            "image_size": [synth.W_PX, synth.H_PX], "hits": hits, "held_out": held or {}}
    base.update(kw)
    return base


def _write(path, marks):
    path.write_text(yaml.safe_dump(marks, sort_keys=False), encoding="utf-8")
    return path


def _true_px(cam, X, noise=0.0, rng=None):
    uv = cam.project(np.asarray([X], float))[0]
    if noise:
        uv = uv + rng.normal(0.0, noise, 2)
    return {"u": round(float(uv[0]), 2), "v": round(float(uv[1]), 2)}


@pytest.fixture(scope="module")
def mock_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("courttest")
    sc, folder, bj, rep = _session(root)
    assert rep["bounces"][0]["found"], "the synthetic bounce must be found for these tests"
    return sc, folder, bj, rep, root


def test_scale_rule_is_calibrated_widens_and_never_narrows():
    rng = np.random.default_rng(0)
    z = rng.normal(0.0, 1.0, 4000)
    assert 0.97 <= ct.scale(np.abs(z)) <= 1.05
    assert 2.85 <= ct.scale(np.abs(3 * z)) <= 3.15
    assert ct.scale(np.abs(0.4 * z)) == 1.0 and ct.scale([]) == 1.0 and ct.scale([np.nan]) == 1.0
    assert ct.covered([2.0, -4.9], [1.0, 2.0]) and not ct.covered([2.6, 0.0], [1.0, 2.0])
    assert ct.covered([2.6, 0.0], [1.0, 2.0], factor=[1.1, 1.0])


def test_end_to_end_on_a_mock_session(mock_run):
    sc, folder, bj, rep, root = mock_run
    rng = np.random.default_rng(3)
    b = rep["bounces"][0]
    hand = _true_px(sc.cam, [sc.bounce_xz[0], BALL_R_M, sc.bounce_xz[1]], 0.3, rng)
    frame = int(np.argmin(np.abs(sc.clock.t - sc.t_bounce)))
    held = {n: {**_true_px(sc.cam, court.POINTS[n], 0.3, rng), "frame": 3} for n in HELD}
    mp = _write(root / "marks.yaml", _marks(sc, {"h1": {"status": "visible", "frame": frame, **hand}}, held))
    out = root / "ct1"
    assert ct.main(["--session", str(folder), "--bounces", str(bj), "--marks", str(mp), "--out", str(out)]) == 0
    full = json.loads((out / "courttest.json").read_text())
    cal = json.loads((out / "calibration.json").read_text())
    assert set(cal) == CONTRACT_KEYS | {"map_hash"}  # map_hash: optional, added 15 Dec (the session's own floor_px)
    eye = yaml.safe_load((folder / "pilot_eye.yaml").read_text())
    assert cal["map_hash"] == ct.map_hash(eye["floor_px"]["A"], "A") and cal["map_hash"]["of"] == "floor_px"
    assert cal["schema"] == "bounce-calibration-v1" and cal["made_by"] == "bounce.courttest" and cal["report_only"]
    assert cal["label"] == "MOCK" and cal["session"] == NAME and cal["bars"] == ct.BARS
    assert (cal["n_visible"], cal["n_found"], cal["n_scored"]) == (1, 1, 1)
    assert set(cal["image_scale"]) == {"along", "across"} and set(cal["map_scale"]) == {"along", "across"}
    assert all(v >= 1.0 for v in (*cal["image_scale"].values(), *cal["map_scale"].values()))
    assert cal["coverage_after"]["A"] >= cal["coverage_before"]["A"] and cal["verdict"]["A"] == "PASS"
    assert cal["verdict"]["B"] in ("PASS", "FAIL") and "at most 1 scored hits" in cal["note"]
    h = full["metric_a"]["hits"][0]
    # A is bounce's found point minus the hand point, both through the same map
    assert np.allclose(h["err_cm"], 100 * (np.array(b["court_xz"]) - np.array(h["hand_xz"])), atol=0.01)
    assert abs(h["hand_xz"][0] - sc.bounce_xz[0]) < 0.03 and abs(h["hand_xz"][1] - sc.bounce_xz[1]) < 0.08
    sd = np.sqrt(sum(np.array(b["parts_cm"][k]) ** 2 for k in ("fit", "time", "registration")))
    assert np.allclose(h["sd_cm"], sd, atol=0.01) and h["covered"] is True
    assert h["hand_shift_cm_per_cm_up"][1] > h["hand_shift_cm_per_cm_up"][0] > 0  # depth is the weak axis
    pts = full["metric_b"]["points"]
    assert [p["name"] for p in pts] == sorted(HELD) and full["metric_b"]["map_without_held_out"]["left_out"] == sorted(
        HELD)
    for p in pts:  # the painted point, through the map fitted without the held-out points
        assert abs(p["mapped_xz"][0] - p["true_xz"][0]) < 0.15 and abs(p["mapped_xz"][1] - p["true_xz"][1]) < 0.3
    md = (out / "courttest.md").read_text()
    assert "report only" in md and "MOCK" in md and "| h1 | visible | yes |" in md
    # never overwrites, checked before any work
    assert ct.main(["--session", str(folder), "--bounces", str(bj), "--marks", str(mp), "--out", str(out)]) == 2


def test_the_refit_path_is_bounces_own_map(mock_run):
    sc, folder, bj, rep, root = mock_run
    raw = yaml.safe_load((folder / "session.yaml").read_text())
    size = (synth.W_PX, synth.H_PX)
    own = bounce_floor_map(folder, raw, "A", size, floor_file=None, autocal=None, fov=None)
    mine = ct.map_without(folder, raw, "A", size, floor_file=None, autocal=None, fov=None, leave_out=set())
    assert fl.describe(own)["floor_homography_xz_to_px"] == fl.describe(mine)["floor_homography_xz_to_px"]
    assert ct.same_map(own, rep["floor_map"]) == "" and mine.label == own.label == fl.MEASURED_OK
    less = ct.map_without(folder, raw, "A", size, floor_file=None, autocal=None, fov=None, leave_out=set(HELD))
    assert less.n_floor_points == own.n_floor_points - len(HELD)


def _found_row(rep):
    b = rep["bounces"][0]
    return b, np.sqrt(sum(np.array(b["parts_cm"][k]) ** 2 for k in ("fit", "time", "registration"))) / 100.0


# Bounds: 3 sds of the median-based scale (about 0.07 at 300 points; 0.12 for 60 cameras of 3 correlated points).
@pytest.mark.parametrize("k, lo, hi", [(1.0, 1.0, 1.2), (3.0, 2.4, 3.6), (0.4, 1.0, 1.0)])
def test_metric_a_scale_through_the_floor_map(mock_run, k, lo, hi):
    """Hand points k times bounce's stated fit + time + registration sd away from its found point, clicked through
    the same map: the scale is about 1 when the sd is right, about k when the real error is k times it, never < 1."""
    sc, folder, bj, rep, root = mock_run
    raw = yaml.safe_load((folder / "session.yaml").read_text())
    fm = bounce_floor_map(folder, raw, "A", (synth.W_PX, synth.H_PX), floor_file=None, autocal=None, fov=None)
    b, sd = _found_row(rep)
    rng = np.random.default_rng(11)
    rows, hits = {}, {}
    for i in range(300):
        d = k * sd * rng.normal(0.0, 1.0, 2)
        X = [b["court_xz"][0] - d[0], BALL_R_M, b["court_xz"][1] - d[1]]
        rows[f"h{i}"] = {**b, "hit_id": f"h{i}"}
        hits[f"h{i}"] = {"status": "visible", "frame": b["frame"], **_true_px(fm.cam, X)}
    scores = ct.score_hits(rows, hits, fm.cam)
    sc_, before, after = ct.scales_and_cover([s for s in scores if s.scored])
    assert all(s.scored for s in scores)
    assert all(lo <= v <= hi for v in sc_.values()), sc_
    assert after >= before
    if k == 1.0:
        assert before >= 0.93  # a calibrated normal: 0.988 per axis at 2.5 sd
    if k == 3.0:
        assert before < 0.5 and after >= 0.93


@pytest.mark.parametrize("noise_px, lo, hi", [(0.0, 1.0, 1.35), (8.0, 1.5, 50.0)])
def test_metric_b_scale_when_the_maps_sd_is_right_and_when_clicks_are_worse(mock_run, noise_px, lo, hi):
    """The true camera drawn from the map's own stated spread (so its stated sd is right by construction): the map
    scale is about 1. Held-out clicks with 8 px of extra error: the scale goes above 1."""
    sc, folder, bj, rep, root = mock_run
    raw = yaml.safe_load((folder / "session.yaml").read_text())
    fm_b = ct.map_without(folder, raw, "A", (synth.W_PX, synth.H_PX), floor_file=None, autocal=None, fov=None,
                          leave_out=set(HELD))
    rng = np.random.default_rng(5)
    scores = []
    for truth in fm_b.samples(n=60, seed=7):
        held = {n: {**_true_px(truth, court.POINTS[n], noise_px, rng), "frame": 0} for n in HELD}
        scores += ct.score_held(fm_b.cam, fm_b, held)
    sc_, before, after = ct.scales_and_cover(scores)
    assert len(scores) == 3 * 60 and all(s.ratio is not None for s in scores)
    assert all(lo <= v <= hi for v in sc_.values()), sc_
    if noise_px == 0.0:
        assert before >= 0.9
    else:
        assert max(sc_.values()) > 1.5 and after >= before


def test_not_run_without_visible_marks_or_held_out_points(mock_run):
    sc, folder, bj, rep, root = mock_run
    mp = _write(root / "marks_none.yaml", _marks(sc, {"h1": {"status": "gathered_on_racket", "frame": None,
                                                              "u": None, "v": None}}))
    r = ct.run(folder, bj, root / "ct_none", marks_path=mp)
    cal = r["calibration"]
    assert cal["verdict"] == {"A": "NOT RUN", "B": "NOT RUN"} and cal["n_visible"] == 0
    assert cal["image_scale"] == {"across": 1.0, "along": 1.0} and cal["map_scale"] is None
    assert cal["coverage_before"] == {"A": None, "B": None} and "not run" in cal["note"]
    # nothing measured: no calibration.json (shotq refuses one), and the report says why
    assert not (root / "ct_none" / "calibration.json").exists() and not r["calibration_file"]["written"]
    assert "No calibration.json written" in (root / "ct_none" / "courttest.md").read_text()
    assert r["metric_a"]["claimed_where_marked_not_visible"] == ["h1"]  # bounce found one the person did not see


def test_a_fails_when_bounce_misses_the_visible_bounces_and_labels(tmp_path):
    """Fast: the wall time is outside a 4-frame video, so bounce finds nothing; the person marked it visible."""
    sc, folder, bj, rep = _session(tmp_path, mock=False, n_frames=4, t_wall=999.0)
    assert rep["label"] == "MEASURED" and not rep["bounces"][0]["found"]
    hand = _true_px(sc.cam, [sc.bounce_xz[0], BALL_R_M, sc.bounce_xz[1]])
    hits = {"h1": {"status": "visible", "frame": 2, **hand}}
    held = {"t_point": {**_true_px(sc.cam, court.POINTS["t_point"]), "frame": 1}}
    r = ct.run(folder, bj, tmp_path / "o1", marks_path=_write(tmp_path / "m1.yaml", _marks(sc, hits, held)))
    assert r["label"] == "MEASURED" and r["calibration"]["verdict"]["A"] == "FAIL"
    assert r["calibration"]["n_found"] == 0 and "found 0 of 1" in r["verdicts"]["A"]["why"]
    assert not (tmp_path / "o1" / "calibration.json").exists() and "found 0 of 1" in r["calibration_file"]["why_not"]
    for by, src in (("Claude (agent)", "hand-clicked"), ("aryan", "typed in")):
        m = _write(tmp_path / f"m_{len(by)}.yaml", _marks(sc, hits, clicked_by=by, source=src))
        r = ct.run(folder, bj, tmp_path / f"o_{len(by)}", marks_path=m)
        assert r["label"] == "PREDICTED", r["label_why"]
    m = _write(tmp_path / "m2.yaml", _marks(sc, hits))
    assert ct.run(folder, bj, tmp_path / "o3", marks_path=m, mock=True)["label"] == "MOCK"
    # bounce's map from a clicks file outside the session: PREDICTED, whoever marked
    ff = tmp_path / "clicks.yaml"
    ff.write_text(yaml.safe_dump({"floor_px": {"A": sc.clicks}}), encoding="utf-8")
    bounce_run(folder, tmp_path / "b2", hits_path=tmp_path / "hits.parquet", sound=False, floor_file=ff)
    r = ct.run(folder, tmp_path / "b2" / "bounces.json", tmp_path / "o4", marks_path=m, floor_file=ff)
    assert r["label"] == "PREDICTED" and r["calibration"]["label"] == "PREDICTED"


def _no_nan(text):
    def refuse(c):
        raise ValueError(f"not a JSON number: {c}")
    return json.loads(text, parse_constant=refuse)


def test_calibration_json_is_what_shotq_accepts(mock_run):
    """shotq's acceptance rules, checked here on its own (not through courttest's check): every contract key and no
    other, made_by, report_only true, scales JSON numbers >= 1.0 (map_scale may be null), verdicts PASS, FAIL or
    NOT RUN, n_scored > 0 and A run, session = session.yaml's session or the folder name."""
    sc, folder, bj, rep, root = mock_run
    rng = np.random.default_rng(11)
    hand = _true_px(sc.cam, [sc.bounce_xz[0], BALL_R_M, sc.bounce_xz[1]], 0.3, rng)
    frame = int(np.argmin(np.abs(sc.clock.t - sc.t_bounce)))
    for held, out in (({n: {**_true_px(sc.cam, court.POINTS[n], 0.3, rng), "frame": 3} for n in HELD}, "shotq_b"),
                      ({}, "shotq_no_b")):
        mp = _write(root / f"m_{out}.yaml", _marks(sc, {"h1": {"status": "visible", "frame": frame, **hand}}, held))
        ct.run(folder, bj, root / out, marks_path=mp)
        cal = _no_nan((root / out / "calibration.json").read_text())
        names = {folder.name, str(yaml.safe_load((folder / "session.yaml").read_text()).get("session") or "")}
        assert set(cal) == CONTRACT_KEYS | {"map_hash"} and cal["made_by"] == "bounce.courttest"
        assert cal["report_only"] is True
        assert cal["schema"] == "bounce-calibration-v1" and cal["session"] in names
        for key in ("image_scale", "map_scale"):
            if key == "map_scale" and cal[key] is None:
                continue
            assert set(cal[key]) == {"along", "across"}
            assert all(type(x) in (int, float) and x >= 1.0 for x in cal[key].values()), cal[key]
        assert (cal["map_scale"] is None) == (not held)
        assert all(v in ("PASS", "FAIL", "NOT RUN") for v in cal["verdict"].values()) and set(cal["verdict"]) == {
            "A", "B"}
        assert cal["n_scored"] > 0 and cal["verdict"]["A"] != "NOT RUN"
        assert all(type(cal[k]) is int for k in ("n_visible", "n_found", "n_scored"))
        assert type(cal["coverage_before"]["A"]) is float and type(cal["coverage_after"]["A"]) is float
        assert ct.calibration_problems(cal, names) == []
    # courttest's own check names each thing shotq refuses
    for change, word in (({"image_scale": {"along": 0.9, "across": 1.0}}, "image_scale"),
                         ({"map_scale": {"along": True, "across": 1.0}}, "map_scale"),
                         ({"verdict": {"A": "pass", "B": "PASS"}}, "verdict"),
                         ({"verdict": {"A": "NOT RUN", "B": "PASS"}}, "not run"), ({"n_scored": 0}, "scored"),
                         ({"made_by": "someone"}, "made_by"), ({"report_only": 1}, "report_only"),
                         ({"session": "other"}, "session"), ({"extra": 1}, "extra"),
                         ({"map_hash": {"of": "wall_px", "spot": "A", "sha256": "0" * 64}}, "map_hash"),
                         ({"map_hash": {"of": "floor_px", "spot": "A", "sha256": "xyz"}}, "map_hash")):
        assert any(word in q for q in ct.calibration_problems({**cal, **change}, names)), change
    assert any("missing" in q for q in ct.calibration_problems({k: cal[k] for k in cal if k != "note"}, names))
    assert ct.calibration_problems({k: cal[k] for k in cal if k != "map_hash"}, names) == []  # optional: may be absent


def test_map_hash_is_the_shared_test_vector_and_ignores_provenance():
    """map-hash-v1 (frontier-specs/wall-calibration-v1.md): the same vector mapclick.walltest and shotq check."""
    block = {"source": "hand-clicked", "clicked_by": "aryan", "frame": 3, "note": "x", "tin_left": [10, 300.5],
             "tin_right": [600.25, 300], "lines": {"short": [[1, 2], [3.5, 4.0004]]}}
    assert ct.map_hash(block, "a")["sha256"] == "272f3e7e62a62322d80b56f7ee7570113b24019eb3deaff1025b78335840a0e5"
    assert ct.map_hash(block, " a ")["spot"] == "A"
    assert ct.map_hash({**block, "clicked_by": "someone", "note": "y", "frame": 9}, "A") == ct.map_hash(block, "A")
    assert ct.map_hash({**block, "tin_left": [10.01, 300.5]}, "A") != ct.map_hash(block, "A")
    assert ct.map_hash(None, "A") is None


def test_no_map_hash_for_a_map_from_outside_the_session(tmp_path):
    sc, folder, bj, rep = _session(tmp_path, mock=False, n_frames=4, t_wall=999.0)
    ff = tmp_path / "clicks.yaml"
    ff.write_text(yaml.safe_dump({"floor_px": {"A": sc.clicks}}), encoding="utf-8")
    bounce_run(folder, tmp_path / "b2", hits_path=tmp_path / "hits.parquet", sound=False, floor_file=ff)
    m = _write(tmp_path / "m.yaml", _marks(sc, {"h1": {"status": "not_visible", "frame": None, "u": None, "v": None}}))
    r = ct.run(folder, tmp_path / "b2" / "bounces.json", tmp_path / "o", marks_path=m, floor_file=ff)
    assert r["map_hash"] is None and "not the session's own floor_px" in r["map_hash_why"]
    assert "map_hash" not in r["calibration"]


def test_guards_and_refusals(mock_run, capsys):
    sc, folder, bj, rep, root = mock_run
    mp = _write(root / "marks_g.yaml", _marks(sc, {"h1": {"status": "unclear", "frame": None, "u": None, "v": None}}))
    for out in (folder / "ct", root / "data" / "raw" / "x"):
        with pytest.raises(ValueError, match="session folder|raw"):
            ct.run(folder, bj, out, marks_path=mp)
    with pytest.raises(ValueError, match="trials"):
        ct.run(folder, bj, root / "o_t", marks_path=root / "data" / "processed" / "trials" / "m.yaml")
    used = root / "used"
    used.mkdir()
    (used / "calibration.json").write_text("{}")
    with pytest.raises(ValueError, match="never overwrites"):
        ct.run(folder, bj, used, marks_path=mp)
    assert sorted(p.name for p in used.iterdir()) == ["calibration.json"]
    assert ct.main(["--session", str(folder), "--bounces", str(bj), "--marks", str(root / "none.yaml"),
                    "--out", str(root / "o_none")]) == 2
    assert "--marks bounce" in capsys.readouterr().err
    with pytest.raises(ValueError, match="session"):
        ct.run(folder, bj, root / "o_s", marks_path=_write(root / "m_s.yaml", _marks(sc, {}, session="other")))
    with pytest.raises(ValueError, match="does not have"):
        ct.run(folder, bj, root / "o_h", marks_path=_write(root / "m_h.yaml", _marks(
            sc, {"h9": {"status": "visible", "frame": 1, "u": 5.0, "v": 5.0}})))
    with pytest.raises(ValueError, match="painted floor point"):
        ct.run(folder, bj, root / "o_p", marks_path=_write(root / "m_p.yaml", _marks(
            sc, {}, {"tin_left": {"u": 5.0, "v": 5.0}})))
    # a floor map that is not the one bounces.json was made with: nothing is scored
    with pytest.raises(ValueError, match="not the one bounces.json was made with"):
        ct.run(folder, bj, root / "o_f", marks_path=mp, fov=50.0)
    assert not any((root / n).exists() for n in ("o_s", "o_h", "o_p", "o_f"))
