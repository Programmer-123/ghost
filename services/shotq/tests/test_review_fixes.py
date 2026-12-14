"""Regression tests for the independent review's findings (13 Dec), one or more per reproduced bug. Owner: aryan."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from shotq import contrast as ct
from shotq import io
from shotq import mock
from shotq import outcomes as oc
from shotq import reel as rl
from shotq import rule as ru
from shotq import validate as va
from shotq.__main__ import main

EYE = {"wall_px": {"A": {"tin_left": [100, 800], "tin_right": [1800, 800], "service_left": [110, 500],
                         "service_right": [1790, 500]}}}


def bounce_file(rows: list[dict], label: str, floor_source: str = "clicks", floor_label: str = "clicked floor map",
                provenance: dict | None = None, session: str = mock.SESSION, floor_map: bool = True) -> dict:
    """A bounces.json in the shape of bounce's fixed output (keys as in a real run4 file; numbers made up)."""
    prov = {"source": "frame 1200 of the clip", "clicked_by": "aryan"} if provenance is None else provenance
    hits = []
    for b in rows:
        h = dict(b, label=label, frame=None, parts_cm={"fit": [0.1, 0.4], "time": [0.0, 1.0], "map": [1.5, 19.0],
                                                       "time_band": [0.0, 0.0], "time_floor": [0.0, 1.0]},
                 kink_f=100.0, rms_px=0.5, n_before=5, n_after=7, speed_in_mps=7.7, speed_out_mps=5.7,
                 moves_per_frame_m=0.09, floor_sound="none heard", t_wall_made_s=None, court_xz=None,
                 time_basis="frame floor")
        hits.append(h)
    out = {"report_only": True, "label": label, "session": session,
           "what": "first floor bounce after the front wall, per hit: bounce_x_m from the forehand side wall, "
                   "bounce_y_m from the front wall, unc = 2.5 sd per axis (fit, bounce time, floor map)",
           "label_rule": "MOCK for a mock session; MEASURED only for a clicked floor map (clicked by a person)",
           "clips": {}, "counts": {}, "side_wall_first": "not handled", "bounces": hits, "sheets": []}
    if floor_map:
        out["floor_map"] = {"source": floor_source, "label": floor_label, "basis": "clicks", "n_floor_points": 6,
                            "rms_px": 1.0, "focal_px": 1480.0, "lens_court_xyz_m": [5.2, 1.6, 7.9],
                            "floor_homography_xz_to_px": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                            "image_size": [1920, 1080], "why_label": "", "provenance": prov,
                            "zone": {"zone_points": 25, "zone_points_in_view": 0}}
    return out


def _real_session(seed: int = 2, n: int = 20) -> dict:
    m = mock.make(seed, n, 2)
    m["session"] = {k: v for k, v in m["session"].items() if k != "mock"}
    m["rows"] = [dict(r, flags="speed from the found wall point") for r in m["rows"]]
    m["bounces"] = bounce_file(m["bounces"]["bounces"], "MEASURED")
    return m


def _write(tmp: Path, m: dict, eye: dict | None = None, name: str = "sess") -> tuple[Path, Path, Path]:
    folder = tmp / name
    (folder / "phone").mkdir(parents=True)
    (folder / "session.yaml").write_text(yaml.safe_dump(m["session"]), encoding="utf-8")
    if eye is not None:
        (folder / "pilot_eye.yaml").write_text(yaml.safe_dump(eye), encoding="utf-8")
    hits = tmp / f"{name}-hits.parquet"
    pd.DataFrame(m["rows"]).to_parquet(hits)
    bj = tmp / f"{name}-bounces.json"
    bj.write_text(json.dumps(m["bounces"]), encoding="utf-8")
    return folder, hits, bj


def _wall_labels(outs: list[ru.Outcome]) -> set:
    return {o.wall_label for o in outs if o.wall_x_m is not None}


# ---- MUST 1: a wall map that is not hand-clicked gave MEASURED ------------------------------------------------

def test_must1a_wall_points_are_predicted_by_default_even_with_a_wall_px_block(tmp_path):
    m = _real_session()
    folder, hits, _ = _write(tmp_path, m, EYE)
    out = tmp_path / "o"
    assert main(["label", "--session", str(folder), "--hits", str(hits), "--rule", "wall", "--out", str(out)]) == 0
    rep = json.loads((out / "labels.json").read_text())
    walled = [s for s in rep["shots"] if s["outcome"]["wall_x_m"] is not None]
    assert walled and {s["data_label"] for s in walled} == {"PREDICTED"} and rep["label"] == "PREDICTED"
    out2 = tmp_path / "o2"
    assert main(["label", "--session", str(folder), "--hits", str(hits), "--rule", "wall", "--wall-hand-clicked",
                 "--out", str(out2)]) == 0
    rep2 = json.loads((out2 / "labels.json").read_text())
    assert {s["data_label"] for s in rep2["shots"] if s["outcome"]["wall_x_m"] is not None} == {"MEASURED"}
    assert "cannot verify" in rep2["labels_how"]["wall_label_rule"]


@pytest.mark.parametrize("where,words", [("block", {"note": "code line fit of the tin, NOT hand clicks"}),
                                          ("block", {"clicked_by": "Claude agent"}),
                                          ("block", {"source": "autocal suggestion"}),
                                          ("top", {"source": "SCRATCH stand-in map"})])
def test_must1b_machine_words_in_wall_px_refuse_measured_even_when_the_user_says_hand_clicked(where, words):
    m = _real_session()
    eye = copy.deepcopy(EYE)
    if where == "block":
        eye["wall_px"]["A"].update(words)
    else:
        eye["wall_px"].update(words)
    outs, _, note = oc.build(m["session"], m["rows"], m["bounces"], eye, False, wall_hand_clicked=True)
    assert _wall_labels(outs) == {"PREDICTED"}
    assert note["wall_maps"]["A"]["usable_clicks"] is False and "not a person's clicks" in note["wall_maps"]["A"]["how"]


@pytest.mark.parametrize("header,expect", [
    ("# SCRATCH, cloud probe only: wall_px from a code line fit of the visible tin. NOT hand clicks.\n", "PREDICTED"),
    ("# clicked by aryan from frame 1200 of the first clip\n", "MEASURED"),
])
def test_must1b_a_comment_in_pilot_eye_yaml_naming_a_machine_refuses_measured(tmp_path, header, expect):
    """The reviewer's stand-in file says "NOT hand clicks" only in a YAML comment, which YAML drops."""
    m = _real_session()
    folder, hits, _ = _write(tmp_path, m, EYE)
    eye_file = folder / "pilot_eye.yaml"
    eye_file.write_text(header + eye_file.read_text(encoding="utf-8"), encoding="utf-8")
    out = tmp_path / "o"
    assert main(["label", "--session", str(folder), "--hits", str(hits), "--rule", "wall", "--wall-hand-clicked",
                 "--out", str(out)]) == 0
    rep = json.loads((out / "labels.json").read_text())
    assert {s["data_label"] for s in rep["shots"] if s["outcome"]["wall_x_m"] is not None} == {expect}
    assert (expect == "MEASURED") == rep["labels_how"]["wall_maps"]["A"]["usable_clicks"]


# ---- MUST 2: the session folder was never matched to the hit table; MOCK rows passed as real ----------------

def test_must2_a_hit_table_from_another_session_is_refused(tmp_path):
    m = _real_session()
    m["session"]["session"] = "2026-12-20-other"
    folder, hits, bj = _write(tmp_path, m, EYE)
    assert main(["label", "--session", str(folder), "--hits", str(hits), "--wall-hand-clicked",
                 "--out", str(tmp_path / "o")]) == 2
    assert not (tmp_path / "o").exists()


def test_must2_mock_flags_in_the_rows_or_a_mock_bounce_file_make_every_label_mock(tmp_path):
    m = _real_session()
    m["rows"] = [dict(r, flags="MOCK") for r in m["rows"]]
    folder, hits, bj = _write(tmp_path, m, EYE)
    out = tmp_path / "o"
    assert main(["label", "--session", str(folder), "--hits", str(hits), "--wall-hand-clicked",
                 "--out", str(out)]) == 0
    rep = json.loads((out / "labels.json").read_text())
    assert rep["mock"] is True and {s["data_label"] for s in rep["shots"]} == {"MOCK"}
    m2 = _real_session()
    m2["bounces"]["label"] = "MOCK"
    assert oc.is_mock(m2["session"], None, m2["rows"], m2["bounces"]) is True
    assert oc.is_mock(m2["session"], None, m2["rows"], None) is False


# ---- MUST 3: the bounce label is the worst of what bounces.json says -----------------------------------------

@pytest.mark.parametrize("change,expect", [
    ({}, "MEASURED"),
    ({"file_label": "PREDICTED"}, "PREDICTED"),
    ({"file_label": "MOCK"}, "MOCK"),
    ({"floor_source": "autocal"}, "PREDICTED"),
    ({"floor_label": "PREDICTED"}, "PREDICTED"),
    ({"provenance": {"source": "agent-read by eye from frame 1300 (PREDICTED)"}}, "PREDICTED"),
    ({"provenance": {"clicked_by": "autocal"}}, "PREDICTED"),
    ({"floor_map": False}, "PREDICTED"),
])
def test_must3_bounce_label_is_the_worst_of_hit_file_and_floor_map(change, expect):
    m = _real_session()
    rows = m["bounces"]["bounces"]
    bf = bounce_file(rows, change.get("file_label", "MEASURED"), change.get("floor_source", "clicks"),
                     change.get("floor_label", "clicked floor map"), change.get("provenance"),
                     floor_map=change.get("floor_map", True))
    for h in bf["bounces"]:
        h["label"] = "MEASURED"  # the per-hit label alone never wins
    outs, _, note = oc.build(m["session"], m["rows"], bf, EYE, False, wall_hand_clicked=True)
    assert {o.bounce_label for o in outs if o.bounce_x_m is not None} == {expect}
    assert note["bounce_unc_convention_ok"] is True


def test_must3_shotq_reads_the_fixed_bounce_shape_and_ignores_unknown_keys():
    m = _real_session()
    bf = bounce_file(m["bounces"]["bounces"], "PREDICTED",
                     provenance={"source": "agent-read by eye from frame 1300 (PREDICTED)"})
    bf["floor_map"]["clicked_by_extra"] = "x"
    for h in bf["bounces"]:
        h["new_key"] = {"anything": 1}
    outs, _, note = oc.build(m["session"], m["rows"], bf, {}, False)
    assert note["floor_map_label"] == "PREDICTED" and "provenance" in note["floor_map_why"]
    found = [o for o in outs if o.bounce_x_m is not None]
    assert found and all(o.bounce_label == "PREDICTED" for o in found)


# ---- MUST 4: "separates" by a within-block permutation test --------------------------------------------------

def test_must4_within_block_shuffles_keep_each_blocks_counts():
    rng = np.random.default_rng(0)
    g = rng.random(40) < 0.3
    codes = np.repeat([0, 1, 2, 3], 10)
    gp = ct.within_block_shuffles(g, codes, rng, 200)
    for b in range(4):
        assert (gp[:, codes == b].sum(axis=1) == g[codes == b].sum()).all()
    assert not (gp == g).all(axis=1).all()


def test_must4_a_difference_carried_only_by_blocks_never_separates():
    n = 60
    g = np.array([ru.GOOD] * 30 + [ru.BAD] * 30, object)
    v = np.random.default_rng(1).normal(0, 1, n) + 3.0 * (g == ru.GOOD)
    blocks = ["B1"] * 30 + ["B2"] * 30  # good shots all in B1: within blocks nothing can be shuffled
    assert ct.perm_p(v, g, np.array(blocks, object), np.random.default_rng(2), 500) == 1.0
    ci = ct.ContrastInput(g, blocks, np.arange(float(n)), np.full(n, np.nan), {"elbow_deg": v})
    row = ct.contrast(ci, n_boot=200, measures=("elbow_deg",), n_perm=300)["measures"][0]
    assert row["ci_excludes_0"] is True and row["verdict"] == ct.NO_CLEAR and row["p_perm"] == 1.0


def test_must4_permutation_p_is_small_for_a_real_difference_and_the_bootstrap_is_display_only():
    rng = np.random.default_rng(3)
    g = np.where(np.arange(100) % 4 == 0, ru.GOOD, ru.BAD).astype(object)  # good shots spread through the session
    v = rng.normal(0, 1, 100) + 1.5 * (g == ru.GOOD)
    blocks = [f"B{i // 25}" for i in range(100)]  # four blocks, each holding both groups
    p = ct.perm_p(v, g, np.array(blocks, object), np.random.default_rng(4), 999)
    assert math.isclose(p, 1 / 1000)
    rep = ct.contrast(ct.ContrastInput(g, blocks, np.arange(100.0), np.full(100, np.nan),
                                       {"elbow_deg": v}), n_boot=200, measures=("elbow_deg",), n_perm=400)
    row = rep["measures"][0]
    assert row["ci_note"].startswith("display only") and "permutation" in rep["test"]
    assert row["p_perm"] <= row["p_bar"] and row["verdict"] == ct.SEPARATES


def test_must4_small_family_wise_check_on_null_mock_sessions():
    """Fast version of validate C2b (20 sessions, fewer shuffles): the bar there is <= 0.05 on 200 sessions."""
    any_false = 0
    for s in range(20):
        labs, infos, _ = va.label_mock(mock.make(70_000 + s, 150, 5))
        rep = ct.contrast(ct.build_input(labs, infos), seed=s, n_boot=100, n_perm=400)
        any_false += any(r["verdict"] == ct.SEPARATES for r in rep["measures"])
    assert any_false <= 3


# ---- SHOULD 5 and 6: the wall map's error for a PREDICTED wall point; an uncertainty <= 0 -------------------

def test_should5_a_predicted_wall_point_uses_the_larger_map_error_and_its_own_rule_id():
    t = ru.Target(0.8, 1.78)
    base = dict(hit_id="h", wall_x_m=0.8, wall_y_m=1.78 + ru.HEIGHT_TOL_M - 0.06, wall_unc_m=0.02)
    good = ru.label_shot(ru.Outcome(**base, wall_label="MEASURED"), t, "wall")
    unsure = ru.label_shot(ru.Outcome(**base, wall_label="PREDICTED"), t, "wall")
    assert good.label == ru.GOOD and good.rule_id == ru.RULE_ID
    assert unsure.label == ru.UNCERTAIN and unsure.rule_id == ru.RULE_ID_PREDICTED_WALL
    assert math.isclose(unsure.components[0].unc_m, math.hypot(0.02, ru.WALL_MAP_UNC_PREDICTED_M))


@pytest.mark.parametrize("kw", [{"bounce_unc_x_m": -0.2}, {"bounce_unc_y_m": 0.0}, {"wall_unc_m": -0.01},
                                {"bounce_unc_x_m": float("nan")}])
def test_should6_an_uncertainty_that_is_not_positive_is_missing_never_certainty(kw):
    base = dict(hit_id="h", wall_x_m=0.8, wall_y_m=1.78, wall_unc_m=0.02, wall_label="MEASURED", bounce_x_m=0.85,
                bounce_y_m=7.0, bounce_unc_x_m=0.05, bounce_unc_y_m=0.1, bounce_label="MEASURED")
    base.update(kw)
    lb = ru.label_shot(ru.Outcome(**base), ru.Target(0.8, 1.78), "full")
    assert lb.label == ru.UNLABELLED and ("uncertainty" in lb.why or "wall_unc_m" in lb.why)


# ---- SHOULD 7: a session name with a path in it -----------------------------------------------------------

def test_should7_a_session_name_with_a_path_is_refused_before_anything_is_written(tmp_path):
    m = _real_session()
    m["session"]["session"] = "../../../../services/coach/shotq_probe"
    m["rows"] = [dict(r, session=m["session"]["session"]) for r in m["rows"]]
    folder, hits, _ = _write(tmp_path, m)
    assert main(["label", "--session", str(folder), "--hits", str(hits)]) == 2
    assert not (io.REPO / "services" / "coach" / "shotq_probe").exists()
    for bad in ("a/b", "..", "a\\b", ".hidden", ""):
        with pytest.raises(io.ShotqIOError):
            io.safe_name(bad)
    p = io.default_out("2026-12-11-data1-back", "label")
    assert io.DEFAULT_OUT in p.parents


# ---- SHOULD 8 and 9: the wall rule never draws a bounce; the caption shows the rule's u ----------------------

def test_should8_the_wall_rule_ignores_bounce_times_and_pixels(tmp_path):
    m = _real_session()
    for b in m["bounces"]["bounces"]:
        if b["found"]:
            b["px"] = [100.0, 200.0]
    folder, hits, bj = _write(tmp_path, m)
    from shotq import run as rn

    ctx = rn.load(folder, hits, bj, rule="wall")
    assert all(i.t_bounce_s is None and i.bounce_px is None for i in ctx.infos)
    assert ctx.note["bounce_times_used"] is False
    full = rn.load(folder, hits, bj)
    assert any(i.bounce_px is not None for i in full.infos)


def test_should9_caption_prints_the_uncertainty_the_rule_used():
    o = ru.Outcome("h", 0.8, 1.9, 0.02, "MEASURED")
    lb = ru.label_shot(o, ru.Target(0.8, 1.78), "wall")
    line = rl.caption(rl.Pick("best", 1, lb), o, ru.Target(0.8, 1.78), 1, (None, "PREDICTED"))[1]
    assert f"+/-{math.hypot(0.02, 0.03):.3f} m with map error" in line
    o2 = ru.Outcome("h", 0.8, 1.9, 0.02, "PREDICTED")
    lb2 = ru.label_shot(o2, ru.Target(0.8, 1.78, "default target: ASSUMED"), "wall")
    lines = rl.caption(rl.Pick("best", 1, lb2), o2, ru.Target(0.8, 1.78, "default target: ASSUMED"), 1,
                       (None, "PREDICTED"))
    assert f"+/-{math.hypot(0.02, 0.10):.3f}" in lines[1] and "ASSUMED target" in lines[1]
    assert "predicted-wall-map" in lines[3]


# ---- notes ------------------------------------------------------------------------------------------------

def test_note_validate_real_on_an_empty_table_exits_3_not_a_traceback(tmp_path):
    m = _real_session()
    folder, hits, _ = _write(tmp_path, m)
    empty = tmp_path / "empty.parquet"
    pd.DataFrame(m["rows"]).iloc[:0].to_parquet(empty)
    assert va.main(["--real", "--session", str(folder), "--hits", str(empty)]) == 3


def test_note_pace_is_predicted_when_the_speed_uses_the_taped_spot_or_assumes_the_target():
    m = _real_session()
    m["rows"] = [dict(r, flags="speed uses the taped hitting spot; launch angles use the taped hitting spot")
                 for r in m["rows"]]
    outs, infos, _ = oc.build(m["session"], m["rows"], m["bounces"], EYE, False, wall_hand_clicked=True)
    assert {i.pace_label for i in infos} == {"PREDICTED"}
    assert "MEASURED" in {o.wall_label for o in outs}  # the wall point alone would have allowed MEASURED
    m2 = _real_session()
    outs2, infos2, _ = oc.build(m2["session"], m2["rows"], m2["bounces"], EYE, False, wall_hand_clicked=True)
    assert {i.pace_label for o, i in zip(outs2, infos2) if o.wall_label == "MEASURED"} == {"MEASURED"}


def test_note_the_reel_reports_frames_the_decoder_did_not_give(tmp_path, monkeypatch):
    folder = tmp_path / "sess"
    (folder / "phone").mkdir(parents=True)
    fps = 60.0
    mock.write_clip(folder / "phone" / "MOCK.mp4", int(fps * 9), fps)
    m = mock.make(7, 8, 2, t0=0.8, spacing=1.0)
    (folder / "session.yaml").write_text(yaml.safe_dump(m["session"]), encoding="utf-8")
    pd.DataFrame(m["rows"]).to_parquet(tmp_path / "hits.parquet")
    (tmp_path / "bounces.json").write_text(json.dumps(m["bounces"]), encoding="utf-8")
    real_read = io.read_frames
    skipped: list[int] = []

    def lossy(clip, wanted, scale_to=None):
        for i, img, scale in real_read(clip, wanted, scale_to):
            if not skipped:  # the decoder loses the first wanted frame
                skipped.append(i)
                continue
            yield i, img, scale

    monkeypatch.setattr(io, "read_frames", lossy)
    out = tmp_path / "reel"
    assert main(["reel", "--session", str(folder), "--hits", str(tmp_path / "hits.parquet"),
                 "--bounces", str(tmp_path / "bounces.json"), "--out", str(out)]) == 0
    rep = json.loads((out / "reel.json").read_text())
    assert skipped and rep["frames_dropped_total"] >= 1
    assert sum(c.get("frames_dropped", 0) for c in rep["cuts"]) >= 1
