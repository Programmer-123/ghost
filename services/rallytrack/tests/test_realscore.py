"""The real scorer (`validate --real` with marks files): the truth from clicks, B7's alignment, the bars' counts and
exit codes, and one MOCK session end to end (labelled MOCK, never counted). Owner: aryan."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from rallytrack import camera as cm
from rallytrack import core
from rallytrack import io as rio
from rallytrack import mockreal as mr
from rallytrack import realscore as rs
from rallytrack import run
from rallytrack.core import InputError
from rallytrack.sport import TENNIS

FPS = 240.0
DOC = Path(__file__).resolve().parents[3] / "docs" / "frontier" / "RALLYTRACK.md"
SURF = TENNIS.surface("hard")


def _planted(tb: float, f_lo: int, f_hi: int, noise: float = 0.0, seed: int = 0):
    """Pixel quadratics in time before and after tb that meet at tb: clicks on frames f_lo..f_hi."""
    a = np.array([960.0, 700.0])  # on the court for camera.design_camera
    b_in, b_out, c = np.array([300.0, 900.0]), np.array([280.0, -600.0]), np.array([0.0, 2500.0])
    rng = np.random.default_rng(seed)

    def curve(t, b):
        s = t - tb
        return a + b * s + c * s * s

    out = []
    for f in range(f_lo, f_hi + 1):
        t = f / FPS
        uv = curve(t, b_in if t < tb else b_out) + rng.normal(0, noise, 2) * (noise > 0)
        out.append((f, float(uv[0]), float(uv[1])))
    return out, (lambda t: curve(t, b_in))


def test_truth_finds_the_planted_turn_and_the_touch_down_before_it():
    times = np.arange(400) / FPS
    tb = 200.4 / FPS
    ball, inc = _planted(tb, 185, 215)
    tr = rs.truth_of(ball, times, None, SURF)
    lead = rs.touchdown_lead_s(SURF)
    assert lead * 1000 == pytest.approx(1.9286, abs=1e-3)  # e 0.75, tc 4.5 ms: e tc / (1 + e)
    assert tr["ok"] and tr["tx_video_s"] == pytest.approx(tb, abs=2e-5)
    assert tr["t_video"] == pytest.approx(tb - lead, abs=2e-5)
    assert np.allclose(tr["uv"], inc(tr["t_video"]), atol=1e-3)
    assert tr["n_before"] >= rs.EACH_SIDE and tr["n_after"] >= rs.EACH_SIDE and tr["gap_px"] < 1e-3


def test_truth_on_the_court_has_a_covariance():
    cam = cm.design_camera()
    times = np.arange(400) / FPS
    ball, _ = _planted(200.4 / FPS, 185, 215, noise=0.3, seed=1)
    tr = rs.truth_of(ball, times, cam, SURF, draws=60, seed=3)
    assert tr["ok"] and np.all(np.isfinite(tr["cov"])) and tr["t_sd_s"] > 0
    xy = cam.on_plane(np.asarray(tr["uv"])[None, :], TENNIS.radius_m)[0, :2]
    assert (tr["x"], tr["y"]) == (pytest.approx(xy[0]), pytest.approx(xy[1]))


@pytest.mark.parametrize("lo,hi,why", [(196, 215, "each side"), (199, 203, "need at least")])
def test_truth_refuses_too_few_clicks(lo, hi, why):
    ball, _ = _planted(200.4 / FPS, lo, hi)
    tr = rs.truth_of(ball, np.arange(400) / FPS, None, SURF)
    assert not tr["ok"] and why in tr["why"]


def test_truth_refuses_two_clicks_on_one_frame():
    ball, _ = _planted(200.4 / FPS, 185, 215)
    tr = rs.truth_of(ball + [ball[3]], np.arange(400) / FPS, None, SURF)
    assert not tr["ok"] and "two clicks" in tr["why"]


def test_sign_test_and_offset_fit():
    assert rs.sign_test_p(0, 0) == 1.0
    assert rs.sign_test_p(10, 0) == pytest.approx(2 * 0.5 ** 10)
    assert rs.sign_test_p(3, 7) == rs.sign_test_p(7, 3)
    rng = np.random.default_rng(5)
    t_g = np.sort(rng.uniform(0, 60, 25))
    t_sv = np.r_[t_g[2:22] + 12.5 + rng.normal(0, 0.01, 20), 3.0, 40.0]
    off, n = rs.fit_offset(t_g, t_sv)
    assert off == pytest.approx(-12.5, abs=0.02) and n >= 18
    pairs = rs.pair_shots(t_g, t_sv, off)
    assert len(pairs) == 20 and all(pairs[i] == i - 2 for i in pairs)
    assert rs.fit_offset(np.array([]), t_sv) == (None, 0)


def _rec(k: int, row: dict, truth: str, ghost: str | None) -> dict:
    return {"id": f"b{k}", "seen": True, "truth_ok": True, "near_line": True, "mark_call": truth, "row": row,
            "err": 0.01 if ghost else None, "call_point": ghost, "t_truth": float(row["t_hit_s"]) + 0.5}


def test_b7_reading_aligns_one_clip_and_counts_no_call_as_wrong():
    rows = [{"t_hit_s": 1.0 + 2 * k} for k in range(8)]
    sv = [{"t_shot_s": float(r["t_hit_s"]) + 12.5, "sv_call": c} for r, c in
          zip(rows, ["in", "in", "out", "in", "unknown", "in", "in", "out"])]
    recs = [_rec(0, rows[0], "in", "in"), _rec(1, rows[1], "out", "in"), _rec(2, rows[2], "out", "out"),
            _rec(3, rows[3], "in", None), _rec(4, rows[4], "in", "in")]
    b7 = rs.b7_reading([recs], [rows], sv)
    o = b7["offsets"][0]
    assert o["fitted"] and o["offset_s"] == pytest.approx(-12.5) and o["matched"] == 8
    assert b7["n"] == 5
    # Ghost: wrong on b1 (in for out) and b3 (no call); SwingVision: wrong on b1 (in for out) and b4 (unknown)
    assert (b7["ghost_wrong"], b7["sv_wrong"], b7["only_ghost_wrong"], b7["only_sv_wrong"]) == (2, 2, 1, 1)
    assert b7["ghost_no_call"] == 1 and not b7["holds"]
    line = rs.b7_line(b7, {}, core.MOCK)
    assert line["status"] == core.NOT_RUN and "below its count" in line["value"]
    few = rs.b7_reading([recs], [rows[:3]], sv)
    assert rs.b7_line(few, {}, core.MOCK)["status"] == core.NOT_RUN and not few["offsets"][0]["fitted"]


def _rd(**kw) -> dict:
    rd = {"n_seen_truth": 50, "n_found": 48, "n_called": 120, "n_wrong": 2, "n_near_line_found": 70, "n_unsure": 10,
          "n_near_line_marks": 0, "n_reported_in_spans": 60, "n_false_in_spans": 1, "has_spans": True,
          "R1": 48 / 50, "R1f": 1 / 60, "R2a": 3.0, "R2b": 9.0, "R3": 0.93, "R4a": 2 / 120, "R4b": 10 / 70,
          "R5": 0.95}
    rd.update(kw)
    return rd


HOLD = {"intervals": {"D50": (1.0, 0.2, 2.0), "D90": (2.0, -0.5, 4.0)}, "n_clips": 6}


def test_bars_need_their_counts_and_exit_codes_follow_bars_md_7():
    lines = rs.bar_lines(_rd(), "REAL", HOLD)
    assert {ln["id"]: ln["status"] for ln in lines} == {k: core.PASS for k in
                                                       ("R1", "R1f", "R2a", "R2b", "R3", "R4a", "R4b", "R5", "R6")}
    assert rs.exit_code(lines, versus=False) == core.EXIT_PASS
    assert rs.exit_code(lines, versus=True) == core.EXIT_NOT_RUN  # B7 asked for and absent
    b7 = rs.b7_line(None, {}, "REAL", "no SwingVision file")
    assert rs.exit_code(lines + [b7], versus=True) == core.EXIT_NOT_RUN
    lines = rs.bar_lines(_rd(R2b=15.0), "REAL", None)
    st = {ln["id"]: ln["status"] for ln in lines}
    assert st["R2b"] == core.FAIL and st["R6"] == core.NOT_RUN and rs.exit_code(lines, False) == core.EXIT_FAIL
    lines = rs.bar_lines(_rd(n_seen_truth=39, n_found=39, has_spans=False), "REAL", HOLD)
    st = {ln["id"]: ln for ln in lines}
    assert st["R1"]["status"] == core.NOT_RUN and "needs 40" in st["R1"]["value"]
    assert st["R1f"]["status"] == core.NOT_RUN and "spans" in st["R1f"]["value"]
    assert st["R4a"]["status"] == core.PASS and rs.exit_code(lines, False) == core.EXIT_NOT_RUN


def test_real_bars_are_the_appendix_numbers():
    sec = DOC.read_text(encoding="utf-8").split("#### 6. The real bars")[1].split("#### 7.")[0]
    rows = {m.group(1): (m.group(2).strip(), m.group(3).strip())
            for m in re.finditer(r"^\| (R\w+|B7) \| .*? \| ([^|]+) \| ([^|]+) \|$", sec, re.M)}
    for rid, (kind, val) in rs.REAL_BARS.items():
        bar, needs = rows[rid]
        want = (("at least " if kind == "min" else "at most ")
                + (f"{val:.1f} cm" if kind == "max_cm" else f"{100 * val:.0f}%"))
        assert bar == want, rid
        assert needs.split()[0] == str(core.REAL_NEEDS[rid][1]), rid  # the count (core words it a little longer)
    assert rows["B7"][1] == f"{core.REAL_NEEDS['B7'][1]} {core.REAL_NEEDS['B7'][0]}"
    assert f"within {core.B5_MS:.1f} ms" in sec and "at least 6 frames each side, within 0.06 s" in sec
    assert rs.WINDOW_S == 0.06 and rs.EACH_SIDE == 6


def test_a_person_file_naming_a_machine_is_refused(tmp_path):
    p = tmp_path / "rally_marks.yaml"
    p.write_text('source: "suggested by the tracker"\nclicked_by: "aryan"\nclip: "a.mov"\nfps: 240\nbounces: []\n')
    with pytest.raises(InputError, match="machine"):
        rs.read_marks_file(p)
    p.write_text('source: "MOCK: planted"\nclicked_by: "MOCK"\nclip: "a.mov"\nfps: 240\nbounces: []\n')
    assert rs.read_marks_file(p)["mock"]


# ---- one MOCK session end to end ----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mock_session(tmp_path_factory):
    folder = tmp_path_factory.mktemp("realmock") / "session"
    return mr.make_session(folder, seed=0, size=(640, 360), seconds=2.5)


def test_mock_session_scores_as_mock_and_reads_back(mock_session, tmp_path):
    folder = mock_session["folder"]
    out = tmp_path / "real.json"
    code, pl = rs.real(str(folder), json_path=str(out), quiet=True, phases=(0, 1))
    assert code == core.EXIT_NOT_RUN and pl["label"] == core.MOCK and pl["mock"]
    back = json.loads(out.read_text())
    assert back["label"] == core.MOCK and back["exit_code"] == core.EXIT_NOT_RUN
    assert "exit_code_by_bars_md_7" in back
    ids = {ln["id"]: ln for ln in back["lines"]}
    for rid in ("R1", "R1f", "R2a", "R2b", "R3", "R4a", "R4b", "R5", "R6"):
        assert ids[rid]["status"] == core.NOT_RUN and "below its count" in ids[rid]["value"], rid
    assert {"RC", "RT", "RD", "RP1"} <= set(ids) and all(ln["label"] == core.MOCK for ln in back["lines"])
    rd = back["readings"]
    planted = mock_session["planted"]
    assert rd["n_marked_seen"] == len(planted) and rd["n_seen_truth"] == len(planted)
    assert rd["n_found"] == len(planted) and rd["R2a"] < 15.0
    recs = [b for c in back["clips"] for b in c["bounces"]]
    for b, p in zip(recs, planted):
        assert b["id"] == p["id"] and b["found"] and abs(b["dt_ms"]) < core.B5_MS
        assert math.hypot(b["x"] - p["x"], b["y"] - p["y"]) < 0.15  # the truth from MOCK clicks, near the plant


def test_phase_0_candidates_are_runs_own(mock_session):
    clip = mock_session["clip"]
    cam = cm.solve(rio.read_clicks(mock_session["folder"] / rio.CLICKS_FILE)).cam
    a = run.real_candidates(clip, cam, 60.0, 4)
    b = rs.phase_candidates(clip, cam, 60.0, 4, 0)
    assert np.array_equal(a[0], b[0])
    for k in a[1]:
        assert np.array_equal(a[1][k], b[1][k]), k
