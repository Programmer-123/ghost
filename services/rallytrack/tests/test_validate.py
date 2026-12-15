"""validate and the command line (SPEC 8, BARS.md 2, 3, 5 and 7). Owner: aryan.

The end to end run here is tiny: the tests' own session stands in for every world (make_sessions and analyse are
replaced by the package fixtures), so it checks the plumbing, the too-few gates, the exit codes and the JSON, not
any bar. No development or validate seed is generated here.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from rallytrack import __main__ as cli
from rallytrack import core
from rallytrack import io as rio
from rallytrack import run
from rallytrack import synth as sy
from rallytrack import validate as vd
from rallytrack.sport import TENNIS

DOC = rio.REPO / "docs" / "frontier" / "RALLYTRACK.md"
TINY = {"verdict": 2, "subset": 0, "mismatch": 1, "report": 1, "p3_sessions": 1}
BAR_IDS = ("B1", "B1f", "B2a", "B2b", "B3", "B4a", "B4b", "B5", "B6", "B6m", "G1", "G2")


@pytest.fixture
def stand_ins(monkeypatch, mock_session, analysed):
    monkeypatch.setattr(sy, "make_sessions", lambda w, seeds, names=None: [mock_session] * len(seeds))
    monkeypatch.setattr(run, "analyse", lambda *a, **k: analysed)
    monkeypatch.setattr(core, "G2_PER_GROUP", 1)


def test_a_tiny_end_to_end_run(stand_ins, tmp_path):
    out = tmp_path / "v.json"
    code, payload = vd.synthetic(0, str(out), sizes=TINY, quiet=True, family="test")
    assert code == core.EXIT_FAIL  # too few in-view bounces: those bars FAIL, never a pass
    ids = [ln["id"] for ln in payload["lines"]]
    for b in BAR_IDS:
        assert b in ids
    by = {ln["id"]: ln for ln in payload["lines"] if ln["status"] in (core.PASS, core.FAIL, core.NOT_RUN)}
    assert by["B1"]["status"] == core.FAIL and "too few" in by["B1"]["value"]
    for ln in payload["lines"]:  # D rows are section 2's arithmetic (PREDICTED), T rows timing, the rest MOCK
        assert ln["label"] == {"D": core.PREDICTED, "T": core.TIMING}.get(ln["id"], core.MOCK), ln
    halves = [ln for ln in payload["lines"] if ln["id"] == "HALF"]  # BARS.md 8: REPORT rows, no bar
    assert sorted(ln["what"].split(" (")[0] for ln in halves) == ["far half", "near half"]
    assert all(w in ln["value"] for ln in halves for w in ("B2a", "B2b", "B4b"))
    body = json.loads(out.read_text())
    assert body["report_only"] is True and body["label"] == core.MOCK and body["exit_code"] == code


def test_exit_codes(stand_ins, monkeypatch, tmp_path, capsys):
    assert cli.main(["run", "--mock", "--json", str(tmp_path / "m.json")]) == core.EXIT_PASS
    body = json.loads((tmp_path / "m.json").read_text())
    assert body["report_only"] is True and body["label"] == core.MOCK
    real_synthetic = vd.synthetic
    monkeypatch.setattr(vd, "synthetic", lambda k, j: real_synthetic(k, j, sizes=TINY, quiet=True, family="test"))
    assert cli.main(["validate", "--synthetic"]) == core.EXIT_FAIL
    assert cli.main(["validate", "--synthetic", "--session", "x"]) == core.EXIT_ERROR
    assert cli.main(["run"]) == core.EXIT_ERROR
    assert cli.main(["run", "--mock", "--json", str(rio.REPO / "data" / "raw" / "x.json")]) == core.EXIT_ERROR
    assert cli.main(["validate", "--real", "--session", str(rio.TRIALS)]) == core.EXIT_ERROR
    assert cli.main(["validate", "--real"]) == core.EXIT_NOT_RUN
    with pytest.raises(SystemExit) as e:
        cli.main(["validate"])
    assert e.value.code == 2
    assert "never opens data/processed/trials" in capsys.readouterr().err


def test_real_with_no_marks_is_not_run(tmp_path):
    code, payload = vd.real(None, quiet=True)
    assert code == core.EXIT_NOT_RUN
    assert [ln["id"] for ln in payload["lines"]] == list(vd.REAL_IDS)
    assert all(ln["status"] == core.NOT_RUN for ln in payload["lines"])
    assert payload["label"] == "no data (NOT RUN)"
    (tmp_path / "s").mkdir()
    code, payload = vd.real(str(tmp_path / "s"), versus="sv", quiet=True, json_path=str(tmp_path / "r.json"))
    assert code == core.EXIT_NOT_RUN and payload["lines"][-1]["id"] == "B7"
    assert "no rally_marks.yaml" in payload["lines"][0]["value"]
    assert json.loads((tmp_path / "r.json").read_text())["report_only"] is True


def test_removing_truth_changes_no_estimate(analysed, regenerated):
    # `regenerated` is the same session made again with its truth thrown away at once
    res = run.analyse(regenerated, TENNIS, TENNIS.surface("hard"))
    a = json.dumps(rio.jsonable(analysed["settings"]["all on"]["rows"]), sort_keys=True)
    b = json.dumps(rio.jsonable(res["settings"]["all on"]["rows"]), sort_keys=True)
    assert a == b


# ---- the registered file -------------------------------------------------------------------------------------------


def _doc() -> str:
    return DOC.read_text(encoding="utf-8")


def _bar_rows(text: str) -> dict[str, str]:
    sec = text.split("#### 2. The MOCK bars")[1].split("#### 3.")[0]
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"^\| (B\w+|G\d) \| .*? \| ([^|]+) \|$", sec, re.M)}


def _pct(s: str) -> float:
    return float(re.search(r"([0-9.]+)%", s).group(1)) / 100.0


def test_the_bar_constants_equal_the_registered_file():
    text = _doc()
    rows = _bar_rows(text)
    assert _pct(rows["B1"]) == core.B1_MIN and rows["B1"].startswith("at least")
    assert _pct(rows["B1f"]) == core.B1F_MAX and rows["B1f"].startswith("at most")
    assert rows["B2a"] == f"at most {core.B2A_MAX_CM:.1f} cm" and rows["B2b"] == f"at most {core.B2B_MAX_CM:.1f} cm"
    assert _pct(rows["B3"]) == core.B3_MIN and _pct(rows["B4a"]) == core.B4A_MAX and _pct(rows["B4b"]) == core.B4B_MAX
    assert _pct(rows["B5"]) == core.B5_MIN and f"within {core.B5_MS:.1f} ms" in text
    assert rows["B6m"] == f"at most +{core.B6M_MAX_CM:.1f} cm" and _pct(rows["G1"]) == core.G1_MIN
    assert "e' C^-1 e <= 4" in text and core.B3_CHI2 == 4.0
    assert f"at most {100 * core.G1_UNKNOWN_MAX:.0f}% of those hits" in text
    assert f"plus {100 * core.G2A_POINTS:.0f} points" in text and f"at least {core.G2B_RATIO} times" in text
    assert "(20 near, 20 middle, 20 far" in text and core.G2_PER_GROUP == 20
    assert (f"at least {core.MIN_IN_VIEW} in-view first bounces and at least {core.MIN_NEAR_LINE_FOUND} near-line"
            in text)
    assert f"at least {core.B4A_MIN_CALLED} called near-line" in text
    assert f"{core.BOOT_N} times, seed {core.BOOT_SEED}" in text
    assert f"differ by at most {core.MATCH_S:.3f} s" in text and f"within {core.NEAR_LINE_M:.2f} m" in text
    assert f"at most {core.MISS_CAP_M:.2f} m" in text and f"at least {core.EDGE_BALLS:.0f} ball widths" in text
    assert f"at least {core.SEEN_MIN_FRAMES} of the tracker's" in text and f"within {core.SEEN_WINDOW_S:.2f} s" in text
    assert f"at least {core.MIN_VERDICT_SESSIONS} sessions of {core.RALLIES_PER_SESSION} rallies" in text
    assert f"at least {core.MIN_MISMATCH_SESSIONS} sessions" in text
    assert f"at least {core.MIN_PIXEL_BOUNCES} bounces" in text
    assert vd.SIZES["verdict"] >= core.MIN_VERDICT_SESSIONS and vd.SIZES["mismatch"] >= core.MIN_MISMATCH_SESSIONS


def _world_rows(text: str) -> dict[str, tuple[str, str]]:
    sec = text.split("#### 5. The two worlds")[1].split("Draw rules.")[0]
    out = {}
    for m in re.finditer(r"^\| ([^|]+) \| ([^|]+) \| ([^|]+) \|$", sec, re.M):
        out[m.group(1).strip()] = (m.group(2).strip(), m.group(3).strip())
    return out


def _r(lo_hi, fmt="{:.1f}", unit=""):
    return f"{fmt.format(lo_hi[0])} to {fmt.format(lo_hi[1])}{unit}"


def test_both_worlds_equal_the_registered_file():
    rows = _world_rows(_doc())

    def cells(w):
        p = lambda x: f"{100 * x:.0f}%"  # noqa: E731
        return {
            "frame; render rate; frames the tracker sees":
                f"{w.size[0]} x {w.size[1]}; {w.render_fps:.0f} fps; every {w.seen_every}th, phase {w.seen_phase}",
            "exposure; rolling shutter, first row to last": f"{_r(w.exposure_ms)} ms; {_r(w.rolling_ms)} ms",
            "video minus audio offset, one draw per clip": f"{w.offset_ms[0]:.0f} to {w.offset_ms[1]:+.0f} ms",
            "camera height above the court": _r(w.cam_height_m, unit=" m"),
            "camera behind the near baseline": _r(w.cam_back_m, unit=" m"),
            "camera off the centre line": f"up to {w.cam_off_m:.1f} m",
            "click SD, one draw per session": _r(w.click_sd_px, unit=" px"),
            "ball over court; pixel noise SD (grey levels, ball channel)":
                f"{_r(w.contrast, '{:.0f}')}; {_r(w.noise_sd, '{:.0f}')}",
            "contrast times: through the net mesh; over a painted line": f"{w.mesh_factor}; {w.line_factor}",
            "common centroid shift per clip, SD each axis": f"{w.shift_sd_px:.2f} px",
            "clutter per frame (Poisson mean); other courts with a ball in play":
                f"{w.clutter_rate}; {w.other_balls[0]} to {w.other_balls[1]}",
            "ball in front of a player's image: not found": f"{p(w.lost_in_front)} of frames",
            "players (boxes)": f"{w.player_w_m} m wide, {w.player_h_m} m tall",
            "bounce: restitution; friction": f"{_r(w.restitution, '{:.2f}')}; {_r(w.friction, '{:.2f}')}",
            "bounce: contact time": _r(w.contact_ms, unit=" ms"),
            "landing targets within 0.10 m of a line": f"{p(w.near_line_share)} of shots",
            "onset timing SD: hits; bounces": f"{w.onset_sd_hit_ms} ms; {w.onset_sd_bounce_ms} ms",
            "hits heard: near end; far end": f"{p(w.heard_hit_near)}; {p(w.heard_hit_far)}",
            "bounces heard: within 12 m; at 30 m (line between)": f"{p(w.heard_bounce_12m)}; {p(w.heard_bounce_30m)}",
            "false onsets": f"{w.false_onsets_per_s} per second",
            "watch: contacts missed; swings with no ball": f"{p(w.watch_missed)}; {w.watch_swings_per_rally} per rally",
        }

    v, m = cells(sy.VERDICT), cells(sy.MISMATCH)
    for k in v:
        assert k in rows, k
        dv, dm = rows[k]
        assert v[k] in dv, (k, v[k], dv)
        if dm == "same":
            assert m[k] == v[k], k
        else:
            assert m[k] in dm, (k, m[k], dm)
    assert "CL = 0.6 S, at most 0.35; spin decay 6 s" in rows["lift (S = radius x spin / speed)"][0]
    assert (sy.VERDICT.lift_per_s, sy.VERDICT.lift_max, sy.VERDICT.spin_decay_s) == (0.6, 0.35, 6.0)
    assert (sy.MISMATCH.lift_per_s, sy.MISMATCH.lift_max, sy.MISMATCH.spin_decay_s) == (0.75, 0.45, 2.0)
    assert sy.VERDICT.cd == sy.MISMATCH.cd == (0.45, 0.57) and sy.MISMATCH.wind_mps == (0.0, 5.0)
    assert sy.VERDICT.temp_told_within_c == 3.0 and sy.MISMATCH.temp_told_within_c is None
    assert np.isclose(sy.MISMATCH.sound_wind_pull, 0.015) and sy.MISMATCH.watch_tie_extra_sd_ms == 5.0
