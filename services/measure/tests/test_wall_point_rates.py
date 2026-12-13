"""measure.wall_point at a stock phone camera's 60 and 120 fps, the --why diagnosis, and autocal's wall map.

Everything here is synthetic and MOCK, drawn by test_wall_point.write_clip: the ball is integrated over a whole
frame's exposure (a stock camera's auto exposure indoors), so at 60 fps it is a streak several balls long. The
240 fps behaviour is pinned here too: every frame count the detector uses at 240 fps is the tuned constant.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from measure import wall_point
from measure.build import build_session, write_summary, write_table
from measure.fixes import travel_s, wall_map
from measure.frames import FrameClock
from measure.tests.test_wall_point import (FPS, NAME, SPOT_A, SPOT_B, Camera, Clip, _err, _geo, _heard, _stubs,
                                           _yaml, write_clip)
from measure.wall_point import (MAP_NOTE, Cand, Rates, _derive, link, measure_clip, plan_jobs, rates, read_windows,
                                wall_view, why)

cv2 = pytest.importorskip("cv2")

BAR_M = 0.05  # the 60 fps bar: within 5 cm of the true point
KNOWN_WHYS = ("no ball track at the wall", "too few frames either side of the turn", "ball track too noisy",
              "no turn in the ball's track near the wall sound", "two ball-like tracks",
              "found point off the front wall",
              "found point too uncertain", "turn more than")


# ---- the frame counts --------------------------------------------------------------------------------------

TUNED_240 = dict(window=20, search=12.0, fit=6.0, max_gap=3.0, min_side=3, max_miss=2, clear_turn=0.5,
                 max_offset=6.0, time_prior=1.0, bg_stride=2, max_len_balls=6.0, area_max=12.0)


def _counts(r: Rates) -> dict:
    return {k: getattr(r, k) for k in TUNED_240}


def test_at_240_fps_every_count_is_exactly_the_tuned_one():
    assert (wall_point.WINDOW_FRAMES, wall_point.SEARCH_FRAMES, wall_point.FIT_FRAMES, wall_point.MAX_GAP_FRAMES,
            wall_point.MIN_SIDE, wall_point.MAX_MISS, wall_point.CLEAR_TURN_FRAMES, wall_point.MAX_OFFSET_FRAMES,
            wall_point.TIME_PRIOR_FRAMES, wall_point.MAX_LEN_BALLS, wall_point.AREA_MAX) == (
        20, 12, 6, 3, 3, 2, 0.5, 6.0, 1.0, 6.0, 12.0)
    for fps in (240.0, 239.98, 240.02, None):  # GhostCapture's measured rate is 239.98 to 240.02
        r = rates(fps)
        assert r.ref and not r.streaks and _counts(r) == TUNED_240, fps
    # The times the counts are derived from give the same numbers at exactly 240 fps: no jump at the reference.
    assert _counts(_derive(240.0)) == TUNED_240 and not _derive(240.0).streaks


def test_the_low_rate_rules_switch_on_only_below_240_fps():
    """Rates.streaks (the long-streak rules, the bounded turn profile and the impact rule) is on under 237.6 fps
    only: above the reference the counts scale but the rules stay as tuned."""
    assert [rates(f).streaks for f in (60.0, 120.0, 200.0, 237.5)] == [True] * 4
    assert [rates(f).streaks for f in (237.7, 240.0, 242.3, 242.5, 480.0)] == [False] * 5
    assert not rates(480.0).ref and rates(480.0).window == 40  # scaled counts, tuned rules


def test_lower_rates_keep_the_times_and_enough_frames():
    for fps in (60.0, 59.94, 120.0, 119.88):
        r, dt = rates(fps), 1.0 / fps
        assert not r.ref and r.streaks
        assert r.min_side == 3  # the 8-number two-sided path needs 3 points a side at any rate
        assert r.max_miss == 1 and r.bg_stride == 1
        assert r.fit >= r.min_side + r.max_miss and r.fit * dt >= wall_point.FIT_FRAMES / FPS  # never shorter in time
        assert r.search >= r.max_offset + r.max_gap and r.window >= r.search + r.fit + 1
        # 1.5 frames (half an exposure plus read-out) plus the fixed 6.25 ms and 18.75 ms, to a tenth of a frame
        assert r.max_gap == pytest.approx(1.5 + 0.00625 * fps, abs=0.051)
        assert r.max_offset == pytest.approx(1.5 + 0.01875 * fps, abs=0.051)
        # a ball at the fastest image speed draws a streak of 45 m/s * 1/fps: the length and area limits allow it
        streak = 45.0 / fps / 0.040
        assert r.max_len_balls >= 1 + streak and r.area_max >= 1 + 4 / math.pi * streak
    assert rates(60.0).window == 10 and rates(60.0).max_len_balls == pytest.approx(19.75)


def test_below_240_fps_a_track_follows_the_ball_round_its_turn():
    """Candidates of a V: in at 30 px a frame, out at 20. At 60 fps the first point after the turn is 39 px from
    the straight-on guess, beyond its gate: the 240 fps linker ends the track there, the 60 fps one follows it."""
    def v(dt: float) -> list[list[Cand]]:
        pts = [(400 - 30 * k, 300 - 20 * k) for k in range(5)] + [(280 + 18 * k, 220 - 25 * k) for k in range(1, 6)]
        return [[Cand(k, k * dt, float(x), float(y), 50.0)] for k, (x, y) in enumerate(pts)]

    ball = 5.5
    (one,) = link(v(1 / 60), ball, 30.0 * ball / 0.04 / 60, rates(60.0))
    assert len(one) == 10
    assert link(v(1 / 240), ball, 30.0 * ball / 0.04 / 240, rates(240.0)) == []  # two halves of 5: no track


def test_below_50_fps_it_says_so_and_reads_nothing(tmp_path):
    geo = _geo()
    clock = FrameClock(t=np.arange(90) / 30.0, fps=30.0, source="test")

    def reader(*a, **k):
        raise AssertionError("a 30 fps clip is never read")

    wm, _ = wall_map({"wall_px": {"A": Camera.at(*SPOT_A).wall_px()}}, "A")
    jobs = plan_jobs([1.5], clock, geo)
    (f,), _ = measure_clip(tmp_path / "x.mov", clock, jobs, wall_view(wm, geo, {}), geo, reader=reader)
    assert not f.ok and f.why == "frame rate too low: 30 fps, the detector needs 50 or more"


# ---- the detector at 60 and 120 fps ------------------------------------------------------------------------------

def _drives(fps: float, k0: int, n: int):
    """n drives 0.5 s apart: different wall points, ball speeds and impact phases within a frame."""
    walls = [(5.6, 1.78, 0.0), (5.0, 2.2, 0.0), (5.9, 1.3, 0.0), (4.6, 2.6, 0.0), (5.3, 1.0, 0.0),
             (5.8, 2.0, 0.0), (4.9, 1.5, 0.0)]
    out = []
    for j in range(n):
        k = k0 + j
        out.append((walls[k % len(walls)], (0.11, 0.128, 0.145)[k % 3], (0.2 + 0.5 * j) * fps + 0.13 + 0.37 * k))
    return out


def _run(clip: Clip, geo, t_walls=None):
    wm, why_ = wall_map({"wall_px": {"A": clip.cam.wall_px()}}, "A")
    assert wm is not None, why_
    view = wall_view(wm, geo, {})
    heard = t_walls if t_walls is not None else [_heard(clip, geo, k) for k in range(len(clip.walls))]
    found, rep = measure_clip(clip.path, clip.frames, plan_jobs(heard, clip.frames, geo), view, geo)
    return found, rep


def _score(found, clip, geo):
    errs = []
    for k, f in enumerate(found):
        assert f.ok or any(f.why.startswith(w) for w in KNOWN_WHYS), f.why  # a failure always says why
        if f.ok:
            e = _err(f, clip, geo, k)
            assert e <= f.wall_unc_m, (k, e, f.wall_unc_m)  # its own uncertainty covers the error
            errs.append(e)
    return errs


@pytest.mark.parametrize("fps", [60.0, 120.0])
def test_a_stock_camera_clip_finds_nine_in_ten_within_5_cm(tmp_path, fps):
    """Two clips of 5 drives each: one quiet, one with sensor noise, 100 Hz light flicker with rolling bands, a
    player-sized body beside the ball's path and a racket swinging through the top of the wall."""
    geo = _geo()
    errs, hits = [], 0
    reps = []
    per_clip = 5 if fps == 60.0 else 3  # 120 fps draws twice the sub-frames: fewer drives keep the test quick
    for c, kw in enumerate([dict(noise=2.0), dict(noise=4.0, flicker=0.05, player=True, distractor=True)]):
        drives = _drives(fps, 5 * c, per_clip)
        n = int(math.ceil(drives[-1][2] + 0.15 * fps))
        clip = write_clip(tmp_path / f"c{c}.avi", fps=fps, n=n, drives=drives, seed=20 + c, **kw)
        found, rep = _run(clip, geo)
        reps.append(rep)
        errs += _score(found, clip, geo)
        hits += len(found)
    assert len(errs) >= 0.9 * hits, (len(errs), hits)
    assert max(errs) <= BAR_M, [round(100 * e, 1) for e in errs]
    assert reps[0]["clear_turns"] >= 3 and reps[0]["offset_basis"].startswith("median of")
    assert reps[0]["rates"].startswith(f"{fps:.1f} fps: window")


def test_at_60_fps_a_late_sound_still_finds_the_ball_and_a_far_one_says_why(tmp_path):
    geo = _geo()
    drives = _drives(60.0, 0, 3)
    clip = write_clip(tmp_path / "late.avi", fps=60.0, n=int(drives[-1][2] + 10), drives=drives, seed=31)
    heard = [_heard(clip, geo, k) for k in range(3)]
    found, rep = _run(clip, geo, [h + 0.020 for h in heard])  # the sound 20 ms (1.2 frames) behind the picture
    assert all(f.ok for f in found), [f.why for f in found]
    assert max(_score(found, clip, geo)) <= BAR_M and rep["offset_frames"] == pytest.approx(-1.7, abs=0.7)
    (far,), _ = _run(clip, geo, [heard[0] + 0.06])  # 3.6 frames off: not where the video's clear turn is
    assert not far.ok and far.why.startswith("turn more than 1.9 frames from the wall sound")


def test_at_60_fps_a_weak_turn_may_fail_but_says_why(tmp_path):
    """A drive straight at the camera's axis point: its image runs on along a line through the impact, so the
    video can't place the impact. Found or not, it never claims more than it knows; from spot A, where the path
    bends least, it must not claim a point at all."""
    results = []
    for seed, spot in ((40, SPOT_A), (41, SPOT_B)):
        g = _geo(spot)
        clip = write_clip(tmp_path / f"w{seed}.avi", fps=60.0, spot=spot, wall=(3.2, 1.7, 0.0), n=24,
                          impact_frame=12.3, seed=seed)
        wm, _ = wall_map({"wall_px": {"A": clip.cam.wall_px()}}, "A")
        (f,), _ = measure_clip(clip.path, clip.frames, plan_jobs([_heard(clip, g)], clip.frames, g),
                               wall_view(wm, g, {}), g)
        results.append(f)
        assert f.ok or any(f.why.startswith(w) for w in KNOWN_WHYS), f.why
        if f.ok:
            assert _err(f, clip, g) <= f.wall_unc_m
    assert not results[0].ok and results[0].why == "found point too uncertain", results[0].why


def test_at_60_fps_a_far_wall_point_from_spot_b_never_claims_too_little(tmp_path):
    """The review's case: spot B, wall (4.6, 2.9) m, 3 + 3 points round the turn. The turn's profile was cut short
    by the fit's three-a-side edge, not by the data, so it claimed a quarter frame and half the real error. Each
    hit now either fails, saying why, or its error is within its own wall_unc_m. Two more drives land across the
    wall (1.4 and 2.6 m from the left wall), far from the target."""
    geo, fps = _geo(SPOT_B), 60.0
    walls = [(4.6, 2.9, 0.0)] * 4 + [(1.4, 1.3, 0.0), (2.6, 1.0, 0.0)]
    drives = [(w, (0.11, 0.128, 0.16)[(950 + j) % 3], (0.25 + 0.5 * j) * fps + 0.17 + 0.31 * (950 + j))
              for j, w in enumerate(walls)]
    clip = write_clip(tmp_path / "b.avi", fps=fps, n=int(drives[-1][2] + 0.2 * fps), drives=drives, seed=950,
                      noise=3.0, spot=SPOT_B)
    found, _ = _run(clip, geo)
    assert len(_score(found, clip, geo)) >= 1  # _score: every error within its uncertainty, every failure says why


def _doubled(reader):
    """A reader whose every other frame repeats the one before: a camera at 30 fps in a 60 fps container."""
    def read(*a, **k):
        for w, fidx, grey in reader(*a, **k):
            grey = grey.copy()
            grey[1::2] = grey[0:grey.shape[0] - 1:2][: grey[1::2].shape[0]]
            yield w, fidx, grey
    return read


def test_a_hit_where_the_camera_dropped_its_rate_says_so(tmp_path):
    geo = _geo()
    drives = _drives(60.0, 0, 3)
    clip = write_clip(tmp_path / "d.avi", fps=60.0, n=int(drives[-1][2] + 10), drives=drives, seed=33)
    wm, _ = wall_map({"wall_px": {"A": clip.cam.wall_px()}}, "A")
    jobs = plan_jobs([_heard(clip, geo, k) for k in range(3)], clip.frames, geo)
    found, _ = measure_clip(clip.path, clip.frames, jobs, wall_view(wm, geo, {}), geo, reader=_doubled(read_windows))
    assert [f.why for f in found] == ["frame rate too low here: 30 fps around this hit, the detector needs 50 or "
                                      "more"] * 3
    slow = FrameClock(t=clip.frames.t * 2.0, fps=60.0, source="test")  # the time stamps say 30 fps here
    found, _ = measure_clip(clip.path, slow, plan_jobs([2 * _heard(clip, geo, 0)], slow, geo),
                            wall_view(wm, geo, {}), geo)
    assert found[0].why.startswith("frame rate too low here: 30 fps around this hit")


# ---- the build, autocal's wall map and --why --------------------------------------------------------------------

def _session(tmp_path: Path, extra: str = "", clicks: bool = True, sidecar: bool = True,
             fps: float = 60.0) -> tuple[Path, Clip]:
    """A session filmed at fps: with a GhostCapture-like sidecar, or as a stock camera clip without one."""
    folder = tmp_path / "data" / "raw" / "sessions" / NAME
    (folder / "phone").mkdir(parents=True)
    (folder / "session.yaml").write_text(_yaml(extra))
    clip = write_clip(folder / "phone" / "gc.avi", name_as="GC_20261203-101500_A1.mov", fps=fps,
                      n=int(0.31 * fps), impact_frame=0.152 * fps + 0.3, seed=7)
    if sidecar:
        us = np.round((clip.frames.t - clip.frames.t[0]) * 1e6).astype(int)
        side = {"schema": "ghostcapture-sidecar/1", "block": "A1",
                "clock": {"first_video_frame_utc_ms": 1_796_300_000_010.0,
                          "first_audio_sample_utc_ms": 1_796_300_000_000.0},
                "recording": {"duration_s": 0.31}, "frames": {"count": int(us.size), "frame_times_us": us.tolist()},
                "video": {"fps": fps}}
        (folder / "phone" / "GC_20261203-101500_A1.json").write_text(json.dumps(side))
    if clicks:
        (folder / "pilot_eye.yaml").write_text("wall_px:\n  A:\n" + "".join(f"    {k}: {v}\n"
                                                                             for k, v in clip.cam.wall_px().items()))
    return folder, clip


def _autocal(tmp_path: Path, clip: Clip, label: str = "PREDICTED", shift_px: float = 0.0) -> Path:
    """autocal.place's suggested.json as it writes one for a recording (labelled PREDICTED; the pixels here are
    the synthetic camera's wall pixels, the right ones moved shift_px to the right: a map error)."""
    d = tmp_path / "data" / "processed" / "frontier" / "autocal" / NAME / "A"
    d.mkdir(parents=True, exist_ok=True)
    wall = {k: {"px": [v[0] + (shift_px if k.endswith("_right") else 0.0), v[1]], "sd_px": [1.0, 1.0],
                "in_frame": True} for k, v in clip.cam.wall_px().items()}
    (d / "suggested.json").write_text(json.dumps({"report_only": True, "label": label, "found": True, "spot": "A",
                                                  "wall_px": {"A": {"source": f"autocal {label}", **wall}}}))
    return d / "suggested.json"


def _build(folder: Path, clip: Clip, **kw):
    geo = _geo()
    analyse, media = _stubs(clip, geo, clip.t_impact - 0.128 + travel_s(geo)[0])
    return build_session(folder, analyse_fn=analyse, media_fn=media, pose=False, **kw)


def test_the_build_at_60_fps_fills_the_wall_point(tmp_path):
    folder, clip = _session(tmp_path, "wall_points: auto\n")
    (r,), summary = _build(folder, clip)
    assert r["src_wall_point"] == "auto", r["flags"]
    assert math.hypot(r["wall_x_m"] - 0.8, r["wall_y_m"] - 1.78) <= min(BAR_M, r["wall_unc_m"])
    rep = summary["recordings"][0]["wall_points"]
    assert rep["fps"] == pytest.approx(60.0, abs=0.01) and rep["rates"].startswith("60.0 fps: window +-10 frames")
    assert "autocal" not in (r["flags"] or "") and "note" not in rep


def test_the_build_never_takes_a_wall_point_from_autocal(tmp_path):
    folder, clip = _session(tmp_path, "wall_points: auto\nwall_map: autocal\n", clicks=False)
    _autocal(tmp_path, clip)
    (r,), summary = _build(folder, clip)  # asked, with a PREDICTED suggestion and no clicks: still not run
    assert r["src_wall_point"] == "failed" and r["wall_x_m"] is None
    assert "wall point auto not run: no wall clicks for spot A" in r["flags"] and "autocal" not in r["flags"]
    rep = summary["recordings"][0]["wall_points"]
    assert rep["note"] == MAP_NOTE and "mapping" not in rep
    assert wall_point.summary_line(rep).endswith("(session.yaml wall_map not used)")

    (folder / "session.yaml").write_text(_yaml("wall_points: auto\nwall_map: guess\n"))
    (r,), summary = _build(folder, clip)  # any value switches nothing and never breaks the build
    assert r["src_wall_point"] == "failed" and summary["recordings"][0]["wall_points"]["note"] == MAP_NOTE


def _built(tmp_path: Path, folder: Path, clip: Clip) -> None:
    rows, summary = _build(folder, clip)
    processed = tmp_path / "data" / "processed" / "sessions" / NAME
    write_table(rows, processed / "hits.parquet")
    write_summary(summary, processed / "summary.json")


def test_autocal_s_map_in_the_eval_only_when_asked_predicted_and_never_over_clicks(tmp_path):
    folder, clip = _session(tmp_path, "wall_points: auto\n", clicks=False)
    _built(tmp_path, folder, clip)
    clock = dict(frame_clock_fn=lambda take: clip.frames, sheets=False)

    path = _autocal(tmp_path, clip, label="MOCK")  # solved from a simulated frame: refused
    res = wall_point.evaluate(str(folder), wall_map_override="autocal", **clock)
    assert "mapping" not in res["clips"][0] and "labelled MOCK, not PREDICTED" in res["clips"][0]["problem"]
    path.unlink()

    _autocal(tmp_path, clip, shift_px=6.0)  # a map 6 px off at the right-hand corner
    res = wall_point.evaluate(str(folder), wall_map_override="autocal", **clock)
    (c,), (h,) = res["clips"], res["hits"]
    assert c["autocal_map"] and c["mapping"].startswith("autocal PREDICTED court-line fit for spot A")
    assert h["found"] and res["wall_map"]["basis"].startswith("--wall-map (autocal: PREDICTED")
    assert "mapping" not in wall_point.evaluate(str(folder), **clock)["clips"][0]  # not asked: clicks only

    (folder / "pilot_eye.yaml").write_text("wall_px:\n  A:\n" + "".join(f"    {k}: {v}\n"
                                                                         for k, v in clip.cam.wall_px().items()))
    res2 = wall_point.evaluate(str(folder), wall_map_override="autocal", **clock)
    (c2,), (h2,) = res2["clips"], res2["hits"]
    assert not c2["autocal_map"] and c2["mapping"].startswith("pilot_eye.yaml wall_px A")  # clicks win
    assert h2["px"] == pytest.approx(h["px"], abs=1e-6)  # the same image point ...
    assert abs(h2["wall_x_m"] - h["wall_x_m"]) > 0.01  # ... put elsewhere by the map's error, not in wall_unc_m

    (folder / "pilot_eye.yaml").write_text("wall_px:\n  A:\n    tin_left: [100, 600]\n")  # clicks that can't map
    res3 = wall_point.evaluate(str(folder), wall_map_override="autocal", **clock)
    assert "mapping" not in res3["clips"][0] and "can't map the wall" in res3["clips"][0]["problem"]  # no fallback


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_why_names_the_reasons_for_a_stock_camera_session_and_writes_nothing(tmp_path, monkeypatch):
    """The 11 Dec situation: a stock camera at 60 fps, no sidecar, no wall clicks, wall_points left off, built."""
    import measure.build as mb

    folder, clip = _session(tmp_path, clicks=False, sidecar=False)
    monkeypatch.setattr(mb, "frame_clock", lambda c, s, i: clip.frames)  # ffprobe's container time stamps, here
    rows, summary = _build(folder, clip)
    processed = tmp_path / "data" / "processed" / "sessions" / NAME
    write_table(rows, processed / "hits.parquet")
    write_summary(summary, processed / "summary.json")
    before = _tree(tmp_path)

    res = why(str(folder), frame_clock_fn=lambda take: clip.frames)
    assert _tree(tmp_path) == before  # nothing written
    likely = res["likely"]
    assert likely[0].startswith("wall_points is off (off unless session.yaml says wall_points: auto)")
    assert likely[1].startswith("No wall map for spot A: no wall clicks for spot A in pilot_eye.yaml")
    (c,) = res["clips"]
    assert c["fps"] == pytest.approx(60.0) and not c["sidecar"] and c["irregular_gaps"] == 0
    assert c["rates"].startswith("60.0 fps: window +-10 frames")
    assert res["table"]["wall_flags"] == [("wall point not measured yet", 1)]
    assert res["detector"]["reasons"] == [("no wall mapping", 1)]

    _autocal(tmp_path, clip)
    res = why(str(folder), frame_clock_fn=lambda take: clip.frames, wall_map_override="autocal")
    assert res["spots"]["A"]["used"] == "autocal" and res["detector"]["reasons"] == [("found", 1)]
    text = wall_point.format_why(res)
    assert "wall_points: off" in text and "no GhostCapture sidecar" in text and "found: 1" in text
    assert "Nothing in the session, hits.parquet, summary.json or fixes.jsonl was changed." in text


def test_why_writes_its_report_only_with_out_and_never_over_a_file(tmp_path, capsys, monkeypatch):
    folder, clip = _session(tmp_path, "wall_points: auto\n")
    rows, summary = _build(folder, clip)
    processed = tmp_path / "data" / "processed" / "sessions" / NAME
    write_table(rows, processed / "hits.parquet")
    write_summary(summary, processed / "summary.json")
    monkeypatch.setattr(wall_point, "_default_clock", lambda take: clip.frames)
    assert wall_point.main(["--why", str(folder), "--no-detect"]) == 0
    assert not (processed / wall_point.WHY_DIR).exists()
    out = tmp_path / "why.json"
    assert wall_point.main(["--why", str(folder), "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["wall_points"]["mode"] == "auto" and res["detector"]["reasons"] == [["found", 1]]
    before = out.read_bytes()
    assert wall_point.main(["--why", str(folder), "--out", str(out)]) == 2  # never overwrites
    assert out.read_bytes() == before and "never overwrites" in capsys.readouterr().err
    assert wall_point.main(["--why", str(folder), "--out"]) == 0  # the default place, a new file
    assert wall_point.main(["--why", str(folder), "--out"]) == 0  # at once again: another new file, none lost
    made = sorted((processed / wall_point.WHY_DIR).glob("why-*.json"))
    assert len(made) == 2 and json.loads(made[0].read_text())["session"] == NAME
    capsys.readouterr()
    assert wall_point.main(["--why", str(folder), "--out", str(folder / "why.json")]) == 2  # never under data/raw
    assert "Why the wall points are" in capsys.readouterr().out  # printed before the refused write
    trials = tmp_path / "data" / "processed" / "trials" / NAME
    assert wall_point.main(["--why", str(trials)]) == 2
    assert "never read data/processed/trials" in capsys.readouterr().err
    assert wall_point.main(["--eval", str(folder), "--out", str(folder / "sheets")]) == 2  # sheets never under raw
    assert not (folder / "sheets").exists()

