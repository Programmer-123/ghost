"""measure.wall_point: below 240 fps, turns the video can't pin are placed at the wall sound's moment, timed by the
clip's own clear turns (module doc, step 6). At 240 fps nothing changes: a frozen copy of the code before the rule
(main at 1bd9cde) measures the same clips to the same bit.

Everything here is synthetic and MOCK (the court of test_wall_point).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from measure.fixes import travel_s, wall_map
from measure.tests.test_wall_point import SPOT_B, Clip, _err, _geo, _heard, write_clip
from measure.tests.test_wall_point_rates import _drives
from measure.wall_point import (BALL_M, IMAGE_SPEED_MPS, MAX_UNC_M, MIN_CLEAR, MIN_FPS, MIN_TIMED, PLACE_SIDE,
                                PX_FLOOR, REF_FPS, TIMED_COVER, TURN_DEG_MIN, Cand, Found, HitJob, Reader, Turn,
                                WallPointError, WallView, _local_fps, _n, _roi, _store, _tiles, best_turn,
                                candidates, impact_unc_s, inflation, jacobian, link, map_ball, measure_clip, pinned,
                                place_at, plan_jobs, rates, read_windows, sound_timing, turn_deg, wall_view)

WEAK = (3.2, 1.7, 0.0)  # straight at spot A's axis point: the image path runs on through the impact


# ---- the code before the rule, frozen (main at 1bd9cde), for the 240 fps identity --------------------------------

def _impact_unc_s_1bd9cde(turn: Turn, dt: float, rt=None) -> float:
    rt = rt or rates(None)
    if not rt.streaks or not turn.clear or turn_deg(turn) < TURN_DEG_MIN:
        return dt
    return max(2.0 * turn.t_video_half, abs(turn.t0 - turn.t_video), 1.0 / REF_FPS)


def _to_metres_1bd9cde(turn: Turn, view: WallView, geo: Any, dt: float, rt=None) -> Found:
    m = map_ball(view.wm, turn.p0, geo)
    j = jacobian(view.wm.h, turn.p0)
    smax = float(np.linalg.svd(j, compute_uv=False)[0])
    px_err_m = smax * max(PX_FLOOR, turn.rms_px)
    motion_m = (max(float(np.linalg.norm(j @ turn.v_before)), float(np.linalg.norm(j @ turn.v_after)))
                * _impact_unc_s_1bd9cde(turn, dt, rt))
    unc = px_err_m + motion_m
    f = Found(ok=True, turn=turn, px_err_m=px_err_m, motion_m=motion_m, clear=turn.clear)
    if not m["on_wall"]:
        f.ok, f.why = False, "found point off the front wall"
        return f
    if not math.isfinite(unc) or unc > MAX_UNC_M:
        f.ok, f.why = False, "found point too uncertain"
        return f
    f.wall_x_m, f.wall_y_m, f.miss_m = m["wall_x_m"], m["wall_y_m"], m["miss_m"]
    f.wall_unc_m = round(unc, 4)
    f.point = m["point"]
    return f


def _measure_clip_1bd9cde(clip: Path, frames: Any, jobs: list[HitJob | None], view: WallView, geo: Any, *,
                          reader: Reader | None = None, keep_tiles: bool = False):
    dt = 1.0 / float(frames.fps)
    rt = rates(frames.fps)
    max_step = IMAGE_SPEED_MPS * view.ball_px / BALL_M * dt
    windows = [j.window for j in jobs if j is not None]
    idx = [k for k, j in enumerate(jobs) if j is not None]
    stage: dict[int, dict[str, Any]] = {}
    report: dict[str, Any] = {"ball_px": round(view.ball_px, 2), "ball_px_basis": view.ball_basis,
                              "noise_grey": [], "noisy_frames": 0, "rates": rt.text()}
    results: list[Found | None] = [None] * len(jobs)
    if float(frames.fps) < MIN_FPS:
        why = f"frame rate too low: {float(frames.fps):.0f} fps, the detector needs {MIN_FPS:.0f} or more"
        results = [None if j is None else Found(ok=False, why=why) for j in jobs]
        windows = []
    if windows:
        reader = reader or read_windows
        roi = mask = None
        try:
            for w, fidx, grey in reader(clip, windows, int(frames.t.size)):
                k = idx[w]
                job = jobs[k]
                assert job is not None
                if grey.shape[0] < 2 * rt.min_side + 1:
                    results[k] = Found(ok=False, why="frames unreadable")
                    continue
                local = _local_fps(frames.t[fidx], grey, rt)
                if local < MIN_FPS:
                    results[k] = Found(ok=False, why=f"frame rate too low here: {local:.0f} fps around this hit, "
                                                     f"the detector needs {MIN_FPS:.0f} or more")
                    continue
                if roi is None:
                    roi, mask = _roi(view, (grey.shape[2], grey.shape[1]))
                x0, y0, x1, y1 = roi
                crop = grey[:, y0:y1, x0:x1]
                cands, info = candidates(crop, frames.t[fidx], mask, view.ball_px, (x0, y0), rt)
                report["noise_grey"].append(info["noise_grey"])
                report["noisy_frames"] += info["noisy_frames"]
                tracks = link(cands, view.ball_px, max_step, rt)
                turn, why = best_turn(tracks, job.t_made_s, dt, rt.search, view.ball_px, rt=rt)
                stage[k] = {"tracks": tracks, "turn1": turn, "why1": why}
                if keep_tiles:
                    stage[k]["store"] = _store(fidx, grey, turn.p0 if turn is not None else view.target_px,
                                               job.made_frame, view.ball_px, rt)
        except WallPointError as exc:
            for k in idx:
                if results[k] is None and k not in stage:
                    results[k] = Found(ok=False, why=f"frames unreadable: {exc}")
    gaps = [(s["turn1"].t_video - jobs[k].t_made_s) / dt for k, s in stage.items()  # type: ignore[union-attr]
            if s["turn1"] is not None and s["turn1"].clear]
    offset, offset_basis = 0.0, f"none: {len(gaps)} clear turn(s), {MIN_CLEAR} needed"
    if len(gaps) >= MIN_CLEAR:
        med = float(np.median(gaps))
        mad = float(np.median(np.abs(np.array(gaps) - med)))
        if mad > 1.0:
            offset_basis = f"none: the clear turns disagree (spread {mad:.1f} frames)"
        elif abs(med) > rt.max_offset:
            offset_basis = f"none: the clear turns say {med:+.1f} frames, more than {_n(rt.max_offset)}"
        else:
            offset, offset_basis = med, f"median of {len(gaps)} clear turns"
    report.update(offset_frames=round(offset, 2), offset_ms=round(1000 * offset * dt, 2), offset_basis=offset_basis,
                  clear_turns=len(gaps), travel_ms=None)
    for k, s in stage.items():
        job = jobs[k]
        assert job is not None
        report["travel_ms"] = round(1000 * job.travel_s, 2)
        centre = job.t_made_s + offset * dt
        turn, why = best_turn(s["tracks"], centre, dt, rt.max_gap, view.ball_px,
                              prior_s=rt.time_prior * dt, prior_centre=centre, rt=rt)
        too_far = f"turn more than {_n(rt.max_gap)} frames from the wall sound"
        if turn is None and s["turn1"] is not None and s["turn1"].clear:
            why = too_far
        f = Found(ok=False, why=why) if turn is None else _to_metres_1bd9cde(turn, view, geo, dt, rt)
        far = [x for x in (turn, s["turn1"]) if x is not None and x.clear
               and abs(x.t_video - centre) > (rt.max_gap - 0.05) * dt]
        if far:
            f = Found(ok=False, why=too_far, turn=far[0])
        f.t_made_s, f.travel_ms, f.made_frame = job.t_made_s, round(1000 * job.travel_s, 2), job.made_frame
        t1 = s["turn1"]
        ref = turn or t1
        if ref is not None:
            f.impact_frame = frames.index_of(ref.t0)
            f.video_frame = frames.index_of(ref.t_video)
            f.clear = ref.clear
            if f.turn is None:
                f.turn = ref
        if f.point is not None:
            _, tr2 = travel_s(geo, f.point)
            f.travel_found_ms = round(1000 * tr2, 2)
            made2 = job.t_wall_s - tr2
        else:
            made2 = job.t_made_s
        if ref is not None and ref.clear:
            f.gap_frames = round((ref.t_video - made2) / dt, 2)
        if keep_tiles and "store" in s:
            f.tiles, f.tile_origin = _tiles(s["store"], f, view)
        results[k] = f
    return results, report


def _same(a: Any, b: Any, where: str) -> None:
    """Exactly equal, bit for bit: dataclasses field by field, arrays by value and dtype, floats by ==."""
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        assert type(a) is type(b), where
        for fl in dataclasses.fields(a):
            _same(getattr(a, fl.name), getattr(b, fl.name), f"{where}.{fl.name}")
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b), where
    elif isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), (where, list(a), list(b))
        for k in a:
            _same(a[k], b[k], f"{where}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{i}]")
    else:
        assert type(a) is type(b) and (a == b or (a != a and b != b)), (where, a, b)


def _view(clip: Clip, geo):
    wm, why_ = wall_map({"wall_px": {"A": clip.cam.wall_px()}}, "A")
    assert wm is not None, why_
    return wall_view(wm, geo, {})


def test_at_240_fps_every_hit_is_bit_identical_to_the_code_before_the_rule(tmp_path):
    """W1: five drives, a weak one straight at the camera's axis point and a sound that runs late on one hit, at
    240 fps from both spots, with contact-sheet tiles. Same found points, wall_unc_m, whys, every field and the
    same report: nothing about sound timing appears at 240 fps."""
    fps = 240.0
    for c, spot in enumerate((None, SPOT_B)):
        geo = _geo() if spot is None else _geo(spot)
        drives = _drives(fps, 2 * c, 5)
        weak_at = (0.2 + 0.5 * 5) * fps + 0.41
        drives = drives + [(WEAK, 0.128, weak_at)]
        kw = {} if spot is None else {"spot": spot}
        clip = write_clip(tmp_path / f"r{c}.avi", fps=fps, n=int(math.ceil(weak_at + 0.15 * fps)), drives=drives,
                          seed=70 + c, noise=2.0, **kw)
        view = _view(clip, geo)
        heard = [_heard(clip, geo, k) for k in range(len(drives))]
        heard[2] += 0.006  # 1.4 frames late
        jobs = plan_jobs(heard, clip.frames, geo)
        new, rep_new = measure_clip(clip.path, clip.frames, jobs, view, geo, keep_tiles=True)
        old, rep_old = _measure_clip_1bd9cde(clip.path, clip.frames, jobs, view, geo, keep_tiles=True)
        _same(new, old, f"clip {c}")
        _same(rep_new, rep_old, f"report {c}")
        assert "sound_timing" not in rep_new and not any(f.timed for f in new if f is not None)
        assert sum(f.ok for f in new if f is not None) >= 4  # the clips do find balls: the comparison has substance


# ---- the parts --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("m, lam", [(3, 3.0), (4, 2.31), (5, 1.96), (6, 1.73), (8, 1.47), (11, 1.25), (19, 1.0),
                                    (40, 1.0)])
def test_inflation_covers_a_new_laplace_error_with_95_percent(m, lam):
    assert inflation(m) == pytest.approx(lam, abs=0.01)
    raw = inflation(m)
    if raw > 1.0:  # it solves m! Gamma(lambda + 1) / Gamma(m + lambda + 1) = 1 - TIMED_COVER
        lhs = math.lgamma(m + 1) + math.lgamma(raw + 1) - math.lgamma(m + raw + 1)
        assert lhs == pytest.approx(math.log(1 - TIMED_COVER), abs=1e-6)
    assert inflation(0) == math.inf


def test_inflation_covers_95_percent_of_new_laplace_errors_by_simulation():
    rng = np.random.default_rng(5)
    for m in (5, 8, 11):
        e = np.abs(rng.laplace(size=(40000, m + 1)))
        cover = float(np.mean(e[:, m] <= inflation(m) * e[:, :m].max(axis=1)))
        assert cover == pytest.approx(TIMED_COVER, abs=0.01), (m, cover)


def _timing(gaps, ref=None, halfs=None, fps=60.0, offset=True):
    ref = [True] * len(gaps) if ref is None else ref
    halfs = [0.0] * len(gaps) if halfs is None else halfs
    return sound_timing(list(gaps), list(ref), list(halfs), 1.0 / fps, offset)


def test_sound_timing_off_without_an_offset_or_with_too_few_reference_turns():
    t = _timing([0.1, 0.2, 0.0, 0.1, 0.2, 0.1], offset=False)
    assert not t.placed and not t.on and t.err_s == pytest.approx(1 / 60) and t.text.startswith("off: no video")
    t = _timing([0.1, 0.2, 0.0, 0.1, 0.2, 0.1], ref=[True, True, True, True, False, False])
    assert t.placed and not t.on and t.n == 4 and t.err_s == pytest.approx(1 / 60)
    assert t.text == f"off: 4 reference turns, {MIN_TIMED} needed; weak turns at the sound's moment, one frame"


def test_sound_timing_on_claims_inflated_leave_one_out_plus_placement_and_never_under_a_240_frame():
    gaps = [0.1, 0.2, 0.0, 0.1, 0.2, 0.1, 0.0, 0.1]  # frames at 60 fps: the median is 0.1
    t = _timing(gaps)
    loo = [g - float(np.median(np.delete(gaps, i))) for i, g in enumerate(gaps)]
    claim = inflation(8) * max(abs(x) for x in loo) + 0.05
    assert t.on and t.placed and t.n == 8 and t.inside == 8
    assert t.err_s == pytest.approx(max(1 / REF_FPS, claim / 60))
    assert t.text == f"on: 8 reference turns, leave-one-out 8/8 inside {1000 * t.err_s:.1f} ms"
    tight = _timing([0.1] * 8)  # every gap the same: the floor, a 240 fps frame
    assert tight.on and tight.err_s == pytest.approx(1 / REF_FPS)
    wide = _timing(gaps, halfs=[0.4 / 60] * 8)  # a wide profile on the reference turns adds its half-width
    assert wide.err_s == pytest.approx((inflation(8) * max(abs(x) for x in loo) + 0.4) / 60)
    some = _timing(gaps + [0.9, -0.5], ref=[True] * 8 + [False, False])  # clear turns that aren't reference
    assert some.n == 8  # ... move the medians but aren't checked themselves


def test_sound_timing_falls_back_to_one_frame_when_its_own_self_check_fails_or_claims_a_frame():
    t = _timing([0.1, 0.1, 0.0, 0.1, 0.2, 0.1, 0.1, 1.0])  # one reference turn far out of line
    assert t.placed and not t.on and t.err_s == pytest.approx(1 / 60) and t.inside == 7
    assert t.text == "off: 8 reference turns, leave-one-out 7/8 inside, under 95%; weak turns at the sound's moment, " \
                     "one frame"
    t = _timing([0.0, 0.5, 1.0, 0.0, 1.0])  # consistent but wide: the claim reaches a whole frame
    assert not t.on and t.err_s == pytest.approx(1 / 60) and t.inside == 5 and "they claim a whole frame" in t.text
    # 20 reference turns allow one outside: still on
    t = _timing([0.1, 0.0, 0.2] * 6 + [0.1, 0.6])
    assert t.n == 20 and t.inside == 19 and t.on


def _turn(t0=0.0, clear=False, n=4, v=(600.0, -200.0), u=(-500.0, -150.0), dt=1 / 60, phase=0.4):
    """A clean two-sided image path: n points a side, the impact `phase` of a frame after a frame time."""
    ts = (np.arange(-n, n) + 1 - phase) * dt + t0
    pts = [Cand(k=i, t=float(t), x=float(400 + (v if t < t0 else u)[0] * (t - t0)),
                y=float(300 + (v if t < t0 else u)[1] * (t - t0)), dark=40.0) for i, t in enumerate(ts)]
    return Turn(t0=t0 + 0.004, p0=np.array([401.0, 299.0]), v_before=np.array(v), v_after=np.array(u), rms_px=0.3,
                n_before=n, n_after=n, t_video=t0 + 0.002, t_video_half=0.001, clear=clear, turn_f=50.0, points=pts)


def test_place_at_refits_at_the_given_moment_and_keeps_the_image_speed():
    turn = _turn()
    at = place_at(turn, 0.0)
    assert at is not None and at.t0 == 0.0 and at.n_before == 4 and at.n_after == 4
    assert np.allclose(at.p0, [400.0, 300.0], atol=1e-6) and at.rms_px < 1e-6
    assert at.v_before is turn.v_before and at.v_after is turn.v_after and at.t_video == turn.t_video
    assert at.clear == turn.clear and at.points is turn.points
    assert place_at(turn, turn.points[PLACE_SIDE - 1].t - 1e-4) is None  # one point before: too few
    assert place_at(turn, turn.points[-PLACE_SIDE].t + 1e-4) is None  # one after
    assert place_at(turn, turn.points[PLACE_SIDE].t - 1e-4) is not None  # exactly PLACE_SIDE before


def test_the_timed_error_replaces_one_frame_only_below_240_fps():
    weak = _turn()
    assert not pinned(weak, rates(60.0)) and not pinned(dataclasses.replace(weak, clear=True), rates(240.0))
    assert pinned(dataclasses.replace(weak, clear=True), rates(60.0))  # it bends well over TURN_DEG_MIN
    assert impact_unc_s(weak, 1 / 60, rates(60.0)) == pytest.approx(1 / 60)
    assert impact_unc_s(weak, 1 / 60, rates(60.0), timed_s=0.006) == 0.006
    assert impact_unc_s(weak, 1 / 240, rates(240.0), timed_s=0.001) == 1 / 240  # never at 240 fps


# ---- at 60 fps --------------------------------------------------------------------------------------------------

def test_at_60_fps_a_weak_turn_is_found_timed_by_the_clip_s_clear_turns_and_an_odd_one_turns_it_off(tmp_path):
    """Six drives with clear turns and one straight at the camera's axis point. With the wall sounds as heard the
    clip's reference turns time the sound well enough to place the weak turn inside MAX_UNC_M, and its error is
    within its own wall_unc_m. Before the rule it was "found point too uncertain" (test_wall_point_rates). With one
    reference turn's sound 12 ms out the clip's self-check fails, and the weak turn is one frame again."""
    fps, geo = 60.0, _geo()
    weak_at = (0.2 + 0.5 * 6) * fps + 0.41
    drives = _drives(fps, 0, 6) + [(WEAK, 0.128, weak_at)]
    clip = write_clip(tmp_path / "t60.avi", fps=fps, n=int(math.ceil(weak_at + 0.15 * fps)), drives=drives, seed=60,
                      noise=2.0)
    view = _view(clip, geo)
    heard = [_heard(clip, geo, k) for k in range(len(drives))]
    found, rep = measure_clip(clip.path, clip.frames, plan_jobs(heard, clip.frames, geo), view, geo)
    assert rep["sound_timing"].startswith("on: 6 reference turns, leave-one-out 6/6 inside"), rep["sound_timing"]
    assert 1000 / REF_FPS <= rep["sound_timing_ms"] < 1000 / fps
    weak = found[-1]
    assert weak.ok and weak.timed and not pinned(weak.turn, rates(fps)), weak.why  # clear maybe, but straight on
    assert _err(weak, clip, geo, len(drives) - 1) <= weak.wall_unc_m <= MAX_UNC_M
    for k, f in enumerate(found[:-1]):  # the clear ones keep the video's own timing
        assert f.ok and not f.timed and _err(f, clip, geo, k) <= f.wall_unc_m
    odd = list(heard)
    odd[2] += 0.012
    found, rep = measure_clip(clip.path, clip.frames, plan_jobs(odd, clip.frames, geo), view, geo)
    assert rep["sound_timing"].startswith("off: 6 reference turns, leave-one-out 5/6 inside, under 95%")
    assert rep["sound_timing_ms"] is None
    weak = found[-1]
    assert weak.timed and (weak.why == "found point too uncertain"
                           or (weak.ok and _err(weak, clip, geo, len(drives) - 1) <= weak.wall_unc_m))
