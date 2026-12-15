"""Hand speed below about 81 fps (measure/body.py hand_speed_left_out): 120 and 240 fps give exactly what main
990379d gave, bit for bit, and 60 fps now leaves the hand speed out with its own reason at every contact.

fix/handspeed-60-out changed what these tests assert at 60 fps. #152 fitted a 60 fps hand speed over +-1.75 frames
and these tests checked it read the synthetic wrist's speed; aryan's own 240 fps swings cut to 60 fps showed that fit
off by a median 22% with no steady bias (python -m measure.check_speed60, MEASURED), so body_numbers no longer gives
one. The 60 fps fit itself (hand_speed_half_s, _fit_speed) stays for check_speed60, and its tests stay as they were.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from coach.hit_table import LEFT_OUT
from measure import body
from measure.body import (BODY_COLUMNS, HAND_SPEED_LEFT_OUT, NOT_MEASURED, Pose, add_body, body_numbers,
                          hand_speed_half_s, hand_speed_left_out, pose_plan)
from measure.build import format_summary, left_out_line
from measure.frames import FrameClock
from measure.tests import frozen_990379d as old
from measure.tests.test_body import V, _rows, pose_at, skeleton
from physics.skeleton import R_WR

REPO = Path(__file__).resolve().parents[3]
REAL_SWINGS = sorted((REPO / "public" / "swings").glob("swing_*.json")) + [REPO / "data" / "samples" / "swing_sample.json"]


def _old_fit_speed(points: np.ndarray, t: np.ndarray, tc: float, period: float) -> float | None:
    """measure/body.py's _fit_speed before feat/handspeed-60, frozen with its constants (12.5 ms, 3 frames).
    At 120 and 240 fps the new one must give exactly this, bit for bit."""
    half = max(0.0125, 1.01 * period)  # at least the frames either side of contact
    m = np.isfinite(points).all(axis=1) & (np.abs(t - tc) <= half + 1e-9)
    if m.sum() < 3:
        return None
    tt = t[m] - tc
    if np.ptp(tt) <= 0 or tt.min() > 0 or tt.max() < 0:
        return None  # contact must sit inside the fitted frames
    A = np.c_[tt, np.ones_like(tt)]
    v, *_ = np.linalg.lstsq(A, points[m], rcond=None)
    return float(np.linalg.norm(v[0]))


def _clock(rng: np.random.Generator, fps: float, n: int) -> np.ndarray:
    """n frame times at fps from a random start, with a few microseconds of jitter, sometimes rounded to the
    microsecond as ffprobe prints them."""
    t = rng.uniform(0.0, 30.0) + np.arange(n) / fps + rng.normal(0.0, 2e-6, n)
    return np.round(t, 6) if rng.random() < 0.5 else t


def _wrist(rng: np.random.Generator, tau: np.ndarray) -> np.ndarray:
    """A random smooth wrist path (metres, against time from contact) with pose-like noise and some lost frames."""
    v = rng.uniform(-15.0, 15.0, 3)
    a = rng.uniform(-300.0, 300.0, 3)
    j = rng.uniform(-5000.0, 5000.0, 3)
    X = rng.uniform(-0.5, 0.5, 3) + tau[:, None] * v + tau[:, None] ** 2 * a / 2 + tau[:, None] ** 3 * j / 6
    X = X + rng.normal(0.0, rng.uniform(0.0, 0.02), X.shape)
    lost = rng.random(len(tau)) < rng.uniform(0.0, 0.3)
    X[lost] = np.nan
    if rng.random() < 0.3:  # one coordinate missing on a frame
        X[rng.integers(len(tau)), rng.integers(3)] = np.nan
    return X


@pytest.mark.parametrize("fps", [240.0, 120.0])
def test_the_fit_is_bit_identical_to_the_old_rule_at_120_and_240_fps(fps):
    rng = np.random.default_rng(int(fps))
    n_tracks, measured = 1500, 0
    for _ in range(n_tracks):
        t = _clock(rng, fps, int(rng.integers(20, 160)))
        c = int(rng.integers(3, len(t) - 3))
        tc = float(t[c] + rng.uniform(-0.5, 0.5) / fps)
        if rng.random() < 0.03:
            tc = float(t[-1] + rng.uniform(0.02, 1.0))  # no frame near contact
        X = _wrist(rng, t - tc)
        dense = t[(t >= tc - body.DENSE_BEFORE_S) & (t <= tc + body.DENSE_AFTER_S)]
        period = float(np.median(np.diff(dense))) if dense.size > 2 else 1.0 / fps
        assert hand_speed_half_s(period) == body.HAND_SPEED_HALF_S and not hand_speed_left_out(period)
        new, older = body._fit_speed(X, t, tc, period), _old_fit_speed(X, t, tc, period)
        assert new == older  # both None, or the same float
        measured += new is not None
    assert measured > 0.5 * n_tracks  # the comparison covered real fits, not only empty ones


def _random_pose(rng: np.random.Generator, fps: float, W_base: np.ndarray, t_base: np.ndarray,
                 c_base: int) -> tuple[Pose, float]:
    """One hit's pose on its plan's frames: test_body's skeleton with a random wrist path, jittered frame times,
    lost frames and faint joints, contact anywhere within a frame."""
    t = t_base + rng.normal(0.0, 2e-6, t_base.size)
    tc = float(t[c_base] + rng.uniform(-0.5, 0.5) / fps)
    plan = pose_plan(t, tc)
    W = W_base[plan].copy()
    W[:, R_WR] = W[:, R_WR] + _wrist(rng, t[plan] - tc)
    vis = np.full((plan.size, 33), 0.95)
    faint = rng.random(plan.size) < rng.uniform(0.0, 0.2)
    vis[faint, R_WR] = rng.uniform(0.0, 0.5, int(faint.sum()))
    if rng.random() < 0.1:  # a whole frame lost
        W[rng.integers(plan.size)] = np.nan
    return Pose(plan, t[plan], W, vis), tc


def _cases(fps: float, n: int, seed: int) -> list[tuple[Pose, float, float | None, float | None]]:
    rng = np.random.default_rng(seed)
    t_base = np.arange(int(1.6 * fps)) / fps
    c_base = int(1.3 * fps)
    W_base, _ = skeleton(t_base, float(t_base[c_base]))
    cases = []
    for _ in range(n):
        pose, tc = _random_pose(rng, fps, W_base, t_base, c_base)
        height = None if rng.random() < 0.5 else float(rng.uniform(1.5, 2.0))
        cases.append((pose, tc, height, fps if rng.random() < 0.5 else None))
    return cases


@pytest.mark.parametrize("fps", [240.0, 120.0])
def test_body_numbers_are_bit_identical_to_main_990379d_at_120_and_240_fps(fps):
    cases = _cases(fps, 1000, 7 + int(fps))
    new = [body_numbers(p, tc, "R", h, f) for p, tc, h, f in cases]
    was = [old.body_numbers(p, tc, "R", h, f) for p, tc, h, f in cases]
    assert new == was  # every column and every reason
    assert sum(n["hand_speed_mps"] is not None for n, _ in new) > 300  # real fits compared, not only empty ones
    assert not any(HAND_SPEED_LEFT_OUT in why for _, why in new)


def _swing_pose(path: Path) -> tuple[np.ndarray, np.ndarray, int, str, float]:
    from physics.metrics import contact_frame, real_fps
    from physics.skeleton import swing_hand, to_array

    swing = json.loads(path.read_text())
    P = to_array(swing)
    fps = real_fps(swing)
    hand = swing_hand(swing, P)
    return P[:, :33], np.arange(len(P)) / fps, contact_frame(swing, P, hand), hand, fps


@pytest.mark.parametrize("path", REAL_SWINGS, ids=lambda p: p.name)
def test_the_real_120_fps_swings_give_exactly_what_they_gave(path):
    W, t, c, hand, fps = _swing_pose(path)
    assert fps == 120.0
    tcs = [float(t[c] + u / fps) for u in np.linspace(-0.5, 0.5, 9)]
    plans = [pose_plan(t, tc) for tc in tcs]
    poses = [Pose(p, t[p], W[p], np.ones((p.size, 33))) for p in plans]
    new = [body_numbers(p, tc, hand) for p, tc in zip(poses, tcs)]
    assert new == [old.body_numbers(p, tc, hand) for p, tc in zip(poses, tcs)]
    assert all(n["hand_speed_mps"] is not None for n, _ in new)


# ---- 60 fps: left out ----------------------------------------------------------------------------------

def test_the_reason_is_the_contracts_own_and_the_report_can_show_it():
    assert HAND_SPEED_LEFT_OUT == LEFT_OUT["hand_speed_mps"] != NOT_MEASURED["hand_speed_mps"]
    assert HAND_SPEED_LEFT_OUT == "hand speed not measured at this frame rate (too coarse for it)"
    assert ":" not in HAND_SPEED_LEFT_OUT and ";" not in HAND_SPEED_LEFT_OUT  # one whole reason (build.reason_key)
    # services/report shows flags on its page and refuses a page with a number report.json doesn't hold (the MOCK
    # 4K60 rehearsal stopped on "81, 60" with the first wording), so no digit. Nor any word the report matches
    # another column's missing reason on (report/build.py _reason_for and ADVICE): only its own "hand" and "speed".
    assert not any(ch.isdigit() for ch in HAND_SPEED_LEFT_OUT)
    for word in ("vs", "y", "x", "wall", "front", "foot", "miss", "launch", "shoulder", "turn", "elbow", "forearm",
                 "roll", "body", "watch", "pose", "not seen", "corner", "bounce", "feet", "contact", "height", "stance"):
        assert word not in HAND_SPEED_LEFT_OUT, word


def test_60_fps_body_numbers_leave_the_hand_speed_out_at_every_phase_and_nothing_else_changes():
    """Behaviour change: #152 gave a speed here; now none, with the low-rate reason. Every other body column and
    reason is what main 990379d gave."""
    fps = 60.0
    t = np.arange(240) / fps
    for ph in np.linspace(0.0, 0.99, 100):
        tc = float(t[150] + ph / fps)
        pose, _ = pose_at(t, pose_plan(t, tc), tc)
        nums, why = body_numbers(pose, tc, "R", fps=fps)
        was, was_why = old.body_numbers(pose, tc, "R", fps=fps)
        assert nums["hand_speed_mps"] is None and why == [HAND_SPEED_LEFT_OUT]
        assert was["hand_speed_mps"] == pytest.approx(V, abs=0.05) and was_why == []  # #152's fit
        assert {c: v for c, v in nums.items() if c != "hand_speed_mps"} == \
            {c: v for c, v in was.items() if c != "hand_speed_mps"}


@pytest.mark.parametrize("fps", [60.0, 59.94, 50.0, 30.0])
def test_on_random_low_rate_poses_every_row_with_a_body_number_has_the_reason(fps):
    cases = _cases(fps, 1000 if fps == 60.0 else 200, 600 + int(fps))
    with_body = 0
    for pose, tc, h, f in cases:
        nums, why = body_numbers(pose, tc, "R", h, f)
        was, was_why = old.body_numbers(pose, tc, "R", h, f)
        assert nums["hand_speed_mps"] is None and "hand speed not measured" not in why
        if any(nums[c] is not None for c in BODY_COLUMNS):
            with_body += 1
            assert why.count(HAND_SPEED_LEFT_OUT) == 1
        # Everything else is what it was: the other columns, and the other reasons in their order.
        assert {c: v for c, v in nums.items() if c != "hand_speed_mps"} == \
            {c: v for c, v in was.items() if c != "hand_speed_mps"}
        rest = [w for w in was_why if w != NOT_MEASURED["hand_speed_mps"]]
        assert [w for w in why if w != HAND_SPEED_LEFT_OUT] == rest
    assert with_body >= 0.9 * len(cases)


# ---- the 60 fps fit check_speed60 still shows (unchanged since #152) -------------------------------------

def test_check_speed60s_fit_holds_3_or_4_frames_at_every_contact_phase_and_the_old_rule_almost_never_3():
    fps = 60.0
    period = 1.0 / fps
    t = np.arange(120) / fps
    X = np.c_[t * 5.0, np.zeros_like(t), t * -3.0]  # 5.83 m/s
    half = hand_speed_half_s(period)
    assert half == pytest.approx(1.75 / 60) and half > body.HAND_SPEED_HALF_S
    new_ok = old_ok = 0
    phases = (np.arange(10000) + 0.5) / 10000
    for rounded in (False, True):
        tt = np.round(t + 3.0, 6) - 3.0 if rounded else t  # ffprobe's microsecond time stamps
        for ph in phases:
            tc = float(t[60] + ph * period)
            n = int((np.abs(tt - tc) <= half + 1e-9).sum())
            assert n in (3, 4)
            sp = body._fit_speed(X, tt, tc, period)
            assert sp == pytest.approx(math.hypot(5.0, 3.0), rel=1e-3)
            new_ok += 1
            old_ok += _old_fit_speed(X, tt, tc, period) is not None
    assert new_ok == 2 * phases.size and old_ok < 0.05 * new_ok  # the old rule: about 2.5%


def test_one_lost_frame_of_four_still_leaves_a_fit_and_of_three_does_not():
    period = 1.0 / 60
    t = np.arange(20) * period
    X = np.c_[t * 8.0, np.zeros_like(t), np.zeros_like(t)]
    tc = float(t[10] + 0.5 * period)  # 4 frames: 9, 10, 11, 12
    X4 = X.copy()
    X4[12] = np.nan
    assert body._fit_speed(X4, t, tc, period) == pytest.approx(8.0)
    tc3 = float(t[10] + 0.1 * period)  # 3 frames: 9, 10, 11
    X3 = X.copy()
    X3[11] = np.nan
    assert body._fit_speed(X3, t, tc3, period) is None


def test_the_window_rule_and_the_left_out_rule_at_each_rate():
    for fps, ms, out in ((240.0, 12.5, False), (120.0, 12.5, False), (100.0, 12.5, False), (81.0, 12.5, False),
                         (80.0, 21.875, True), (60.0, 29.1667, True), (59.94, 29.1959, True), (30.0, 58.3333, True),
                         (25.0, 70.0, True)):
        assert 1000 * hand_speed_half_s(1.0 / fps) == pytest.approx(ms, abs=1e-3)
        assert hand_speed_left_out(1.0 / fps) is out
    assert hand_speed_half_s(math.nan) == body.HAND_SPEED_HALF_S  # as max(12.5 ms, nan) was
    assert hand_speed_left_out(math.nan) is False  # as before: a NaN period never widened the window


# ---- the clip report and the screen ---------------------------------------------------------------------

def _report(fps: float, watch: bool = False) -> dict:
    t = np.arange(int(12 * fps)) / fps
    tcs = [float(t[int(3 * fps)]) + 0.3 / fps, float(t[int(8 * fps)])]
    frames = FrameClock(t=t, fps=fps, source="test")

    def fake(clip, plans, times):
        return [pose_at(times, p, tc)[0] for p, tc in zip(plans, tcs)]

    rows = _rows(tcs)
    report = add_body(rows, body.Path("c.mov"), frames, "right", None, pose_fn=fake)
    was = old.add_body(_rows(tcs), body.Path("c.mov"), frames, "right", None, pose_fn=fake)
    if fps >= 120:
        assert report == was  # what main 990379d reported
        assert all(r["hand_speed_mps"] == pytest.approx(V, abs=0.05) for r in rows)
    else:
        assert was["hand_speed_window_ms"] == 29.17  # #152's wider fit, now gone
        assert all(r["hand_speed_mps"] is None and HAND_SPEED_LEFT_OUT in r["_reasons"] for r in rows)
    return report


def test_the_clip_report_and_the_screen_say_the_hand_speed_is_left_out_at_60_fps():
    """Behaviour change: #152's report gave a 60 fps clip hand_speed_window_ms 29.17 and the screen a line on the
    wider fit; now the report says hand_speed_left_out and the screen says why and what gives the swing speed."""
    shown = {fps: _report(fps) for fps in (240.0, 60.0)}
    assert shown[240.0]["hand_speed_window_ms"] == 12.5
    assert not any(k.startswith("hand_speed_left_out") or k == "hand_speed_windows_ms" for k in shown[240.0])
    assert shown[60.0]["hand_speed_left_out"] is True and shown[60.0]["hand_speed_left_out_hits"] == 2
    assert "hand_speed_window_ms" not in shown[60.0]
    rec = {f: {"clip": f"{int(f)}.MOV", "block": "B1", "hits": 2, "fps_real": f, "feed": "none", "watch": None,
               "body": shown[f], **({"hand_speed_left_out": True} if f < 81 else {})} for f in (240.0, 60.0)}
    assert left_out_line(rec[240.0]) is None and left_out_line({"clip": "x"}) is None
    line = ("hand speed: left out at 60.0 fps, 2 hits (below about 81 fps there are too few frames at contact for "
            "it); swing speed comes from the watch's turn rate at contact (roll_rate_dps)")
    assert left_out_line(rec[60.0]) == line + ", and this clip has no watch clock, so its hits can't be clean"
    assert left_out_line({**rec[60.0], "watch_sync": {"label": "MEASURED"}}) == line
    summary = {"session": "s", "hits": 4, "clips": 2, "clean": 0, "warnings": [], "not_clean_because": [],
               "top_reasons": [], "warmup_end": "not known", "recordings": [rec[240.0], rec[60.0]]}
    text = format_summary(summary, [])
    assert text.count("hand speed: left out") == 1 and "wrist pace" not in text and "fitted over" not in text
    lines = text.splitlines()
    at = next(i for i, ln in enumerate(lines) if ln.startswith("  60.MOV"))
    assert lines[at + 1] == "    " + left_out_line(rec[60.0])
    # At 240 fps the screen is what main 990379d showed.
    one = {**summary, "recordings": [rec[240.0]]}
    assert format_summary(one, []) == old.format_summary(one, [])
