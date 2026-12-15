"""Hand speed's window (measure/body.py hand_speed_half_s): 120 and 240 fps give exactly what they always gave,
and 60 fps now fits 3 or 4 frames at every contact instead of 2 (so no number) at nearly all of them."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from measure import body
from measure.body import Pose, add_body, body_numbers, hand_speed_half_s, pose_plan
from measure.build import format_summary, speed_window_line
from measure.frames import FrameClock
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
        assert hand_speed_half_s(period) == body.HAND_SPEED_HALF_S
        new, old = body._fit_speed(X, t, tc, period), _old_fit_speed(X, t, tc, period)
        assert new == old  # both None, or the same float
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


@pytest.mark.parametrize("fps", [240.0, 120.0])
def test_body_numbers_are_bit_identical_to_the_old_rule_at_120_and_240_fps(fps, monkeypatch):
    rng = np.random.default_rng(7 + int(fps))
    t_base = np.arange(int(1.6 * fps)) / fps
    c_base = int(1.3 * fps)
    W_base, _ = skeleton(t_base, float(t_base[c_base]))
    cases = []
    for _ in range(1000):
        pose, tc = _random_pose(rng, fps, W_base, t_base, c_base)
        height = None if rng.random() < 0.5 else float(rng.uniform(1.5, 2.0))
        cases.append((pose, tc, height, fps if rng.random() < 0.5 else None))
    new = [body_numbers(p, tc, "R", h, f) for p, tc, h, f in cases]
    monkeypatch.setattr(body, "_fit_speed", _old_fit_speed)
    old = [body_numbers(p, tc, "R", h, f) for p, tc, h, f in cases]
    assert new == old  # every column and every reason
    assert sum(n["hand_speed_mps"] is not None for n, _ in new) > 300  # real fits compared, not only empty ones


def _swing_pose(path: Path) -> tuple[np.ndarray, np.ndarray, int, str, float]:
    from physics.metrics import contact_frame, real_fps
    from physics.skeleton import swing_hand, to_array

    swing = json.loads(path.read_text())
    P = to_array(swing)
    fps = real_fps(swing)
    hand = swing_hand(swing, P)
    return P[:, :33], np.arange(len(P)) / fps, contact_frame(swing, P, hand), hand, fps


@pytest.mark.parametrize("path", REAL_SWINGS, ids=lambda p: p.name)
def test_the_real_120_fps_swings_give_exactly_what_they_gave(path, monkeypatch):
    W, t, c, hand, fps = _swing_pose(path)
    assert fps == 120.0
    tcs = [float(t[c] + u / fps) for u in np.linspace(-0.5, 0.5, 9)]
    plans = [pose_plan(t, tc) for tc in tcs]
    poses = [Pose(p, t[p], W[p], np.ones((p.size, 33))) for p in plans]
    new = [body_numbers(p, tc, hand) for p, tc in zip(poses, tcs)]
    monkeypatch.setattr(body, "_fit_speed", _old_fit_speed)
    old = [body_numbers(p, tc, hand) for p, tc in zip(poses, tcs)]
    assert new == old
    assert all(n["hand_speed_mps"] is not None for n, _ in new)


# ---- 60 fps --------------------------------------------------------------------------------------------

def test_60_fps_fits_3_or_4_frames_at_every_contact_phase_and_the_old_rule_almost_never_3():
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


def test_60_fps_body_numbers_measure_the_hand_speed_at_any_phase():
    fps = 60.0
    t = np.arange(240) / fps
    rng = np.random.default_rng(60)
    for ph in rng.uniform(0.0, 1.0, 200):
        tc = float(t[150] + ph / fps)
        pose, truth = pose_at(t, pose_plan(t, tc), tc)
        nums, why = body_numbers(pose, tc, "R", fps=fps)
        assert why == []
        assert nums["hand_speed_mps"] == pytest.approx(V, abs=0.05)  # test_body's wrist: 20 m/s, a little sideways acceleration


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


def test_the_window_rule_at_each_rate():
    for fps, ms in ((240.0, 12.5), (120.0, 12.5), (100.0, 12.5), (81.0, 12.5), (80.0, 21.875), (60.0, 29.1667),
                    (30.0, 58.3333), (25.0, 70.0)):
        assert 1000 * hand_speed_half_s(1.0 / fps) == pytest.approx(ms, abs=1e-3)
    assert hand_speed_half_s(math.nan) == body.HAND_SPEED_HALF_S  # as max(12.5 ms, nan) was


def test_the_clip_report_and_the_screen_say_which_window():
    shown = {}
    for fps in (240.0, 60.0):
        t = np.arange(int(12 * fps)) / fps
        tcs = [float(t[int(3 * fps)]) + 0.3 / fps, float(t[int(8 * fps)])]
        frames = FrameClock(t=t, fps=fps, source="test")

        def fake(clip, plans, times, tcs=tcs):
            return [pose_at(times, p, tc)[0] for p, tc in zip(plans, tcs)]

        rows = _rows(tcs)
        report = add_body(rows, body.Path("c.mov"), frames, "right", None, pose_fn=fake)
        assert all(r["hand_speed_mps"] == pytest.approx(V, abs=0.05) for r in rows)
        shown[fps] = report
    assert shown[240.0]["hand_speed_window_ms"] == 12.5 and "hand_speed_windows_ms" not in shown[240.0]
    assert shown[60.0]["hand_speed_window_ms"] == 29.17
    assert speed_window_line(shown[240.0]) is None
    assert speed_window_line(shown[60.0]) == ("hand speed: fitted over contact +-29.2 ms, not the 240 fps rule's "
                                              "+-12.5 ms (3 or 4 frames at this frame rate)")
    mixed = dict(shown[240.0], hand_speed_windows_ms={"12.5": 12, "29.17": 1})
    assert speed_window_line(mixed) == ("hand speed: most hits fitted over contact +-12.5 ms; hits by window: "
                                        "+-12.5 ms 12, +-29.17 ms 1")
    summary = {"session": "s", "hits": 4, "clips": 2, "clean": 0, "warnings": [], "not_clean_because": [],
               "top_reasons": [], "warmup_end": "not known",
               "recordings": [{"clip": f"{int(f)}.MOV", "block": "B1", "hits": 2, "fps_real": f, "feed": "none",
                               "watch": None, "body": shown[f]} for f in (240.0, 60.0)]}
    text = format_summary(summary, [])
    assert text.count("hand speed: fitted over contact") == 1
    lines = text.splitlines()
    at = next(i for i, ln in enumerate(lines) if ln.startswith("  60.MOV"))
    assert lines[at + 1] == "    " + speed_window_line(shown[60.0])
