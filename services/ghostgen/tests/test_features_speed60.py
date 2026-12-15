"""context()'s hand-speed window is measure.body's own, hand_speed_half_s. Owner: aryan.

At 120 and 240 fps it reads exactly what the old copy of the rule read, and at 60 fps it measures the hand speed at
every contact phase."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ghostgen import features as ft
from measure.body import HAND_SPEED_HALF_S, pose_plan
from measure.hit_files import Y_UP
from measure.tests.test_body import skeleton
from measure.tests.test_body_speed60 import _wrist
from physics.skeleton import R_WR

ROUND = {"elbow_deg": 0.0051, "stance_deg": 0.0051, "hand_vs_front_foot_m": 0.000051, "hand_speed_mps": 0.00051,
         "contact_height_m": 0.000051}


def _old_half(period: float) -> float:
    """ghostgen/features.py's window before feat/handspeed-60, frozen."""
    return max(HAND_SPEED_HALF_S, 1.01 * period)


def _read(P: np.ndarray, tau: np.ndarray, height: float | None) -> tuple[ft.Context | None, str | None]:
    try:
        return ft.context(P, tau, "R", height), None
    except ft.FeatureError as exc:
        return None, str(exc)


def _same(a: ft.Context, b: ft.Context) -> bool:
    for f in dataclasses.fields(ft.Context):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            if not (isinstance(y, np.ndarray) and x.dtype == y.dtype and np.array_equal(x, y)):
                return False
        elif type(x) is not type(y) or x != y:
            return False
    return True


def _compare(cases: list[tuple[np.ndarray, np.ndarray, float | None]], monkeypatch) -> int:
    """context() and quick() on every case with the new window and with the old one swapped in: exactly equal.
    Returns how many cases gave a Context (the rest raised the same FeatureError both ways)."""
    new = [_read(P, tau, h) for P, tau, h in cases]
    with monkeypatch.context() as m:
        m.setattr(ft, "hand_speed_half_s", _old_half)
        old = [_read(P, tau, h) for P, tau, h in cases]
    for (P, _, _), (a, why_a), (b, why_b) in zip(cases, new, old):
        assert why_a == why_b
        if a is not None:
            assert _same(a, b)
            assert np.array_equal(ft.quick(P, a, "R"), ft.quick(P, b, "R"))
    return sum(a is not None for a, _ in new)


@pytest.mark.parametrize("fps", [240.0, 120.0])
def test_context_is_bit_identical_to_the_old_window_on_random_tracks_at_120_and_240_fps(fps, monkeypatch):
    rng = np.random.default_rng(11 + int(fps))
    t_base = np.arange(int(1.6 * fps)) / fps
    c_base = int(1.3 * fps)
    W_base, _ = skeleton(t_base, float(t_base[c_base]))
    cases = []
    for _ in range(1000):
        t = t_base + rng.normal(0.0, 2e-6, t_base.size)
        tc = float(t[c_base] + rng.uniform(-0.5, 0.5) / fps)
        plan = pose_plan(t, tc)
        W = W_base[plan].copy()
        W[:, R_WR] = W[:, R_WR] + _wrist(rng, t[plan] - tc)  # a random path, pose-like noise, lost frames
        cases.append((W * Y_UP, t[plan] - tc, None if rng.random() < 0.5 else float(rng.uniform(1.5, 2.0))))
    assert _compare(cases, monkeypatch) > 300  # real contexts compared, not only refusals


def test_context_is_bit_identical_to_the_old_window_on_the_mock_swings_and_their_curves(preps, basis, monkeypatch):
    cases = []
    for p in preps:
        rig = ft.canonical(basis, p.torso_m, "R", None)
        cases += [(p.P, p.tau, None), (p.P, p.tau, 1.78), (rig.frames(p.w), rig.tau, None)]
    assert _compare(cases, monkeypatch) == len(cases)


def _phases_60(phases: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float | None]]:
    """test_body's skeleton at 60 fps, posed on pose_plan's frames, contact at frame 150 plus a phase of a frame."""
    t = np.arange(240) / 60.0
    out = []
    for ph in phases:
        tc = float(t[150] + ph / 60.0)
        plan = pose_plan(t, tc)
        W, _ = skeleton(t[plan], tc)
        out.append((W * Y_UP, t[plan] - tc, None))
    return out


def test_60_fps_context_measures_the_hand_speed_at_every_contact_phase(monkeypatch):
    rng = np.random.default_rng(60)
    for cases in (_phases_60(np.linspace(0.0, 0.99, 100)), _phases_60(rng.uniform(0.0, 1.0, 1000))):
        ok = 0
        for P, tau, h in cases:
            ctx, _ = _read(P, tau, h)
            if ctx is None:
                continue
            ok += 1
            assert ctx.fit.size in (3, 4)
            quick = ft.quick(P, ctx, "R", ft.BODY_FEATURES)
            repo = ft.repo_numbers(P, tau, "R", h)
            for name, v in zip(ft.BODY_FEATURES, quick):  # the ruler and the solver's copy still agree
                assert abs(v - repo[name]) <= ROUND[name], name
        assert ok >= 0.99 * len(cases)
    with monkeypatch.context() as m:  # the old copy of the rule: 2 frames, so no speed, at nearly every phase
        m.setattr(ft, "hand_speed_half_s", _old_half)
        old = sum(_read(P, tau, h)[0] is not None for P, tau, h in _phases_60(np.linspace(0.0, 0.99, 100)))
    assert old <= 5
