"""context() and the hand speed below about 81 fps (measure/body.py hand_speed_left_out). Owner: aryan.

At 120 and 240 fps context(), quick() and joint_slopes() give exactly what main 990379d gave
(ghostgen/tests/frozen_features_990379d.py), and so does make_ghost. On a base swing's own 60 fps frames the hand
speed is left out, as body_numbers leaves it out: context() still reads, quick() gives NaN for it, the other features
agree with the hit table's ruler, and a ghost is made with any change that isn't the hand speed.

fix/handspeed-60-out changed what the 60 fps test asserts: #152 fitted the hand speed over +-1.75 frames at 60 fps and
checked context() measured it at every phase; now it checks context() reads at every phase with no hand speed.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ghostgen import body, checks, edit
from ghostgen import features as ft
from ghostgen.tests import frozen_features_990379d as old
from measure.body import HAND_SPEED_LEFT_OUT, pose_plan
from measure.hit_files import Y_UP, swing_record
from measure.tests.test_body import skeleton
from measure.tests.test_body_speed60 import _wrist
from physics.skeleton import R_WR

ROUND = {"elbow_deg": 0.0051, "stance_deg": 0.0051, "hand_vs_front_foot_m": 0.000051, "hand_speed_mps": 0.00051,
         "contact_height_m": 0.000051}
NOT_SPEED = tuple(n for n in ft.BODY_FEATURES if n != "hand_speed_mps")


def _read(P: np.ndarray, tau: np.ndarray, height: float | None, fn=ft.context):
    try:
        return fn(P, tau, "R", height), None
    except ft.FeatureError as exc:
        return None, str(exc)


def _same(new: ft.Context, was: old.Context) -> bool:
    """Every field 990379d's Context had, exactly (same type, dtype and value), and no hand-speed reason."""
    if new.speed_why is not None:
        return False
    for f in dataclasses.fields(old.Context):
        x, y = getattr(new, f.name), getattr(was, f.name)
        if isinstance(x, np.ndarray):
            if not (isinstance(y, np.ndarray) and x.dtype == y.dtype and np.array_equal(x, y)):
                return False
        elif type(x) is not type(y) or x != y:
            return False
    return True


def _compare(cases: list[tuple[np.ndarray, np.ndarray, float | None]]) -> int:
    """context(), quick() and joint_slopes() on every case, new and 990379d's: exactly equal. Returns how many cases
    gave a Context (the rest raised the same FeatureError both ways)."""
    n = 0
    for P, tau, h in cases:
        (a, why_a), (b, why_b) = _read(P, tau, h), _read(P, tau, h, old.context)
        assert why_a == why_b
        if a is None:
            continue
        n += 1
        assert _same(a, b)
        assert np.array_equal(ft.quick(P, a, "R"), old.quick(P, b, "R"), equal_nan=True)
        for name in ft.FEATURES:
            sa, sb = _slopes(ft.joint_slopes, P, a, name), _slopes(old.joint_slopes, P, b, name)
            if isinstance(sa, str) or isinstance(sb, str):
                assert sa == sb
                continue
            assert len(sa) == len(sb) and all(x[:2] == y[:2] and np.array_equal(x[2], y[2]) for x, y in zip(sa, sb))
    return n


def _slopes(fn, P, ctx, name):
    try:
        return fn(P, ctx, "R", name)
    except ft.FeatureError as exc:
        return str(exc)


@pytest.mark.parametrize("fps", [240.0, 120.0])
def test_context_is_bit_identical_to_main_990379d_on_random_tracks_at_120_and_240_fps(fps):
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
    assert _compare(cases) > 300  # real contexts compared, not only refusals


def test_context_is_bit_identical_to_main_990379d_on_the_mock_swings_and_their_curves(preps, basis):
    cases = []
    for p in preps:
        rig = ft.canonical(basis, p.torso_m, "R", None)
        cases += [(p.P, p.tau, None), (p.P, p.tau, 1.78), (rig.frames(p.w), rig.tau, None)]
    assert _compare(cases) == len(cases)


def _old_features(monkeypatch) -> None:
    """features.py running 990379d's context(), quick() and joint_slopes(). Its Context is handed on in today's type
    (the same fields, no hand-speed reason) because make_ghost now asks it for one."""
    def context(*a, **k):
        was = old.context(*a, **k)
        return ft.Context(*[getattr(was, f.name) for f in dataclasses.fields(old.Context)])

    monkeypatch.setattr(ft, "context", context)
    monkeypatch.setattr(ft, "quick", old.quick)
    monkeypatch.setattr(ft, "joint_slopes", old.joint_slopes)


def test_make_ghost_on_240_fps_mock_swings_is_what_main_990379d_made(gm, preps, swings, monkeypatch):
    new = [edit.make_ghost(gm, preps[i], swings[i], c) for i, c in enumerate(checks.CHANGES)]
    with monkeypatch.context() as m:
        _old_features(m)
        was = [edit.make_ghost(gm, preps[i], swings[i], c) for i, c in enumerate(checks.CHANGES)]
    for a, b in zip(new, was):
        assert a.swing == b.swing and np.array_equal(a.w, b.w) and a.repo == b.repo and a.gate == b.gate
        assert (a.asked, a.allowed, a.base, a.reached, a.base_all) == (b.asked, b.allowed, b.base, b.reached,
                                                                       b.base_all)
    assert any("hand_speed_mps" in c for c in checks.CHANGES)  # a hand speed change was compared too


# ---- 60 fps ---------------------------------------------------------------------------------------------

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


def test_60_fps_context_reads_at_every_contact_phase_without_a_hand_speed():
    rng = np.random.default_rng(60)
    for cases in (_phases_60(np.linspace(0.0, 0.99, 100)), _phases_60(rng.uniform(0.0, 1.0, 1000))):
        ok = 0
        for P, tau, h in cases:
            ctx, why = _read(P, tau, h)
            assert why is None  # never refused for want of a hand speed
            ok += 1
            assert ctx.speed_why == HAND_SPEED_LEFT_OUT and ctx.fit.size == 0 and ctx.coef.size == 0
            quick = dict(zip(ft.FEATURES, ft.quick(P, ctx, "R")))
            assert np.isnan(quick["hand_speed_mps"])
            repo = ft.repo_numbers(P, tau, "R", h)
            assert repo["hand_speed_mps"] is None  # the hit table's ruler leaves it out too
            for name in NOT_SPEED:  # the ruler and the solver's copy still agree on everything else
                assert abs(quick[name] - repo[name]) <= ROUND[name], name
            with pytest.raises(ft.FeatureError, match="hand_speed_mps can't be changed"):
                ft.joint_slopes(P, ctx, "R", "hand_speed_mps")
            for name in NOT_SPEED + ft.LINEAR_FEATURES:
                assert ft.joint_slopes(P, ctx, "R", name)
            # Every other number is what 990379d's context gave on the same frames.
            was, _ = _read(P, tau, h, old.context)
            assert was is not None and was.fit.size in (3, 4)  # #152's fit, now gone
            for f in ("ci", "k", "source", "foot", "low", "lo", "hi", "sign", "i0", "i1", "a"):
                assert getattr(ctx, f) == getattr(was, f), f
            q_was = dict(zip(ft.FEATURES, old.quick(P, was, "R")))
            assert all(quick[n] == q_was[n] for n in ft.FEATURES if n != "hand_speed_mps")
        assert ok >= 0.99 * len(cases)


def _mock_60(planted, n: int, seed: int) -> list[tuple[dict, float]]:
    """n MOCK swings from the planted player filmed at 60 fps, as measure.build keeps their frames (pose_plan), contact
    at a phase from 0 to 0.99 of a frame. MOCK: made up, for this check only."""
    rng = np.random.default_rng(seed)
    basis = planted.basis
    t = np.arange(0, int(4.0 * 60)) / 60.0
    out = []
    for i, ph in enumerate(np.linspace(0.0, 0.99, n)):
        t_hit = 2.0 + float(ph) / 60.0
        keep = np.intersect1d(np.flatnonzero((t >= t_hit + basis.tau_min) & (t <= t_hit + basis.tau_max)),
                              pose_plan(t, t_hit, follow_s=basis.tau_max))
        z = rng.normal(size=planted.B.shape[1])
        P = planted.clean(planted.weights(z), t[keep] - t_hit)[:, :33]
        P = P + rng.normal(0.0, 0.01, P.shape)
        swing = swing_record(f"mock60-{i + 1:04d}", t[keep], P, t_contact_s=t_hit, fps=60.0, hand=planted.hand,
                             axes="y-up", before_s=-basis.tau_min + 1e-6, after_s=basis.tau_max + 1e-6,
                             metadata={"label": "MOCK", "synthetic": True, "report_only": True})
        out.append((swing, t_hit))
    return out


def test_a_ghost_is_made_on_60_fps_swings_without_the_hand_speed(gm, planted):
    changes = [c for c in checks.CHANGES if "hand_speed_mps" not in c]
    made = 0
    swings60 = _mock_60(planted, 100, 600)
    for i, (swing, t_hit) in enumerate(swings60):
        try:
            base = body.prepare(swing, t_hit, gm.basis, gm.hand)
            gh = edit.make_ghost(gm, base, swing, changes[i % len(changes)])
        except (body.BodyError, edit.EditError) as exc:
            print(f"{swing['id']}: {exc}")
            continue
        made += 1
        assert gh.repo["hand_speed_mps"] is None and np.isnan(gh.base_all["hand_speed_mps"])
        assert sorted(gh.swing["metadata"]["changes"]) == sorted(changes[i % len(changes)])
    assert made >= 99, made
    swing, t_hit = swings60[0]
    with pytest.raises(edit.EditError, match="has no hand speed to change"):
        edit.make_ghost(gm, body.prepare(swing, t_hit, gm.basis, gm.hand), swing, {"hand_speed_mps": 0.15})
