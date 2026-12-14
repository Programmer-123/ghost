"""Tests for feasible.envelope and feasible.check on hand-made signals. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from feasible import envelope as envm
from feasible.check import bone_change, excesses, verdict
from feasible.core import CHAIN, FEASIBLE, INFEASIBLE, JOINTS, MIN_SWINGS, STRETCH, FeasibleError, Signals


def fake(peak: float = 100.0, lo: float = 10.0, hi: float = 50.0, bones: float = 0.3, n: int = 11) -> Signals:
    """A swing whose every joint has angles lo..hi, peak speed `peak`, acceleration 10 * peak, power peak / 2."""
    a = np.linspace(lo, hi, n)
    v = np.zeros(n)
    v[n // 2] = peak
    return Signals(angle={j: a for j in JOINTS}, speed={j: v for j in JOINTS}, accel={j: 10 * v for j in JOINTS},
                   power={j: v / 2 for j in CHAIN}, fps=240.0, hand="R", bones=np.full((n, 3), bones),
                   peak_time={j: 0.0 for j in JOINTS})


def test_limits_are_the_quantile_plus_the_margin():
    sigs = [fake(peak=p, lo=10 - p / 100, hi=50 + p / 100) for p in range(100, 120)]
    env = envm.learn(sigs, quantile=0.9, margin=0.1)
    peaks = np.arange(100, 120, dtype=float)
    assert env.get("elbow", "speed").high == pytest.approx(np.quantile(peaks, 0.9) * 1.1)
    assert env.get("wrist", "power").high == pytest.approx(np.quantile(peaks / 2, 0.9) * 1.1)
    lo, hi = np.quantile(10 - peaks / 100, 0.1), np.quantile(50 + peaks / 100, 0.9)
    lim = env.get("knee", "rom")
    assert lim.low == pytest.approx(lo - 0.1 * (hi - lo)) and lim.high == pytest.approx(hi + 0.1 * (hi - lo))
    assert env.get("knee", "power") is None  # no power for a joint outside the chain


def test_too_few_swings_give_no_player_limit():
    env = envm.learn([fake()] * (MIN_SWINGS - 1))
    assert env.limits == {} and not envm.has_player_envelope(env)
    assert envm.has_player_envelope(envm.learn([fake()] * MIN_SWINGS))
    with pytest.raises(FeasibleError):
        envm.learn([fake()] * MIN_SWINGS, quantile=0.2)


def test_verdict_bands_and_the_binding_joint():
    env = envm.learn([fake()] * MIN_SWINGS, quantile=1.0, margin=0.0)  # every limit exactly the swing's own
    assert verdict(fake(), env).verdict == FEASIBLE
    g = fake()
    v_el = g.speed["elbow"].copy()
    v_el[5] = 108.0  # 8% past the elbow's speed limit: a STRETCH
    g8 = Signals(**{**g.__dict__, "speed": {**g.speed, "elbow": v_el}})
    v = verdict(g8, env)
    assert v.verdict == STRETCH and v.binding_joint == "elbow" and v.binding_quantity == "speed"
    assert v.excess_pct == pytest.approx(8.0)
    v_el = v_el.copy()
    v_el[5] = 125.0  # 25% past: INFEASIBLE, and the acceleration (same peak) does not move
    v = verdict(Signals(**{**g.__dict__, "speed": {**g.speed, "elbow": v_el}}), env)
    assert v.verdict == INFEASIBLE and v.binding_joint == "elbow" and v.excess_pct == pytest.approx(25.0)


def test_range_of_motion_excess_is_a_share_of_the_range_width():
    env = envm.learn([fake(lo=10, hi=50)] * MIN_SWINGS, quantile=1.0, margin=0.0)
    ex = {(e.joint, e.quantity): e for e in excesses(fake(lo=10, hi=60), env)}
    assert ex[("hip", "rom")].share == pytest.approx(10 / 40)
    ex = {(e.joint, e.quantity): e for e in excesses(fake(lo=6, hi=50), env)}
    assert ex[("hip", "rom")].share == pytest.approx(4 / 40) and ex[("hip", "rom")].value == pytest.approx(6.0)


def test_a_stretched_bone_makes_the_ghost_infeasible():
    env = envm.learn([fake()] * MIN_SWINGS, quantile=1.0, margin=0.0)
    v = verdict(fake(bones=0.31), env, base=fake(bones=0.30))
    assert v.verdict == INFEASIBLE and v.binding_joint == "bones" and not v.bones_ok
    assert bone_change(fake(bones=0.303), fake(bones=0.30)) == pytest.approx(0.01)
    assert verdict(fake(bones=0.303), env, base=fake(bones=0.30)).verdict == FEASIBLE


def test_the_population_envelope_checks_ranges_only_and_says_so():
    env = envm.population()
    assert {q for (_, q) in env.limits} == {"rom"} and env.source == envm.POPULATION
    v = verdict(fake(lo=120, hi=170), env)
    assert v.population_only
    # trunk lean 120-170 deg is far past the ASSUMED 0-90: INFEASIBLE, binding the trunk
    assert v.verdict == INFEASIBLE and v.binding_joint == "trunk"
