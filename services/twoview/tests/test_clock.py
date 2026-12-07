"""The sound tie: a pure function on onset lists. Bars T2 and T11. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from twoview import checks
from twoview.clock import match_onsets, path_cov, sound_tie, travel_times
from twoview.errors import ClockTieError

MIC_A, MIC_B = np.array([3.2, 1.3, 9.5]), np.array([2.4, 1.0, 0.3])


def test_exact_onsets_give_back_the_planted_line():
    t = np.array([2.0, 2.5, 3.0, 20.0, 40.0, 61.0, 62.0])
    src = np.tile([5.4, 0.6, 5.0], (len(t), 1))
    ta, tb = t + travel_times(src, MIC_A), 37.25 + (1 + 18e-6) * (t + travel_times(src, MIC_B))
    tie = sound_tie(ta, tb, travel_times(src, MIC_A), travel_times(src, MIC_B))
    assert tie.a == pytest.approx(37.25, abs=2e-6) and tie.drift_ppm == pytest.approx(18.0, abs=0.5)
    assert tie.corrected and tie.drift_fitted and tie.report_only
    assert np.allclose(tie.to_a(tie.to_b(t)), t)
    left_in = sound_tie(ta, tb)  # no travel times: the path difference stays in the offset, and the result says so
    assert not left_in.corrected
    path = float((travel_times(src, MIC_B) - travel_times(src, MIC_A))[0])
    assert left_in.to_b(30.0) - tie.to_b(30.0) == pytest.approx(path, abs=1e-5) and abs(path) > 1e-4


def test_a_wrong_pair_is_dropped_and_a_short_block_keeps_an_honest_slope():
    rng = np.random.default_rng(0)
    t = np.linspace(2.0, 60.0, 12)
    ta, tb = t + 1e-4 * rng.standard_normal(12), 5.0 + t + 1e-4 * rng.standard_normal(12)
    tb[4] += 0.02  # not the same sound
    tie = sound_tie(ta, tb)
    assert list(tie.dropped) == [4] and abs(tie.to_b(30.0) - 35.0) < 3e-4
    short = sound_tie(ta[:3] / 20, 5.0 + ta[:3] / 20)
    assert not short.drift_fitted and short.drift_sd_ppm > 25.0  # three claps in a second cannot fix a drift
    with pytest.raises(ClockTieError, match="at least 2 sounds"):
        sound_tie(np.array([1.0]), np.array([6.0]))


def test_shared_position_error_is_carried_by_the_stated_sd():
    src = np.tile([5.4, 0.6, 5.0], (8, 1))
    alone = path_cov(src, MIC_A, MIC_B, 0.2)
    shared = path_cov(src, MIC_A, MIC_B, 0.2, 0.5, np.zeros(8, int))
    assert np.allclose(alone, np.diag(np.diag(alone))) and shared[0, 1] > 0
    t = np.linspace(2.0, 40.0, 8)
    a = sound_tie(t, t + 1.0, extra_cov=alone).sd_at(20.0)
    b = sound_tie(t, t + 1.0, extra_cov=shared).sd_at(20.0)
    assert b > 2 * a  # averaging eight hits does not beat an error they all share


def test_onsets_are_matched_across_a_large_offset_with_extra_sounds():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(1.0, 80.0, 14))
    ta = np.concatenate([t, [33.3]])  # one sound only A heard
    tb = np.concatenate([12.4 + t * (1 + 25e-6), [70.1]])
    ia, ib = match_onsets(ta, tb, guess_s=12.0, window_s=3.0)
    assert len(ia) == 14 and np.allclose(np.sort(tb)[ib] - np.sort(ta)[ia], 12.4, atol=5e-3)
    with pytest.raises(ClockTieError):
        match_onsets(np.array([1.0, 2.0, 3.0]), np.array([500.0, 900.0]), guess_s=0.0, window_s=1.0)


def test_t2_and_t11_small():
    t2 = checks.check_sound_tie(n=80)[0]
    assert t2.status == "PASS" and t2.numbers["worst_ms_median"] <= 3.0 and 0.7 <= t2.numbers["z_sd"] <= 1.4
    t11, t12, t13 = checks.check_claps(n=80)
    assert t11.status == "PASS" and t11.numbers["offset_ms_median"] <= 0.3 and t11.numbers["drift_ppm_median"] <= 5.0
    assert t12.status == t13.status == "REPORT" and "not built" in t12.value
