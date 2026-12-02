"""The onset detector recovers known impact times in synthetic court audio (MOCK data)."""

from __future__ import annotations

import numpy as np
import pytest

from acoustic.onsets import onsets
from acoustic.synth import court_audio

TRUTH = list(np.arange(0.5, 10.0, 0.731))


def _errors_ms(found, truth):
    t = np.array([o.t for o in found])
    return np.array([1000 * (t[np.argmin(np.abs(t - x))] - x) for x in truth])


@pytest.mark.parametrize("rate", [48000, 16000])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_recovers_impacts_within_half_a_millisecond(rate, seed):
    audio = court_audio(TRUTH, rate=rate, seed=seed)
    found = onsets(audio)
    assert len(found) == len(TRUTH)
    assert np.abs(_errors_ms(found, TRUTH)).max() < 0.5


def test_works_in_heavier_noise_and_reverb():
    audio = court_audio(TRUTH, rate=48000, seed=7, noise=0.02, tail_level=0.4)
    found = onsets(audio)
    assert len(found) == len(TRUTH)
    assert np.abs(_errors_ms(found, TRUTH)).max() < 0.5


def test_quiet_room_has_no_onsets():
    audio = court_audio([], duration_s=5.0, rate=48000, seed=3)
    assert onsets(audio) == []


def test_uncertainty_is_reported_and_small_for_clean_hits():
    found = onsets(court_audio(TRUTH, rate=48000, seed=0))
    assert all(0 < o.unc_s < 0.002 for o in found)
    assert all(o.score_db > 9 for o in found)


def test_time_range_restricts_the_search():
    audio = court_audio(TRUTH, rate=48000, seed=0)
    found = onsets(audio, t_range=(2.0, 4.0))
    assert [round(o.t, 2) for o in found] == [round(x, 2) for x in TRUTH if 2.02 < x < 4.0]
