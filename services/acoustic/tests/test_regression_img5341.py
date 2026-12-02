"""Regression on the 14 Nov court audio IMG_5341 (skipped when the file is not here).

An earlier analysis found 19 loud hits in this file; in 17 of them a second sound of
similar loudness followed 78 to 147 ms later (median 122 ms). The detector must find
most of those again.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from acoustic.audio import load_audio
from acoustic.events import hits_from_events, label_events
from acoustic.onsets import onsets

WAV = Path(__file__).resolve().parents[3] / "data" / "raw" / "audio" / "IMG_5341.wav"
LOUD_HITS_S = [11.0, 19.1, 56.0, 76.7, 121.5, 137.5, 159.8, 166.9, 187.2, 203.8, 210.9,
               226.5, 234.6, 247.6, 261.9, 270.5, 277.7, 292.1, 376.2]


@pytest.fixture(scope="module")
def hits():
    if not WAV.exists():
        pytest.skip("IMG_5341.wav not in data/raw/audio")
    audio = load_audio(WAV)
    return hits_from_events(label_events(onsets(audio), audio=audio))


def _nearest(hits, t):
    return min(hits, key=lambda h: abs(h.racket.t - t))


def test_finds_the_loud_hits(hits):
    near = [_nearest(hits, t) for t in LOUD_HITS_S]
    assert all(abs(h.racket.t - t) < 0.06 for h, t in zip(near, LOUD_HITS_S))


def test_most_loud_hits_have_a_second_sound(hits):
    gaps = [_nearest(hits, t).gap_s for t in LOUD_HITS_S]
    found = [g for g in gaps if g is not None]
    assert len(found) >= 14
    assert 0.100 <= float(np.median(found)) <= 0.140


def test_hit_at_4min52_gap(hits):
    assert 1000 * _nearest(hits, 292.1).gap_s == pytest.approx(122.0, abs=2.0)
