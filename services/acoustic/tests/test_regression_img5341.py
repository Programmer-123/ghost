"""Regression on the 14 Nov court audio IMG_5341 (skipped when the file is not here).

An earlier analysis found 19 loud hits in this file; in 17 of them a second sound of
similar loudness followed 78 to 147 ms later (median 122 ms). The detector must find
most of those again.

aryan taps the ball up to himself before most drives in this session (about three softer
sounds over 2 s, rising in loudness, then the drive). Those taps must come out as feeds
and never take a drive with them.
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
def events():
    if not WAV.exists():
        pytest.skip("IMG_5341.wav not in data/raw/audio")
    audio = load_audio(WAV)
    return label_events(onsets(audio), audio=audio)


@pytest.fixture(scope="module")
def hits(events):
    return hits_from_events(events)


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


def test_the_feed_taps_never_take_a_loud_hit(events):
    racket = [e for e in events if e.label == "racket"]
    near = {t: min(racket, key=lambda e: abs(e.t - t)) for t in LOUD_HITS_S}
    assert all(abs(e.t - t) < 0.06 for t, e in near.items())
    # 166.9 s is flagged, not dropped: the sound 0.4 s after it is 4.9 dB louder and no wall sound was found.
    flagged = {t for t, e in near.items() if e.info.get("possible_feed")}
    assert flagged <= {166.9}
    feeds = [e for e in events if e.label == "feed"]
    assert len(feeds) >= 100
    assert all(e.info["quieter_by_db"] >= 6.0 and e.info["rule"] == "sound" for e in feeds)
