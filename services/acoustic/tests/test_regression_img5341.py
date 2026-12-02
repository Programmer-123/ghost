"""Regression on the 14 Nov court audio IMG_5341 (skipped when the file is not here).

The truth comes from the clip's video (acoustic/clip_truth.py): 47 drives, each fed with
taps, so the feed type is "tap". An earlier list of "19 loud hits" held only some of the
drives, and its 166.9 s is the bounce before the drive at 167.3 s, not a drive.

From the sound alone, all 47 drives are clean hits and no drive is ever a feed. Some ball
handling still sounds like a drive with no wall sound and a feed before it. Only the watch
(the arm isn't swinging) or the video can take those out, so the count of clean hits that
are not drives is held to a ceiling here, not to zero.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from acoustic.audio import load_audio
from acoustic.clip_truth import IMG_5341_DRIVES_S, IMG_5341_FEED_BOUNCES_S, TOL_S, is_drive
from acoustic.events import hits_from_events, label_events
from acoustic.onsets import onsets

WAV = Path(__file__).resolve().parents[3] / "data" / "raw" / "audio" / "IMG_5341.wav"
DRIVES_S = list(IMG_5341_DRIVES_S)
FEED_BOUNCES_S = list(IMG_5341_FEED_BOUNCES_S)
MAX_CLEAN_NOT_DRIVES = 9  # tap session, sound only: ball handling the sound can't tell from a drive
FLAGS = ("possible_feed", "unconfirmed", "not_swinging")


@pytest.fixture(scope="module")
def audio():
    if not WAV.exists():
        pytest.skip("IMG_5341.wav not in data/raw/audio")
    return load_audio(WAV)


@pytest.fixture(scope="module", params=["tap", None], ids=["feed tap", "feed not given"])
def events(request, audio):
    return label_events(onsets(audio), audio=audio, feed=request.param)


def _near(items, t):
    return min(items, key=lambda e: abs(e.t - t))


def _clean(hit) -> bool:
    return not any(hit.racket.info.get(k) for k in FLAGS)


def test_there_are_47_drives_on_the_video():
    assert len(DRIVES_S) == 47 and np.all(np.diff(DRIVES_S) > 6.0)


def test_every_drive_is_a_clean_hit(events):
    hits = hits_from_events(events)
    for t in DRIVES_S:
        h = min(hits, key=lambda h: abs(h.racket.t - t))
        assert abs(h.racket.t - t) < TOL_S, t
        assert _clean(h), (t, h.racket.basis)


def test_no_feed_is_a_drive(events):
    feeds = [e for e in events if e.label == "feed"]
    assert len(feeds) >= 100
    assert not any(is_drive(e.t) for e in feeds)


def test_the_bounce_before_a_drive_is_never_a_clean_hit(events):
    for t in FEED_BOUNCES_S:
        e = _near(events, t)
        assert abs(e.t - t) < TOL_S
        assert e.label == "feed" or (e.label == "racket" and e.info.get("possible_feed")), (t, e.label, e.basis)


def test_clean_hits_that_are_not_drives_stay_few(audio):
    events = label_events(onsets(audio), audio=audio, feed="tap")
    clean = [h for h in hits_from_events(events) if _clean(h)]
    others = [round(h.racket.t, 2) for h in clean if not is_drive(h.racket.t)]
    assert len(clean) - len(others) == 47
    assert len(others) <= MAX_CLEAN_NOT_DRIVES, others


def test_drives_with_a_second_sound(events):
    hits = hits_from_events(events)
    gaps = [min(hits, key=lambda h: abs(h.racket.t - t)).gap_s for t in DRIVES_S]
    found = [g for g in gaps if g is not None]
    assert len(found) >= 18
    assert 0.100 <= float(np.median(found)) <= 0.140


def test_hit_at_4min52_gap(events):
    h = min(hits_from_events(events), key=lambda h: abs(h.racket.t - 292.1))
    assert 1000 * h.gap_s == pytest.approx(122.0, abs=2.0)
