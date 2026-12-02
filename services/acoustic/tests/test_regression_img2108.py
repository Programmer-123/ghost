"""The bounce just before contact, on the 14 Nov court audio IMG_2108 (skipped when the file is not here).

Checked on the clip's video (2 Dec 2026): at 63.6 s and 170.2 s the ball bounces on the floor
just before the drive. The quiet bounce used to be read as the racket sound, the drive as its
wall sound, and the real wall sound as an extra hit with no wall.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from acoustic.audio import load_audio
from acoustic.clip_truth import IMG_2108_BOUNCE_BEFORE_CONTACT
from acoustic.events import hits_from_events, label_events
from acoustic.onsets import onsets

WAV = Path(__file__).resolve().parents[3] / "data" / "raw" / "audio" / "IMG_2108.wav"
CASES = IMG_2108_BOUNCE_BEFORE_CONTACT  # (bounce, drive, wall sound), from the video


@pytest.fixture(scope="module")
def audio():
    if not WAV.exists():
        pytest.skip("IMG_2108.wav not in data/raw/audio")
    return load_audio(WAV)


@pytest.mark.parametrize("feed", ["tap", None])
def test_the_bounce_before_contact_is_not_the_racket_sound(audio, feed):
    events = label_events(onsets(audio), audio=audio, feed=feed)
    hits = {round(h.racket.t, 2): h for h in hits_from_events(events)}
    for bounce, drive, wall in CASES:
        h = hits[round(drive, 2)]
        assert h.wall is not None and h.wall.t == pytest.approx(wall, abs=0.002)
        assert round(bounce, 2) not in hits and round(wall, 2) not in hits
        b = min(events, key=lambda e: abs(e.t - bounce))
        assert b.label == ("feed" if feed == "tap" else "floor") and b.info["rule"] == "bounce before contact"
