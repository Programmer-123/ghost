"""Slowed-down slow-motion audio is refused with a clear message, never used."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.signal import resample_poly

from acoustic.audio import Audio, SlowedAudioError, load_audio
from acoustic.slowed import assert_real_time
from acoustic.synth import drive_session

AUDIO_DIR = Path(__file__).resolve().parents[3] / "data" / "raw" / "audio"


def test_real_time_synthetic_passes():
    audio, _ = drive_session(rate=48000, seed=1)
    assert assert_real_time(audio) > -30


def test_four_times_slowed_synthetic_is_refused():
    audio, _ = drive_session(rate=48000, seed=1)
    # Stretch in time by 4 and play back at the same rate: what a slow-motion render does.
    stretched = resample_poly(audio.samples, 4, 1)
    slowed = Audio(samples=stretched, rate=audio.rate, source="slowed (MOCK)", original_rate=audio.rate)
    with pytest.raises(SlowedAudioError, match="slowed-down"):
        assert_real_time(slowed)


def test_too_low_sample_rate_is_refused():
    audio = Audio(samples=np.zeros(8000 * 5), rate=8000, source="phone call", original_rate=8000)
    with pytest.raises(SlowedAudioError, match="too low"):
        assert_real_time(audio)


def test_silence_is_refused_rather_than_trusted():
    audio = Audio(samples=np.random.default_rng(0).normal(0, 1e-3, 48000 * 3), rate=48000,
                  source="silence", original_rate=48000)
    with pytest.raises(SlowedAudioError, match="too few"):
        assert_real_time(audio)


@pytest.mark.parametrize("name", ["IMG_2115.wav", "IMG_2116.wav"])
def test_hackathon_renders_are_refused(name):
    path = AUDIO_DIR / name
    if not path.exists():
        pytest.skip(f"{name} not in data/raw/audio")
    with pytest.raises(SlowedAudioError):
        load_audio(path)


def test_hackathon_real_time_file_passes():
    path = AUDIO_DIR / "IMG_5341.wav"
    if not path.exists():
        pytest.skip("IMG_5341.wav not in data/raw/audio")
    assert load_audio(path).rate == 16000
