"""Features are ratios (loudness does not move them) and each one measures what its name says. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from soundprint import features as feat
from soundprint.core import SoundprintError
from soundprint.window import Window, window_length

RATE = 48000


def _window(x: np.ndarray, noise: tuple[np.ndarray, ...] = ()) -> Window:
    return Window(x=x, rate=RATE, t_onset_s=1.0, noise=noise, source="test")


def _ring(f: float, tau: float, n: int, amp: float = 1.0) -> np.ndarray:
    t = (np.arange(n) - int(0.002 * RATE)) / RATE
    return np.where(t >= 0, amp * np.exp(-np.maximum(t, 0) / tau) * np.sin(2 * np.pi * f * t), 0.0)


def test_a_louder_hit_gives_the_same_features_and_a_louder_loudness():
    n = window_length(RATE)
    rng = np.random.default_rng(900200)
    x = _ring(600, 0.008, n) + 0.5 * _ring(180, 0.03, n) + 0.05 * rng.normal(size=n)
    path = feat.SoundPath(distance_m=5.0)
    a, la = feat.features(_window(x), path)
    b, lb = feat.features(_window(10 * x), path)
    assert np.allclose(a, b, atol=1e-9)
    assert lb - la == pytest.approx(20.0, abs=1e-9)


def test_loudness_is_referred_to_five_metres():
    n = window_length(RATE)
    x = _ring(600, 0.008, n)
    _, near = feat.features(_window(x), feat.SoundPath(distance_m=2.5))
    _, far = feat.features(_window(x), feat.SoundPath(distance_m=10.0))
    assert far - near == pytest.approx(20 * np.log10(4.0), abs=0.05)  # the air loss adds a little at 10 m


def test_centroid_band_shares_and_flatness_read_a_tone_and_noise_correctly():
    n = window_length(RATE)
    tone = _ring(300, 0.05, n)
    f_tone, _ = feat.features(_window(tone), None)
    names = list(feat.FEATURES)
    assert np.exp(f_tone[names.index("log_centroid")]) == pytest.approx(300, rel=0.15)
    assert f_tone[names.index("frame_band")] > -0.05  # nearly all energy in 100 to 480 Hz
    noise = np.random.default_rng(900201).normal(size=n)
    f_noise, _ = feat.features(_window(noise), None)
    assert f_noise[names.index("log_flatness")] > f_tone[names.index("log_flatness")] + 2.0


def test_the_string_mode_ratio_reads_the_planted_ratio():
    n = window_length(RATE)
    names = list(feat.FEATURES)
    lo = _ring(600, 0.02, n) + 0.1 * _ring(600 * feat.MODE_RATIO, 0.02, n)
    hi = _ring(600, 0.02, n) + 1.0 * _ring(600 * feat.MODE_RATIO, 0.02, n)
    r_lo = feat.features(_window(lo), None)[0][names.index("mode_ratio")]
    r_hi = feat.features(_window(hi), None)[0][names.index("mode_ratio")]
    assert r_lo == pytest.approx(np.log10(0.01), abs=0.3)
    assert r_hi == pytest.approx(0.0, abs=0.3)


def test_the_decay_rate_of_a_ringing_mode_is_measured():
    n = window_length(RATE)
    names = list(feat.FEATURES)
    tau = 0.010  # amplitude: -8.69 dB per 10 ms in power, i.e. -0.869 dB/ms
    v = feat.features(_window(_ring(800, tau, n)), None)[0]
    assert v[names.index("string_decay")] == pytest.approx(-10 * np.log10(np.e) * 2 / (1000 * tau), rel=0.1)


def test_court_noise_before_the_window_is_subtracted():
    n = window_length(RATE)
    rng = np.random.default_rng(900202)
    clean = _ring(600, 0.008, n)
    noise = [0.02 * rng.normal(size=n) for _ in range(3)]
    with_noise = feat.features(_window(clean + noise[0], (noise[1], noise[2])), None)[0]
    without_sub = feat.features(_window(clean + noise[0], (noise[1], noise[2])), None, subtract_noise=False)[0]
    truth = feat.features(_window(clean), None)[0]
    names = list(feat.FEATURES)
    i = names.index("high_band")
    assert abs(with_noise[i] - truth[i]) < abs(without_sub[i] - truth[i])


def test_a_silent_window_is_refused():
    with pytest.raises(SoundprintError, match="silent"):
        feat.features(_window(np.zeros(window_length(RATE))), None)
    with pytest.raises(SoundprintError, match="distance"):
        feat.SoundPath(distance_m=0.0)
