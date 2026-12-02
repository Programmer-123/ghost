"""Synthetic court audio with known impact times, for tests and for checking the detector.

Each impact is a broadband burst with a sharp attack (about 0.3 ms) and a fast decay,
followed by a reverberant tail (decaying noise, like a squash court's echo), on top of
background noise. MOCK data: never shown as a recording.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from acoustic.audio import Audio

# Real impacts roll off above about 8 kHz (and phone microphones too). Without this the
# synthetic bursts would be white up to the Nyquist frequency, which real sound never is.
ROLLOFF_HZ = 8000.0


def impact(rate: int, rng: np.random.Generator, level: float = 1.0, attack_s: float = 0.0003,
           decay_s: float = 0.004, tail_level: float = 0.15, tail_s: float = 0.15) -> np.ndarray:
    n = int(rate * max(0.6, 5 * tail_s))
    t = np.arange(n) / rate
    attack = np.clip(t / attack_s, 0.0, 1.0)
    sos = butter(4, min(ROLLOFF_HZ, 0.45 * rate), btype="low", fs=rate, output="sos")
    burst = sosfilt(sos, rng.normal(0, 1, n)) * attack * np.exp(-t / decay_s)
    tail = sosfilt(sos, rng.normal(0, 1, n)) * attack * tail_level * np.exp(-t / tail_s)
    return level * (burst + tail)


def court_audio(
    times_s: list[float],
    levels: list[float] | None = None,
    duration_s: float | None = None,
    rate: int = 48000,
    noise: float = 0.003,
    seed: int = 0,
    tail_level: float = 0.15,
) -> Audio:
    rng = np.random.default_rng(seed)
    duration_s = duration_s or (max(times_s) + 1.0)
    sos = butter(4, min(ROLLOFF_HZ, 0.45 * rate), btype="low", fs=rate, output="sos")
    x = sosfilt(sos, rng.normal(0, noise, int(duration_s * rate)))
    levels = levels or [0.3] * len(times_s)
    for t0, lv in zip(times_s, levels):
        i = int(round(t0 * rate))
        burst = impact(rate, rng, level=lv, tail_level=tail_level)
        j = min(len(x), i + len(burst))
        x[i:j] += burst[: j - i]
    return Audio(samples=x, rate=rate, source="synthetic (MOCK)", original_rate=rate)


def drive_session(n_hits: int = 10, gap_s: float = 0.122, spacing_s: float = 2.5, rate: int = 48000,
                  seed: int = 0, jitter_s: float = 0.3, claps: int = 3) -> tuple[Audio, dict]:
    """Claps, then racket + wall pairs, then claps. Returns the audio and the true times."""
    rng = np.random.default_rng(seed)
    t, times, levels = 0.5, [], []
    truth: dict = {"clap": [], "racket": [], "wall": []}
    for _ in range(claps):
        truth["clap"].append(t)
        times.append(t); levels.append(0.25)
        t += 0.45
    t += 1.5
    for _ in range(n_hits):
        g = gap_s + rng.normal(0, 0.01)
        truth["racket"].append(t); truth["wall"].append(t + g)
        times += [t, t + g]; levels += [0.4, 0.3]
        t += spacing_s + rng.uniform(-jitter_s, jitter_s)
    t += 0.5
    for _ in range(claps):
        truth["clap"].append(t)
        times.append(t); levels.append(0.25)
        t += 0.45
    audio = court_audio(times, levels, duration_s=t + 1.0, rate=rate, seed=seed + 1)
    return audio, truth
