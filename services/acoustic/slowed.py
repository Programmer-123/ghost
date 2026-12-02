"""Refuse slowed-down slow-motion audio.

When the Photos app or AirDrop hands over a slow-motion clip as a "render", its sound
is stretched in time by the slow-motion factor (4x for the 15 Nov footage). Every gap
between sounds is then 4x too long, so timing from it is wrong.

The check looks at the impacts themselves. In real-time audio a racket or wall impact
is broadband: in the 8 ms after its onset the 5 to 7.5 kHz band is only about 10 to
17 dB below the 1 to 3 kHz band. A stretched render moves all of that down by two
octaves, leaving the high band about 40 to 50 dB below. Measured on the 14 Nov
hackathon audio (median over the strong impacts of each file, 16 kHz copies; "render"
means the file was written at 10:48 to 10:53, long after it was filmed, i.e. exported):

    filmed and written at once   IMG_5339 -14.4, IMG_5340 -11.0, IMG_5341 -10.8,
                                 IMG_5342 -13.1, IMG_2108 -17.1 dB
    exported renders             IMG_2109 -49.0, IMG_2111 -37.6, IMG_2113 -43.2,
                                 IMG_2115 -51.8, IMG_2116 -50.0 dB
    short clips, unclear         IMG_2110 -22.0, IMG_2112 -35.8, IMG_2114 -36.0 dB
                                 (only 5 or 6 impacts each)

The threshold is -30 dB: every known real-time file passes with 13 dB to spare and
every known render is refused. A file in between is refused rather than trusted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from acoustic.audio import MIN_SAMPLE_RATE_HZ, Audio, SlowedAudioError
from acoustic.onsets import onsets

HIGH_BAND_HZ = (5000.0, 7500.0)
MID_BAND_HZ = (1000.0, 3000.0)
WINDOW_S = 0.008
MIN_SCORE_DB = 15.0
MIN_IMPACTS = 3
SLOWED_THRESHOLD_DB = -30.0


def impact_high_vs_mid_db(audio: Audio) -> tuple[float, int]:
    """Median over strong impacts of high-band energy relative to mid-band energy (dB), and the count."""
    if audio.rate < MIN_SAMPLE_RATE_HZ:
        raise SlowedAudioError(
            f"{Path(audio.source).name}: sample rate {audio.rate} Hz is too low to check for slowed audio "
            f"(need at least {MIN_SAMPLE_RATE_HZ} Hz)"
        )
    strong = [o for o in onsets(audio) if o.score_db >= MIN_SCORE_DB]
    n = int(WINDOW_S * audio.rate)
    nfft = 1 << max(8, int(np.ceil(np.log2(n))))
    fr = np.fft.rfftfreq(nfft, 1.0 / audio.rate)
    hi = (fr >= HIGH_BAND_HZ[0]) & (fr < min(HIGH_BAND_HZ[1], 0.49 * audio.rate))
    mid = (fr >= MID_BAND_HZ[0]) & (fr < MID_BAND_HZ[1])
    win = np.hanning(n)
    ratios = []
    for o in strong:
        i = int(o.t * audio.rate)
        seg = audio.samples[i : i + n]
        if len(seg) < n:
            continue
        spec = np.abs(np.fft.rfft(seg * win, nfft)) ** 2
        ratios.append(10 * np.log10((spec[hi].sum() + 1e-30) / (spec[mid].sum() + 1e-30)))
    if not ratios:
        return float("nan"), 0
    return float(np.median(ratios)), len(ratios)


def assert_real_time(audio: Audio) -> float:
    """Raise SlowedAudioError when the impacts have no high-frequency content. Returns the ratio in dB."""
    ratio, count = impact_high_vs_mid_db(audio)
    name = Path(audio.source).name
    if count < MIN_IMPACTS:
        raise SlowedAudioError(
            f"{name}: only {count} sharp impacts found, too few to check that the sound is real time. "
            f"Refusing rather than guessing."
        )
    if ratio < SLOWED_THRESHOLD_DB:
        raise SlowedAudioError(
            f"{name} looks like slowed-down slow-motion audio: its impacts have almost nothing above 5 kHz "
            f"({ratio:.1f} dB against the 1 to 3 kHz band; real-time impacts sit near -10 to -17 dB). "
            f"Every gap would be wrong by the slow-motion factor. Move the original file from the phone by "
            f"cable with Image Capture, or record with GhostCapture."
        )
    return ratio
