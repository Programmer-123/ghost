"""Measure the racket sound's spectrum in one window, normalised for loudness and the phone's distance. Owner: aryan.

Pure functions on arrays (numpy and scipy only). For one window (window.Window):

1. Power spectrum. The window is tapered over its last 10% only (the start is the quiet 2 ms before the onset)
   and zero-padded to 4096 points (11.7 Hz bins at 48 kHz). The court noise's spectrum, from the stretches just
   before the window, is subtracted (floored at 0.1% of the hit's own power in each bin).
2. Distance (geometry). Air absorbs high frequencies a little over the phone's d metres; that loss (an ASSUMED
   power law close to ISO 9613-1 at 20 C and 50% humidity, 0.05 dB/m at 8 kHz) is added back. A correction for
   the floor's echo (the straight and floor paths interfering) was tried on development seeds and dropped: in a
   court the window is mostly reverberation, which the floor echo does not colour, so dividing the whole spectrum
   by the straight path's comb added error (see docs/frontier/SOUNDPRINT.md).
3. Loudness. Every spectral feature below is a ratio, so it does not change when the sound is louder or
   quieter. The hit's loudness, referred to 5 m, is returned beside them as
       L = 10 log10(energy in 80 Hz to 8 kHz) + 20 log10(d / 5 m),
   and model.py removes what loudness explains of each feature, with a line fitted on training hits only.
4. Features (FEATURES): log spectral centroid; log 85% roll-off; log10 share of energy in the frame band
   (100 to 480 Hz), the string band (480 to 1500 Hz) and the high band (1.5 to 8 kHz); log spectral flatness;
   log10 ratio of the first two string modes (the strongest peak f1 in 450 to 900 Hz, and 1.593 f1, the ratio of
   a round membrane's (1,1) and (0,1) modes, each summed over +-6%); the decay rate (dB per ms) of the frame band
   and of the string band from 2 to 38 ms after the onset; and onset sharpness, the log10 share of the first
   20 ms's high-band energy that comes in the first 2 ms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from soundprint.core import REFERENCE_DISTANCE_M, SoundprintError
from soundprint.window import Window

NFFT = 4096
TAPER_SHARE = 0.10
SPECTRUM_HZ = (80.0, 8000.0)
FRAME_BAND_HZ = (100.0, 480.0)
STRING_BAND_HZ = (480.0, 1500.0)
HIGH_BAND_HZ = (1500.0, 8000.0)
STRING_SEARCH_HZ = (450.0, 900.0)
MODE_RATIO = 3.8317 / 2.4048  # round membrane: (1,1) over (0,1)
MODE_HALF_WIDTH = 0.06
ROLLOFF_SHARE = 0.85
DECAY_S = (0.002, 0.038)  # after the onset
DECAY_FRAME_S = 0.004
EARLY_S = (0.002, 0.020)
NOISE_FLOOR_SHARE = 1e-3
SOUND_SPEED_MPS = 343.0
FEATURES = ("log_centroid", "log_rolloff", "frame_band", "string_band", "high_band", "log_flatness", "mode_ratio",
            "frame_decay", "string_decay", "onset_sharpness")


@dataclass(frozen=True)
class SoundPath:
    """How far the sound travelled from the contact to the phone (straight line, metres), and that number's label."""

    distance_m: float
    label: str = "ASSUMED"  # STATED when the distance comes from session.yaml's tape-measured positions

    def __post_init__(self) -> None:
        if not (math.isfinite(self.distance_m) and self.distance_m > 0.5):
            raise SoundprintError(f"the phone's distance {self.distance_m!r} m is not a usable distance (over 0.5 m)")


def air_absorption_db_per_m(f_hz: np.ndarray) -> np.ndarray:
    """ASSUMED air absorption, dB per metre: 0.0016 (f / 1 kHz)^1.7, close to ISO 9613-1 at 20 C, 50% humidity."""
    return 1.6e-3 * (np.asarray(f_hz, dtype=float) / 1000.0) ** 1.7


def _taper(n: int) -> np.ndarray:
    w = np.ones(n)
    m = max(2, int(round(TAPER_SHARE * n)))
    w[n - m :] = 0.5 * (1.0 + np.cos(np.pi * np.arange(m) / (m - 1)))
    return w


def _power(x: np.ndarray, taper: np.ndarray) -> np.ndarray:
    return np.abs(np.fft.rfft(x * taper, NFFT)) ** 2


def noise_power(noise: tuple[np.ndarray, ...], taper: np.ndarray) -> np.ndarray | None:
    """Court noise's power spectrum from the stretches before the window. When two stretches differ by more than
    6 dB (another sound in one of them), the quieter one is used."""
    if not noise:
        return None
    powers = [_power(s, taper) for s in noise]
    if len(powers) == 1:
        return powers[0]
    e = [float(p.sum()) for p in powers]
    if max(e) > 4.0 * min(e):
        return powers[int(np.argmin(e))]
    return np.mean(powers, axis=0)


def spectrum(win: Window, path: SoundPath | None, subtract_noise: bool = True,
             geometry: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(frequencies in Hz, power) of the window, with noise subtracted and the sound path's colouring removed.
    geometry=False leaves out step 2 (used only to show what that step buys)."""
    taper = _taper(len(win.x))
    p = _power(win.x, taper)
    f = np.fft.rfftfreq(NFFT, 1.0 / win.rate)
    if subtract_noise:
        n = noise_power(win.noise, taper)
        if n is not None:
            p = np.maximum(p - n, NOISE_FLOOR_SHARE * p)
    if geometry and path is not None:
        p = p * 10.0 ** (air_absorption_db_per_m(f) * path.distance_m / 10.0)
    return f, p


def _band(f: np.ndarray, p: np.ndarray, band: tuple[float, float]) -> float:
    m = (f >= band[0]) & (f < band[1])
    return float(p[m].sum())


def _decay_db_per_ms(y: np.ndarray, rate: int, onset: int) -> float:
    n = int(round(DECAY_FRAME_S * rate))
    a = onset + int(round(DECAY_S[0] * rate))
    b = onset + int(round(DECAY_S[1] * rate))
    k = (b - a) // n
    if k < 3:
        raise SoundprintError("the window is too short to measure a decay")
    e = (y[a : a + k * n] ** 2).reshape(k, n).mean(axis=1)
    db = 10.0 * np.log10(e + 1e-30)
    t_ms = 1000.0 * (np.arange(k) + 0.5) * n / rate
    return float(np.polyfit(t_ms, db, 1)[0])


def _bandpass(x: np.ndarray, rate: int, band: tuple[float, float]) -> np.ndarray:
    sos = butter(2, [band[0], min(band[1], 0.45 * rate)], btype="band", fs=rate, output="sos")
    return sosfiltfilt(sos, x)


def features(win: Window, path: SoundPath | None, subtract_noise: bool = True,
             geometry: bool = True) -> tuple[np.ndarray, float]:
    """(the FEATURES vector, loudness L in dB referred to 5 m). Raises SoundprintError for a silent window."""
    f, p = spectrum(win, path, subtract_noise=subtract_noise, geometry=geometry)
    m = (f >= SPECTRUM_HZ[0]) & (f < SPECTRUM_HZ[1])
    fs, ps = f[m], p[m]
    total = float(ps.sum())
    if not (total > 0 and math.isfinite(total)):
        raise SoundprintError(f"{win.source or 'window'}: the window at {win.t_onset_s:.3f} s is silent")
    centroid = float((fs * ps).sum() / total)
    cum = np.cumsum(ps)
    rolloff = float(fs[min(int(np.searchsorted(cum, ROLLOFF_SHARE * total)), len(fs) - 1)])
    flat = float(np.exp(np.mean(np.log(ps + 1e-30))) / np.mean(ps))
    ms = (f >= STRING_SEARCH_HZ[0]) & (f < STRING_SEARCH_HZ[1])
    f1 = float(f[ms][int(np.argmax(p[ms]))])
    p1 = _band(f, p, (f1 * (1 - MODE_HALF_WIDTH), f1 * (1 + MODE_HALF_WIDTH)))
    f2 = MODE_RATIO * f1
    p2 = _band(f, p, (f2 * (1 - MODE_HALF_WIDTH), f2 * (1 + MODE_HALF_WIDTH)))
    onset = win.onset_index
    frame_decay = _decay_db_per_ms(_bandpass(win.x, win.rate, FRAME_BAND_HZ), win.rate, onset)
    string_decay = _decay_db_per_ms(_bandpass(win.x, win.rate, STRING_BAND_HZ), win.rate, onset)
    hi = _bandpass(win.x, win.rate, HIGH_BAND_HZ) ** 2
    e_first = float(hi[onset : onset + int(round(EARLY_S[0] * win.rate))].sum())
    e_all = float(hi[onset : onset + int(round(EARLY_S[1] * win.rate))].sum())
    tiny = 1e-12 * total
    vec = np.array([
        math.log(centroid),
        math.log(rolloff),
        math.log10(_band(f, p, FRAME_BAND_HZ) / total + 1e-12),
        math.log10(_band(f, p, STRING_BAND_HZ) / total + 1e-12),
        math.log10(_band(f, p, HIGH_BAND_HZ) / total + 1e-12),
        math.log(flat + 1e-30),
        math.log10((p2 + tiny) / (p1 + tiny)),
        frame_decay,
        string_decay,
        math.log10((e_first + 1e-30) / (e_all + 1e-30)),
    ])
    d = path.distance_m if (path is not None and geometry) else REFERENCE_DISTANCE_M
    loud = 10.0 * math.log10(total) + 20.0 * math.log10(d / REFERENCE_DISTANCE_M)
    return vec, float(loud)


__all__ = ["FEATURES", "SOUND_SPEED_MPS", "SoundPath", "air_absorption_db_per_m", "features", "noise_power",
           "spectrum"]
