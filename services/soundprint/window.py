"""Cut the short window around a hit's racket onset, and refuse the wall sound. Owner: aryan.

The window runs from 2 ms before the racket onset to 40 ms after it (core.WINDOW_BEFORE_S, WINDOW_AFTER_S).
The onset always comes from the repo's own sound analysis: an acoustic.events Hit's racket event (MOCK clips),
or a hit-table row's t_contact_s, which measure.build took from that same racket event (real clips). Only a hit
whose racket sound was paired with a wall sound is used. soundprint never searches for sounds itself.

The wall sound is never used. A window asked for at an event labelled anything but "racket", at a hit's wall
event, or at a time within 1 ms of a row's t_wall_s is refused with WallSoundError.

Court noise for the spectral subtraction in features.py comes from up to two stretches of the same length just
before the window (from 130 ms to 6 ms before the onset), never from after it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from acoustic.audio import Audio
from acoustic.events import Event, Hit
from coach.hits import finite
from soundprint.core import NOISE_BEFORE_S, WALL_MATCH_S, WINDOW_AFTER_S, WINDOW_BEFORE_S, SoundprintError
from soundprint.core import WallSoundError


@dataclass(frozen=True)
class Window:
    """The racket sound around one onset, plus the court noise just before it."""

    x: np.ndarray  # samples from onset - 2 ms to onset + 40 ms
    rate: int
    t_onset_s: float  # the racket onset on the clip's audio clock
    noise: tuple[np.ndarray, ...] = field(default_factory=tuple)  # 0 to 2 stretches of len(x) before the window
    rise_ms: float = float("nan")  # the repo's onset rise time (acoustic.onsets.Onset.rise_ms), NaN if unknown
    source: str = ""

    @property
    def onset_index(self) -> int:
        return int(round(WINDOW_BEFORE_S * self.rate))


def window_length(rate: int) -> int:
    return int(round((WINDOW_BEFORE_S + WINDOW_AFTER_S) * rate))


def cut(samples: np.ndarray, rate: int, t_onset_s: float, rise_ms: float = float("nan"), source: str = "") -> Window:
    """The window at t_onset_s (seconds on the clip's clock). Raises SoundprintError when it runs off the clip."""
    if not (isinstance(t_onset_s, (int, float)) and math.isfinite(float(t_onset_s))):
        raise SoundprintError(f"{source or 'clip'}: the racket onset time {t_onset_s!r} is not a number")
    n = window_length(rate)
    a = int(round((float(t_onset_s) - WINDOW_BEFORE_S) * rate))
    if a < 0 or a + n > len(samples):
        raise SoundprintError(f"{source or 'clip'}: the window {1000 * WINDOW_BEFORE_S:.0f} ms before to "
                              f"{1000 * WINDOW_AFTER_S:.0f} ms after the onset at {t_onset_s:.3f} s runs off the clip "
                              f"({len(samples) / rate:.3f} s long). Use a hit further from the clip's ends")
    x = np.asarray(samples[a : a + n], dtype=float)
    end = int(round((float(t_onset_s) - NOISE_BEFORE_S[1]) * rate))
    first = int(round((float(t_onset_s) - NOISE_BEFORE_S[0]) * rate))
    noise = []
    while end - n >= max(0, first) and len(noise) < 2:
        noise.append(np.asarray(samples[end - n : end], dtype=float))
        end -= n
    return Window(x=x, rate=rate, t_onset_s=float(t_onset_s), noise=tuple(noise), rise_ms=float(rise_ms),
                  source=source)


def from_event(audio: Audio, event: Event) -> Window:
    """The window at an acoustic.events racket event. Any other label (the wall sound above all) is refused."""
    if event.label != "racket":
        what = "the ball on the front wall" if event.label == "wall" else "not a racket sound"
        raise WallSoundError(f"the sound at {event.t:.4f} s is labelled {event.label!r} ({what}). soundprint reads "
                             "the racket sound only: pass the hit's racket event")
    return cut(audio.samples, audio.rate, event.t, event.onset.rise_ms, audio.source)


def from_hit(audio: Audio, hit: Hit, use: Event | None = None) -> Window:
    """The window at a Hit's racket onset. The hit must be paired with a wall sound; `use` (for checks) may name the
    event to cut at, and anything but the hit's own racket event is refused."""
    event = hit.racket if use is None else use
    if hit.wall is not None and event is hit.wall:
        raise WallSoundError(f"the sound at {event.t:.4f} s is this hit's wall sound. soundprint reads the racket "
                             "sound only")
    if event is not hit.racket:
        raise WallSoundError(f"the sound at {event.t:.4f} s is not this hit's racket sound ({hit.racket.t:.4f} s)")
    if hit.wall is None:
        raise SoundprintError(f"the racket sound at {hit.racket.t:.4f} s has no wall sound paired with it, so it is "
                              "not used: soundprint reads paired racket sounds only")
    return from_event(audio, event)


def row_onset(row: dict[str, Any], t_s: float | None = None) -> float:
    """The racket onset of a hit-table row: its t_contact_s. A time within 1 ms of the row's t_wall_s is refused, and
    so is a row with no paired wall sound. `t_s` (for checks) asks for another time and goes through the same test."""
    t_contact = finite(row.get("t_contact_s"))
    t_wall = finite(row.get("t_wall_s"))
    hid = row.get("hit_id")
    if t_contact is None:
        raise SoundprintError(f"hit {hid}: no t_contact_s in the hit table, so there is no racket onset to cut at")
    t = t_contact if t_s is None else finite(t_s)
    if t is None:
        raise SoundprintError(f"hit {hid}: the asked-for time {t_s!r} is not a number")
    if t_wall is None:
        raise SoundprintError(f"hit {hid}: no t_wall_s, so its racket sound was not paired with a wall sound. "
                              "soundprint reads paired racket sounds only")
    if abs(t - t_wall) <= WALL_MATCH_S:
        raise WallSoundError(f"hit {hid}: {t:.4f} s is the wall sound (t_wall_s {t_wall:.4f} s). soundprint reads "
                             "the racket sound only")
    if abs(t - t_contact) > WALL_MATCH_S:
        raise WallSoundError(f"hit {hid}: {t:.4f} s is not the paired racket onset (t_contact_s {t_contact:.4f} s)")
    return t_contact


def from_row(audio: Audio, row: dict[str, Any], t_s: float | None = None) -> Window:
    """The window at a hit-table row's paired racket onset (see row_onset)."""
    return cut(audio.samples, audio.rate, row_onset(row, t_s), source=f"{audio.source} hit {row.get('hit_id')}")


__all__ = ["Window", "cut", "from_event", "from_hit", "from_row", "row_onset", "window_length"]
