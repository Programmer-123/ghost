"""Hearing the hit: the crack of a ball on strings near the box starts a radar read-out. Owner: aryan.

The microphone stream is cut into 2 ms steps. A hit is a step whose sharp part (the change from one sample to the
next, which drops wind and voices) jumps well above the last second, and above the level learned from the first three
hits whose ball the radar saw. Then the ear is shut for a moment, so one hit gives one trigger. A hit on the next
court, or at the far end, is quieter; if one still gets through, the radar sees no ball leaving and the shot is
logged as a no read.

Sound is late: 2.9 ms for every metre from the hit to the box, plus the time the sound card holds on to it.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterator

import numpy as np

from . import core

RATE = 48_000
STEP = 96  # 2 ms
SOUND_MPS = 343.0
JUMP_DB = 14.0  # above the last second's middle level
SHUT_S = 0.45  # the ear stays shut this long after a hit
CARD_S = 0.006  # what the sound card holds on to. ASSUMED until the bench check in COACHKIT.md


class Ear:
    """Feed it sound, it gives back when each hit came and how loud it was."""

    def __init__(self, floor_db: float = -45.0) -> None:
        self.floor_db = floor_db  # quieter than this is never a hit (dB of full scale), set by `learn`
        self.n = 0
        self._last = 0.0
        self._rest = np.zeros(0)
        self._past = np.full(500, -70.0)
        self._i = 0
        self._shut_until = 0

    @staticmethod
    def level_db(x: np.ndarray, before: float) -> float:
        d = np.diff(np.concatenate([[before], x]))
        return float(10.0 * np.log10(np.mean(d * d) + 1e-12))

    def feed(self, x: np.ndarray) -> list[tuple[int, float]]:
        """`x`: samples in -1 to 1. Returns (sample number since the start, level in dB) for each hit in it."""
        x = np.concatenate([self._rest, np.asarray(x, float)])
        hits = []
        whole = len(x) // STEP
        for k in range(whole):
            step = x[k * STEP:(k + 1) * STEP]
            lev = self.level_db(step, self._last)
            self._last = float(step[-1])
            usual = float(np.median(self._past))
            if lev > max(self.floor_db, usual + JUMP_DB) and self.n >= self._shut_until:
                hits.append((self.n, lev))
                self._shut_until = self.n + int(SHUT_S * RATE)
            self._past[self._i % len(self._past)] = lev
            self._i += 1
            self.n += STEP
        self._rest = x[whole * STEP:]
        return hits

    def learn(self, levels_db: list[float]) -> None:
        """Set the floor 10 dB under the quietest of a few test hits."""
        if len(levels_db) < 2:
            raise core.KitError("the box needs at least two test hits to learn how loud a hit is")
        self.floor_db = min(levels_db) - 10.0


def late_s(behind_m: float, card_s: float = CARD_S) -> float:
    """How long after the hit the trigger fires: the sound's flight, one step, and the sound card."""
    return behind_m / SOUND_MPS + STEP / RATE / 2.0 + card_s


def microphone(device: str = "default") -> Iterator[np.ndarray]:
    """The box's USB microphone through `arecord` (it comes with Raspberry Pi OS): blocks of about 2 ms."""
    cmd = ["arecord", "-q", "-D", device, "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(RATE),
           "--period-size", str(STEP), "--buffer-size", str(RATE)]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise core.KitError("arecord is not installed: run setup/install.sh on the box") from exc
    assert proc.stdout is not None
    try:
        while True:
            raw = proc.stdout.read(STEP * 2)
            if len(raw) < STEP * 2:
                err = proc.stderr.read().decode(errors="replace").strip() if proc.stderr else ""
                raise core.KitError(f"the microphone stopped ({err or 'no reason given'}): check its USB plug")
            yield np.frombuffer(raw, "<i2").astype(float) / 32768.0
    finally:
        proc.terminate()


def mock_sound(hits_s: list[float], loud_db: list[float], seconds: float, rng: np.random.Generator,
               wind_db: float = -38.0) -> np.ndarray:
    """MOCK court sound: low rumbling wind, a hiss, and a 4 ms crack at each hit."""
    n = int(seconds * RATE)
    slow = np.cumsum(rng.standard_normal(n))
    slow -= np.convolve(slow, np.ones(2400) / 2400.0, mode="same")
    x = 10 ** (wind_db / 20.0) * slow / max(float(np.std(slow)), 1e-9) + 10 ** (-66.0 / 20.0) * rng.standard_normal(n)
    for t0, lev in zip(hits_s, loud_db):
        k = int(t0 * RATE)
        m = min(int(0.03 * RATE), n - k)
        s = np.arange(m) / RATE
        x[k:k + m] += 10 ** (lev / 20.0) * np.exp(-s / 0.004) * rng.standard_normal(m)
    return np.clip(x, -1.0, 1.0)
