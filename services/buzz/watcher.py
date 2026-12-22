"""The live swing watcher: the Python reference that BuzzCore.swift follows line by line. Owner: aryan.

It reads one thing, the total acceleration s = user acceleration + gravity, in g, at about 100 samples a second.
That is what a plain accelerometer gives, and it is the only signal ever recorded from aryan's watch on court (three
Sensor Logger recordings, 11 Dec 2026, 52 swings). So the rule below was set on real swings, not on a simulator.
The gyroscope is not used, because no real watch gyroscope recording exists yet.

What those 52 swings look like, contact at 0 (medians of |s|, MEASURED):

    -600 to -400 ms   1.0 g    racket back, wrist still, held the same way every time
    -350 to -250 ms   0.6 g    the arm starts to drop
    -200 ms           1.9 g    forward swing
    -100 ms           7.6 g
     -50 ms          20   g

The rule, per sample i (time t, seconds on the watch's uptime):
  mean10   the mean of the last 10 samples of s: which way up the wrist is
  jump     |s[i] - s[i-1]|
  contact  the first sample with jump >= 3 g and some |s| > 6 g in the 15 samples before it opens a search; the
           largest jump over that sample and the next 20 is the contact, known 20 samples later. None within 50
           samples after a contact.
  learn    until 8 contacts are in: for each, the mean of s from 60 to 41 samples before contact. The racket-back
           position is the median of the 8, axis by axis, and at least 5 must lie within 0.35 g of it. If not, the
           oldest is dropped and it goes on learning.
  ready    |mean10 - position| <= 0.35 g for 5 samples running: the racket is back. One per swing: the next needs
           the wrist out of the position for 30 samples running (after a contact or a wait that ran out).
  swing    after ready, |s| >= 2.5 g for 2 samples running: the forward swing has started.
  contact  after ready, closes the swing. 2.5 s without one closes it as "no contact".
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

Vec = tuple[float, float, float]

MEAN_N = 10
JUMP_G = 3.0
BEFORE_N, BEFORE_G = 15, 6.0
SEARCH_N = 20
REFRACTORY_N = 50
LEARN_K, LEARN_FROM, LEARN_TO, LEARN_CLOSE = 8, 60, 41, 5
NEAR_G = 0.35
HOLD_N = 5
LEAVE_N = 30
SWING_G, SWING_N = 2.5, 2
WAIT_S = 2.5
KEEP = LEARN_FROM + SEARCH_N + 2  # samples of s the learning step can still need when a contact is known

READY, SWING, CONTACT, NO_CONTACT, LEARNED, LEARN_HIT = "ready", "swing", "contact", "no_contact", "learned", "learn_hit"


@dataclass(frozen=True)
class Event:
    kind: str
    t: float  # when it happened (for a contact: the contact's own sample, not the one that decided it)


def _len(v: Vec) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mean(vs: list[Vec]) -> Vec:
    x = y = z = 0.0
    for v in vs:
        x += v[0]
        y += v[1]
        z += v[2]
    n = float(len(vs))
    return (x / n, y / n, z / n)


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2.0


@dataclass
class Watcher:
    pose: Vec | None = None  # the racket-back position; None = learn it first
    learned: list[Vec] = field(default_factory=list)
    _s: deque = field(default_factory=lambda: deque(maxlen=KEEP))  # (t, s, |s|)
    _best: tuple[float, int, float] | None = None  # the open search: largest jump, samples since it, its time
    _left: int = 0
    _since_contact: int = REFRACTORY_N
    _hold: int = 0
    _away: int = LEAVE_N
    _fast: int = 0
    _ready_t: float | None = None
    _swung: bool = False

    def push(self, t: float, s: Vec) -> list[Event]:
        out: list[Event] = []
        mag = _len(s)
        jump = _len(_sub(s, self._s[-1][1])) if self._s else 0.0
        before = max((m for _, _, m in list(self._s)[-BEFORE_N:]), default=0.0)
        self._s.append((t, s, mag))
        self._since_contact += 1

        contact = self._contact(t, jump, before)
        if self.pose is None:
            if contact is not None:
                self._learn(contact, out)
            return out

        if contact is not None and self._ready_t is not None and contact[1] >= self._ready_t:
            if not self._swung:
                out.append(Event(SWING, contact[1]))  # never seen on a real swing; keeps the order of events
            out.append(Event(CONTACT, contact[1]))
            self._close()
        elif self._ready_t is not None and t - self._ready_t > WAIT_S and self._best is None:
            out.append(Event(NO_CONTACT, t))
            self._close()

        if self._ready_t is not None and not self._swung:
            self._fast = self._fast + 1 if mag >= SWING_G else 0
            if self._fast >= SWING_N:
                self._swung = True
                out.append(Event(SWING, t))

        if len(self._s) >= MEAN_N:
            near = _len(_sub(_mean([v for _, v, _ in list(self._s)[-MEAN_N:]]), self.pose)) <= NEAR_G
            if near:
                self._hold += 1
                if self._hold >= HOLD_N and self._ready_t is None and self._away >= LEAVE_N:
                    self._ready_t, self._swung, self._fast, self._away = t, False, 0, 0
                    out.append(Event(READY, t))
                elif self._ready_t is None and self._away < LEAVE_N:
                    self._away = 0
            else:
                self._hold = 0
                if self._ready_t is None and self._away < LEAVE_N:
                    self._away += 1
        return out

    def _close(self) -> None:
        self._ready_t = None
        self._hold = 0
        self._away = 0

    def _contact(self, t: float, jump: float, before: float) -> tuple[int, float] | None:
        """(samples since the contact, its time), once: SEARCH_N samples after the search opened."""
        if self._best is None:
            if jump >= JUMP_G and before > BEFORE_G and self._since_contact > REFRACTORY_N:
                self._best, self._left = (jump, 0, t), SEARCH_N
            return None
        j, ago, at = self._best
        self._best = (jump, 0, t) if jump > j else (j, ago + 1, at)
        self._left -= 1
        if self._left > 0:
            return None
        _, ago, at = self._best
        self._best = None
        self._since_contact = ago
        return ago, at

    def _learn(self, contact: tuple[int, float], out: list[Event]) -> None:
        end = len(self._s) - 1 - contact[0]  # the contact's place in the buffer
        if end - LEARN_FROM < 0:
            return
        rows = list(self._s)[end - LEARN_FROM:end - LEARN_TO + 1]
        self.learned.append(_mean([v for _, v, _ in rows]))
        out.append(Event(LEARN_HIT, contact[1]))
        if len(self.learned) < LEARN_K:
            return
        pose = (_median([v[0] for v in self.learned]), _median([v[1] for v in self.learned]),
                _median([v[2] for v in self.learned]))
        if sum(1 for v in self.learned if _len(_sub(v, pose)) <= NEAR_G) >= LEARN_CLOSE:
            self.pose = pose
            self._away = 0
            out.append(Event(LEARNED, contact[1]))
        else:
            self.learned.pop(0)


def run(t, s, pose: Vec | None = None) -> tuple[list[Event], Vec | None]:
    """The watcher over a whole recording."""
    w = Watcher(pose=pose)
    out: list[Event] = []
    for ti, v in zip(t, s):
        out += w.push(float(ti), (float(v[0]), float(v[1]), float(v[2])))
    return out, w.pose
