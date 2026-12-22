"""The registered design of the buzz test, fixed before any buzzed swing exists. Owner: aryan.

One swing, one draw. When the watch sees the racket go back and settle ("ready"), it takes the next line of a list
that was drawn before the first swing:

    early    buzz `delay_ms` (0 to 300) after ready. On aryan's 11 Dec swings ready came 0.6 to 1.1 s before
             contact, so this buzz leaves time to act on it.
    late     buzz the moment the forward swing starts, about 0.2 s before contact. A hand needs about 0.14 to
             0.19 s to change its path after a touch (docs/frontier/BUZZ.md has the papers), and the buzz itself
             takes time to start, so this one can't change the swing before contact. If the numbers before
             contact move anyway, the buzz is shaking the sensor, not the player.
    silent   no buzz. The watch logs everything else the same way.

The list is made of groups of 10 swings, each with 4 early, 4 silent and 2 late in a random order, so a warming ball
or a tiring arm falls on every kind alike. The watch logs its 64-bit seed. draws() makes the same list again, and
trials.py refuses a recording whose log does not match it.

The draw, so that Swift and Python agree to the bit: SplitMix64 from the seed; for each group, shuffle ARMS x COUNTS
by Fisher-Yates (i = 9 .. 1, j = next % (i + 1)), then draw 10 delays (next % 301 ms), one per swing.

The rule (analyse.py applies it):
  - Nothing is compared before MIN_SWINGS swings with a contact. Looking early and stopping when it looks good would
    find an effect that isn't there far more often than 1 time in 20.
  - The question is early against silent, on the five numbers in PRIMARY together, by one permutation test.
  - p < ALPHA: a buzz changes the swing. Otherwise DROP the idea.
Nothing here may be changed after a real result has been seen; a line added later says so in its own text.
"""

from __future__ import annotations

from dataclasses import dataclass

SCHEMA = "ghost-buzz/1"
EARLY, SILENT, LATE = "early", "silent", "late"
ARMS = (EARLY, SILENT, LATE)
COUNTS = (4, 4, 2)
GROUP = sum(COUNTS)
MAX_DELAY_MS = 300

MIN_SWINGS = 200  # aryan's own rule (16 Dec): drop it if nothing has changed in about 200 shots
ALPHA = 0.05
OVERLAP_SHARE = 0.10  # more early buzzes than this still shaking at contact means the shake could be the effect

# number -> (what it is, unit). All five are read from the watch's own motion, before contact.
PRIMARY: dict[str, tuple[str, str]] = {
    "peak_g": ("hardest pull on the wrist before contact", "g"),
    "peak_turn_dps": ("fastest turn of the forearm before contact", "deg/s"),
    "roll_turn_deg": ("how far the forearm rolls in the last 0.1 s", "deg"),
    "forward_ms": ("forward swing, start to contact", "ms"),
    "ready_ms": ("racket back to contact", "ms"),
}
# Reported, never part of the rule: the late buzz can only show up after contact.
AFTER: dict[str, tuple[str, str]] = {"follow_g": ("pull on the wrist 0.1 to 0.3 s after contact", "g")}

_MASK = (1 << 64) - 1


class SplitMix64:
    """The small, published generator (Steele, Lea and Flood 2014) both languages can write in five lines."""

    def __init__(self, seed: int):
        self.state = seed & _MASK

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        return z ^ (z >> 31)


@dataclass(frozen=True)
class Draw:
    index: int  # 0 for the recording's first ready
    group: int  # index // 10: the ten swings shuffled together
    arm: str
    delay_ms: int  # used by early only, drawn for every swing


def draws(seed: int, n: int) -> list[Draw]:
    """The first n lines of the list a seed gives."""
    rng = SplitMix64(seed)
    out: list[Draw] = []
    g = 0
    while len(out) < n:
        arms = [a for a, c in zip(ARMS, COUNTS) for _ in range(c)]
        for i in range(GROUP - 1, 0, -1):
            j = rng.next() % (i + 1)
            arms[i], arms[j] = arms[j], arms[i]
        delays = [rng.next() % (MAX_DELAY_MS + 1) for _ in range(GROUP)]
        out += [Draw(g * GROUP + k, g, arms[k], delays[k]) for k in range(GROUP)]
        g += 1
    return out[:n]
