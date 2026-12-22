"""Each ball's front-wall moment from the clip's own sound: one racket sound and its wall sound per ball. Owner: aryan.

Why sound, and why this way (BOXCOUNT.md, "Wall moments"). A plain iPhone clip has 48 kHz sound on the same clock as
its frames. The phone films the box, not the front wall, so the video cannot see the wall moment, and a pose run
(measure.build) is heavy and needs the player in view. Sound needs neither: acoustic's onset detector
(acoustic.onsets, imported unchanged) times every sharp sound to well under a millisecond. Which sound is the front
wall is the hard part. acoustic's own labelling (acoustic.events) was tried first on the MOCK box world and found 80
"hits" in 40 balls: in a box drill the fed ball's bounce comes 0.35 to 0.6 s before the drive, inside the 0.12 to
0.50 s that a ball from the back of the court takes to reach the front wall, so the feed bounce and the drive pair up
as a racket and a wall, and the chain slips. So here the pairs are chosen for the whole clip at once:

1. Onsets: acoustic.onsets.onsets on the clip's sound.
2. Candidate pairs (racket a, wall b): b - a inside the flight window (acoustic.events.flight_window, from the
   phone, the usual straight-drive hitting spot and the shot's wall target), a sharp enough to be a racket
   (acoustic's RACKET_MIN_SCORE_DB) and b not more than acoustic's WALL_MAX_LEVEL_DROP_DB quieter than a.
3. The pairs kept: loudest first (a pair's loudness is its quieter sound's level), each pair claims its ball's own
   sounds (LEAD_S before its racket sound to TAIL_S after its wall sound) and a later pair inside a claimed ball is
   not kept. So the racket and wall pair, the loudest pair of a ball, wins over the feed bounce and racket pair and
   over the floor and back wall pair. Then a pair whose racket sound is more than QUIET_DB quieter than the kept
   rackets' median is dropped (a stray pair of soft sounds). Each kept pair is one ball; its wall moment is the wall
   sound's onset. This needs balls at least LEAD_S + TAIL_S + the flight apart (about 3 s): a fed drill.
4. None silently dropped: every racket-loud sharp sound (within QUIET_DB of that median) that is not inside a kept
   ball's own sounds (LEAD_S before its racket to TAIL_S after its wall) is a ball too, NOT SEEN, "a racket-loud sound
   with no wall sound": a ball whose wall sound was not heard, or not a ball at all (a clap). The review page shows it
   and the reviewer can say it was not a ball.
The floor sound after each wall sound (acoustic's own rule: the first clearly quieter sound 0.15 to 1 s after it) is
passed to the finder as its soft prior on the bounce time; the finder drops it when the video disagrees.

Refusals: no sound track; sound slowed down (a Photos "render" of a Slo-mo clip: acoustic.audio's check); a sample
rate under acoustic's MIN_SAMPLE_RATE_HZ.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

QUIET_DB = 10.0  # a racket sound this much quieter than the median kept racket is not one. ASSUMED
LEAD_S, TAIL_S = 1.0, 1.5  # a ball's own sounds: feed before its racket; side wall, floor, back wall after. ASSUMED


class WallSoundError(ValueError):
    """A clip whose sound cannot give wall moments (no sound, slowed sound)."""


@dataclass
class BallSound:
    ball: int
    t_racket_s: float | None
    t_wall_s: float | None  # the wall sound's onset at the phone (the file's audio clock)
    t_floor_s: float | None
    wall_unc_ms: float | None
    racket_db: float | None
    wall_db: float | None
    why: str = ""  # for a ball with no wall moment

    def row(self) -> dict[str, Any]:
        return {k: (None if v is None else round(v, 5) if isinstance(v, float) else v)
                for k, v in self.__dict__.items()}


@dataclass
class WallMoments:
    balls: list[BallSound]
    window_s: tuple[float, float]
    n_onsets: int
    info: dict[str, Any] = field(default_factory=dict)


def geometry_for(phone_fh_front_h: tuple[float, float, float], hand: str, spot: dict[str, float],
                 target_fh_h: tuple[float, float], feed: str | None) -> Any:
    from acoustic.geometry import geometry_from_dict

    fh, front, h = phone_fh_front_h
    return geometry_from_dict({
        "hand": hand, "phone": {"from_forehand_wall_m": fh, "from_front_wall_m": front, "height_m": h},
        "hitting_spot": dict(spot), "target": {"from_forehand_wall_m": target_fh_h[0], "height_m": target_fh_h[1]},
        **({"feed": feed} if feed else {})})


def load_sound(clip: Any) -> Any:
    """The clip's sound at its own rate, or WallSoundError with the reason."""
    from acoustic.audio import MIN_SAMPLE_RATE_HZ, SlowedAudioError, load_audio

    try:
        audio = load_audio(clip, check_slowed=True)
    except SlowedAudioError as exc:
        raise WallSoundError(f"the clip's sound is slowed down ({exc}): copy the original Slo-mo clip off the phone "
                             "(AirDrop with All Photos Data, or a cable), not a rendered export") from exc
    except (ValueError, OSError) as exc:
        raise WallSoundError(f"no usable sound in the clip ({exc}): the wall moments come from the sound, so the "
                             "phone must record sound (check the clip has sound and the microphone was not "
                             "covered)") from exc
    if audio.rate < MIN_SAMPLE_RATE_HZ or audio.samples.size == 0:
        raise WallSoundError(f"the clip's sound is {audio.rate} Hz: at least {MIN_SAMPLE_RATE_HZ} Hz is needed")
    return audio


def pick_pairs(times: np.ndarray, level: np.ndarray, score: np.ndarray,
               window: tuple[float, float]) -> list[tuple[int, int]]:
    """The kept (racket, wall) onset index pairs (module doc, steps 2 and 3), in time order."""
    from acoustic.events import RACKET_MIN_SCORE_DB, WALL_MAX_LEVEL_DROP_DB

    pairs: list[tuple[float, int, int]] = []  # (weight, a, b)
    n = len(times)
    for a in range(n):
        if score[a] < RACKET_MIN_SCORE_DB:
            continue
        for b in range(a + 1, n):
            gap = times[b] - times[a]
            if gap > window[1]:
                break
            if gap < window[0] or level[b] < level[a] - WALL_MAX_LEVEL_DROP_DB:
                continue
            pairs.append((float(min(level[a], level[b])), a, b))
    pairs.sort(key=lambda p: (-p[0], p[1], p[2]))
    kept: list[tuple[int, int]] = []
    for _, a, b in pairs:
        lo, hi = times[a] - LEAD_S, times[b] + TAIL_S
        if any(lo <= times[a2] <= hi or times[a2] - LEAD_S <= times[a] <= times[b2] + TAIL_S for a2, b2 in kept):
            continue
        kept.append((a, b))
    kept.sort()
    if kept:
        med = float(np.median([level[a] for a, _ in kept]))
        kept = [(a, b) for a, b in kept if level[a] >= med - QUIET_DB]
    return kept


def from_onsets(found: list[Any], window: tuple[float, float]) -> WallMoments:
    """Balls from a list of acoustic onsets (module doc)."""
    from acoustic.events import FLOOR_MIN_LEVEL_DROP_DB, FLOOR_WINDOW_S, RACKET_MIN_SCORE_DB

    found = sorted(found, key=lambda o: o.t)
    t = np.array([o.t for o in found], float)
    lv = np.array([o.level_db for o in found], float)
    sc = np.array([o.score_db for o in found], float)
    pairs = pick_pairs(t, lv, sc, window)
    balls: list[BallSound] = []
    used = set()
    for a, b in pairs:
        used |= {a, b}
        floor = None
        for j in range(b + 1, len(t)):
            gap = t[j] - t[b]
            if gap > FLOOR_WINDOW_S[1]:
                break
            if gap >= FLOOR_WINDOW_S[0] and lv[j] <= lv[b] - FLOOR_MIN_LEVEL_DROP_DB:
                floor = float(t[j])
                break
        balls.append(BallSound(0, float(t[a]), float(t[b]), floor, round(1000 * float(found[b].unc_s), 3),
                               float(lv[a]), float(lv[b])))
    med = float(np.median([lv[a] for a, _ in pairs])) if pairs else None
    spans = [(t[a] - LEAD_S, t[b] + TAIL_S) for a, b in pairs]
    lonely = []
    if med is not None:
        for i in range(len(t)):
            if i in used or sc[i] < RACKET_MIN_SCORE_DB or lv[i] < med - QUIET_DB:
                continue
            if any(lo <= t[i] <= hi for lo, hi in spans):
                continue
            lonely.append(i)
    for i in lonely:
        balls.append(BallSound(0, float(t[i]), None, None, None, float(lv[i]), None,
                               "a racket-loud sound with no wall sound after it: a ball whose wall sound was not "
                               "heard, or not a ball (check it on the review page)"))
    balls.sort(key=lambda s: s.t_racket_s if s.t_racket_s is not None else 0.0)
    for k, s in enumerate(balls, start=1):
        s.ball = k
    return WallMoments(balls, window, len(found), {"pairs": len(pairs), "lonely_loud_sounds": len(lonely),
                                                   "median_racket_db": None if med is None else round(med, 1)})


def wall_moments(audio: Any, geometry: Any) -> WallMoments:
    from acoustic.events import flight_window
    from acoustic.onsets import onsets

    window = flight_window(geometry)
    wm = from_onsets(onsets(audio), window)
    wm.info["window_s"] = [round(v, 4) for v in window]
    wm.info["rate_hz"] = int(audio.rate)
    return wm


def acoustic_cross_check(audio: Any, geometry: Any, feed: str | None) -> dict[str, Any]:
    """acoustic's own labelling on the same sound (REPORT only: how many racket and wall pairs it finds)."""
    from acoustic.events import hits_from_events, label_events
    from acoustic.onsets import onsets

    try:
        hits = hits_from_events(label_events(onsets(audio), audio=audio, geometry=geometry, feed=feed))
    except ValueError as exc:
        return {"why": str(exc)}
    return {"hits": len(hits), "with_wall": sum(h.wall is not None for h in hits),
            "note": "acoustic.events' own racket and wall labels, for comparison only (REPORT)"}
