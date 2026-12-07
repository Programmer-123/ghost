"""Label each impact sound: racket, wall, floor, clap or unknown.

Without the watch the labels come from the gap pattern alone:
- A racket hit is a sharp, strong onset. Its ball reaches the front wall 70 to 250 ms
  later by default (a 4 to 6 m flight at 20 to 75 m/s, plus the extra sound travel
  from the wall). With a session geometry the window is worked out from the measured
  distances instead. The first onset of similar loudness in that window is the "wall".
- When no wall onset passed the normal detector, a targeted search looks inside the
  window again with a lower threshold. The racket's own echo fills the 20 ms before a
  wall sound, so the wall's step up is smaller than the racket's.
- The first clearly quieter onset 0.15 to 1.0 s after the wall sound is labelled
  "floor". This one is a guess, and its basis says so.
- Continuous drives (feed "none") with no watch: a loud "racket" with no wall sound of its own and a
  sound 3 to 20 dB quieter in the flight window before it is re-read as that quieter racket sound and
  its wall sound (heard from behind, the front wall is the louder sound; 5 Dec 2026 pilot).
- Three to eight strong onsets, evenly spaced 0.2 to 0.8 s apart, of similar loudness,
  are "clap" (the start-of-recording routine). Claps are found before walls, so a run of
  claps is never read as racket-wall pairs.

With the watch (impact times already on the phone clock, see services/sync), an onset
within 20 ms of a watch impact is a racket hit. That is the reliable signal, and the
basis says "watch".

Feeds: before a drive the player taps the ball to the front wall or drops it, and the fed
ball bounces before the drive. The feed is labelled "feed" and never becomes a hit. session.yaml
says which feed a session uses (feed: tap, drop or none; see feed_type in
acoustic/geometry.py). With "none" (continuous drives, shadow swings) no sound is ever a
feed, though the watch can still say a sound had no swing. Otherwise a feed is only ever
found by what follows it, so a drive with no feed, or a shadow swing with no sound at
all, is never touched:
- The bounce just before contact. A quiet sound paired as a racket sound with a "wall"
  at least 10 dB louder (6 dB in a drop-feed session) that has a wall sound of its own
  after it is the bounce, and the loud one is the drive. Left alone, the drive becomes
  the wall sound and the real wall sound an extra hit (IMG_2108 at 63.6 s and 170.2 s,
  checked on the video). Outside a tap or drop session the bounce is labelled "floor".
- Two feed sounds can pair like a racket and its wall sound (a toss and a tap, or a tap and
  the bounce, 90 to 290 ms apart; IMG_5342 and IMG_5341, checked on the video). In a tap or
  drop session a pair with a drive 0.15 to 2.5 s after it is two feeds when the drive is at
  least 6 dB louder than both, or, with the watch, when the arm is slow at both and swings
  at the drive.
- With the watch (its turning speed at each sound, through services/sync), a strong
  sound with the forearm turning slower than 360 deg/s that comes 0.15 to 2.5 s before a
  drive (a racket sound the arm swings through) is a feed. A sound with the arm swinging
  is never a feed. A racket sound with the arm slow and no swing after it is not a drive
  either (catching or scooping the ball, a tap that was caught): it becomes "unknown", flagged
  "not_swinging", and is listed with the feeds.
- From the sound alone, a strong sound with no wall sound of its own is a feed when a
  sound at least 6 dB louder follows 0.15 to 2.5 s later. When the sound after it is
  louder by less than that, or comes 0.25 to 0.8 s later and is at most 3 dB quieter
  (the fed ball's floor bounce, which comes 0.34 to 0.55 s before the drive on
  IMG_5341's video), it stays a racket hit flagged "possible feed" for a person (or the
  watch) to decide. In a drop-feed session that short case is the drop's bounce and
  becomes a feed. A drive's own bounce or back-wall crash could be louder than the
  drive, which is why it is a flag and not a drop.
- A tapped feed makes three sounds before the drive: the tap on the strings, the fed ball
  on the front wall, and its floor bounce (aryan's marks on IMG_5341, 2 Dec 2026). In a tap
  session, or when the feed is not given, the tap stays "feed" and the other two become
  "wall" and "floor", found by their timing: the bounce 0.25 to 0.8 s before the drive, the
  wall sound 0.55 to 1.15 s before the bounce, the tap 0.3 to 0.9 s before the wall sound
  (0.34 to 0.70, 0.64 to 0.96 and 0.43 to 0.72 s on all 47 IMG_5341 drives). That includes
  a bounce loud enough to be flagged a possible feed. Nothing is relabelled unless all three
  are found. Another "feed" between the tap and the drive becomes "unknown".
- In a tap or drop session, from the sound alone, a racket sound with no wall sound is a
  drive only when it was fed: a feed in the 2.5 s before it, and after a tap a separate
  sound 0.25 to 0.8 s before it (the bounce; after a drop the feed is the bounce). Otherwise
  it becomes "unknown", flagged "not_fed", and is listed with the feeds. On IMG_5341 those
  are the ball flicked off a wall to pick it up, the clap that starts the clip and an ankle
  click (aryan's marks). A feed whose drive was not fed becomes "unknown" too. A racket
  sound with its wall sound is left alone: when the player keeps driving the ball back off
  the front wall (IMG_2108, IMG_5342), the drives after the first have no feed. The limit:
  a soft drive with no wall sound whose feed is too faint to hear reads as not fed, and
  only the watch keeps it.
Each feed and flag carries the numbers behind the decision in Event.info, so thresholds
can be checked against real recordings.

Every label carries a basis, so a report can say how much to trust it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from acoustic.onsets import Onset, onsets as find_onsets

FLIGHT_WINDOW_S = (0.070, 0.250)
FLOOR_WINDOW_S = (0.150, 1.000)
WATCH_TOL_S = 0.020
RACKET_MIN_SCORE_DB = 14.0
WALL_MAX_LEVEL_DROP_DB = 12.0
WALL_SEARCH_MIN_SCORE_DB = 6.0
FLOOR_MIN_LEVEL_DROP_DB = 3.0
CLAP_SPACING_S = (0.20, 0.80)
CLAP_COUNT = (3, 8)
CLAP_MAX_SPACING_RATIO = 1.6
CLAP_MAX_LEVEL_SPREAD_DB = 8.0
BALL_SPEED_RANGE_MPS = (20.0, 75.0)  # 72 to 270 km/h
FEED_LEAD_S = (0.15, 2.5)  # a feed comes this long before the drive it sets up
FEED_QUIETER_DB = 6.0  # sound only: a feed is at least this much quieter than the sound after it
FEED_MAX_TURN_DPS = 360.0  # with the watch: slower than a swing (wrist.sync.MIN_SWING_DPS)
FEED_BOUNCE_S = (0.25, 0.80)  # the fed ball's floor bounce before the drive (0.34 to 0.55 s on IMG_5341)
FEED_BOUNCE_MAX_DROP_DB = 3.0  # ...with the drive after it at most this much quieter
FEED_WALL_TO_FLOOR_S = (0.55, 1.15)  # a tapped feed: its front wall sound before its bounce (0.64 to 0.96 s on IMG_5341)
FEED_TAP_TO_WALL_S = (0.30, 0.90)  # ...and the tap before that wall sound (0.43 to 0.72 s)
DROP_BOUNCE_S = (0.10, 0.80)  # a dropped ball bounces this long before contact
BOUNCE_MIN_RISE_DB = 10.0  # a "wall" this much louder than its racket sound may be the drive itself
DROP_BOUNCE_MIN_RISE_DB = 6.0  # ...in a drop-feed session, where a bounce comes before every drive
FEED_LOOKBACK_S = 2.5  # tap or drop session: a drive has a feed within this long before it
FEED_TYPES = ("tap", "drop", "none")
QUIET_RACKET_DROP_DB = (3.0, 20.0)  # feed "none": a racket sound this much quieter than the wall sound after it

LABELS = ("racket", "wall", "floor", "clap", "feed", "unknown")


@dataclass(eq=False)
class Event:
    onset: Onset
    label: str = "unknown"
    basis: str = ""
    partner: "Event | None" = field(default=None, repr=False)
    info: dict = field(default_factory=dict, repr=False)  # the numbers behind a feed decision

    @property
    def t(self) -> float:
        return self.onset.t


@dataclass
class Hit:
    """One racket sound and, when found, its wall sound (and a guessed floor bounce)."""

    racket: Event
    wall: Event | None = None
    floor: Event | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def gap_s(self) -> float | None:
        return None if self.wall is None else self.wall.t - self.racket.t


def flight_window(geometry=None, speed_range_mps: tuple[float, float] = BALL_SPEED_RANGE_MPS) -> tuple[float, float]:
    """Racket-to-wall gap window (s). From the session's distances when a geometry is given."""
    if geometry is None:
        return FLIGHT_WINDOW_S
    d = geometry.distances()
    corr = (d["d3_m"] - d["d2_m"]) / geometry.c
    lo = d["d1_m"] / speed_range_mps[1] + corr
    hi = d["d1_m"] * 1.15 / speed_range_mps[0] + corr  # 1.15: drag and a curved path add time
    return max(0.030, lo - 0.010), hi + 0.010


def _pair(racket: Event, wall: Event, basis: str) -> None:
    wall.label, wall.basis, wall.partner = "wall", basis, racket
    racket.partner = wall


def _match_watch(events: list[Event], watch_impacts: np.ndarray, tol_s: float) -> None:
    if not events:
        return
    times = np.array([e.t for e in events])
    used: set[int] = set()
    for w in np.sort(np.asarray(watch_impacts, dtype=float)):
        i = int(np.argmin(np.abs(times - w)))
        if abs(times[i] - w) <= tol_s and i not in used:
            used.add(i)
            events[i].label = "racket"
            events[i].basis = f"watch impact {1000 * (times[i] - w):+.1f} ms away"


def _find_walls(events: list[Event], window: tuple[float, float]) -> None:
    for i, e in enumerate(events):
        if e.label != "racket" or e.partner is not None:
            continue
        for f in events[i + 1 :]:
            gap = f.t - e.t
            if gap > window[1]:
                break
            if gap < window[0] or f.partner is not None or f.label not in ("unknown", "racket"):
                continue
            if f.label == "racket" and f.basis.startswith("watch"):
                continue  # the watch says this one is a racket hit
            if f.onset.level_db >= e.onset.level_db - WALL_MAX_LEVEL_DROP_DB:
                _pair(e, f, f"{1000 * gap:.1f} ms after a racket sound")
                break


def _search_missing_walls(events: list[Event], audio, window: tuple[float, float]) -> list[Event]:
    """Look again, with a lower threshold, inside the flight window of rackets with no wall."""
    added: list[Event] = []
    taken = {round(e.t, 4) for e in events}
    for e in events:
        if e.label != "racket" or e.partner is not None:
            continue
        cands = find_onsets(audio, threshold_db=WALL_SEARCH_MIN_SCORE_DB,
                            t_range=(e.t + window[0] - 0.035, e.t + window[1] + 0.005))
        cands = [c for c in cands if window[0] <= c.t - e.t <= window[1]
                 and c.level_db >= e.onset.level_db - WALL_MAX_LEVEL_DROP_DB
                 and round(c.t, 4) not in taken]
        if not cands:
            continue
        best = max(cands, key=lambda c: c.score_db)
        w = Event(best)
        _pair(e, w, f"targeted search: weaker onset {1000 * (best.t - e.t):.1f} ms after a racket sound")
        added.append(w)
    return added


def _find_floors(events: list[Event]) -> None:
    for i, e in enumerate(events):
        if e.label != "wall" or e.info.get("rule") == "feed sequence":
            continue
        for f in events[i + 1 :]:
            gap = f.t - e.t
            if gap > FLOOR_WINDOW_S[1]:
                break
            if gap < FLOOR_WINDOW_S[0] or f.label != "unknown" or f.info:  # info: already decided (not fed, ...)
                continue
            if f.onset.level_db <= e.onset.level_db - FLOOR_MIN_LEVEL_DROP_DB:
                f.label, f.basis, f.partner = "floor", f"guess: quieter sound {1000 * gap:.0f} ms after the wall", e
            break


def _find_claps(events: list[Event]) -> None:
    """Short, regular runs of strong onsets of similar loudness, none of them followed by a wall sound."""
    cand = [e for e in events if e.label in ("racket", "unknown") and e.partner is None
            and e.onset.score_db >= RACKET_MIN_SCORE_DB and not e.basis.startswith("watch")]
    runs: list[list[Event]] = []
    for e in cand:
        if runs and CLAP_SPACING_S[0] <= e.t - runs[-1][-1].t <= CLAP_SPACING_S[1]:
            runs[-1].append(e)
        else:
            runs.append([e])
    for run in runs:
        if not CLAP_COUNT[0] <= len(run) <= CLAP_COUNT[1]:
            continue
        # No other loud sound may sit between the claps of one run.
        t0, t1 = run[0].t, run[-1].t
        inside = [e for e in events if t0 < e.t < t1 and e not in run and e.label in ("wall", "racket")]
        spacings = np.diff([e.t for e in run])
        levels = [e.onset.level_db for e in run]
        if inside or spacings.max() / spacings.min() > CLAP_MAX_SPACING_RATIO:
            continue
        if max(levels) - min(levels) > CLAP_MAX_LEVEL_SPREAD_DB:
            continue
        for e in run:
            e.label, e.basis = "clap", f"run of {len(run)} evenly spaced sharp sounds"


def _repair_bounces(events: list[Event], window: tuple[float, float], feed: str | None) -> None:
    """A quiet "racket" sound whose "wall" is far louder and has a wall sound of its own: re-pair it.

    The quiet one is the ball's bounce just before contact, the loud one the drive, and the
    sound after it the drive's wall sound.
    """
    min_rise = DROP_BOUNCE_MIN_RISE_DB if feed == "drop" else BOUNCE_MIN_RISE_DB
    for e in events:
        w = e.partner
        if e.label != "racket" or w is None or w.label != "wall" or e.basis.startswith("watch"):
            continue
        rise = w.onset.level_db - e.onset.level_db
        if rise < min_rise:
            continue
        after = [f for f in events if window[0] <= f.t - w.t <= window[1] and f.partner is None
                 and f.label in ("racket", "unknown") and not f.basis.startswith("watch")
                 and f.onset.level_db >= w.onset.level_db - WALL_MAX_LEVEL_DROP_DB]
        if not after:
            continue
        f = after[0]
        e.partner = None
        e.label = "feed" if feed in ("tap", "drop") else "floor"
        e.basis = (f"{'feed: ' if e.label == 'feed' else 'guess: '}the bounce before contact, "
                   f"{1000 * (w.t - e.t):.0f} ms before a sound {rise:.0f} dB louder that has its own wall sound")
        e.info = {"rule": "bounce before contact", "drive_s": round(w.t, 5), "lead_s": round(w.t - e.t, 3),
                  "quieter_by_db": round(rise, 1), "turn_dps": None}
        w.label, w.partner = "racket", None
        w.basis = "gap pattern: strong sharp onset after the bounce"
        _pair(w, f, f"{1000 * (f.t - w.t):.1f} ms after a racket sound")


def _find_quiet_rackets(events: list[Event], audio, window: tuple[float, float], feed: str | None) -> list[Event]:
    """Continuous drives (feed "none"), sound only: a loud "racket" with no wall sound of its own that has a
    quieter sound in the flight window BEFORE it is really the wall sound, and the quieter one the racket.

    From behind (the phone at the back wall, or a camera by the front wall), the ball on the front wall is
    louder and sharper than the racket. Left alone, each drive's wall sound becomes the hit and the real
    contact is lost. Checked on the 5 Dec 2026 pilot (B03, B04): aryan marked 6 of 33 sound "hits" as real
    contacts in the iPad frames, all of them racket sounds paired with a wall sound; 15 of the 27 others had
    a sound 8 to 16 dB quieter 0.23 to 0.31 s before them (the racket-to-wall gap of the paired ones), and the
    frames at 17.08 s showed contact about 0.3 s before the loud sound.

    The quieter sound is taken from the labelled events, else (with audio) from a second look with the wall
    search's lower threshold. Only with feed "none": in a tap or drop session the sound before an unpaired
    drive is usually its feed's bounce (_repair_bounces), and a drive with no wall sound is common there.
    """
    if feed != "none":
        return []
    added: list[Event] = []
    taken = {round(e.t, 4) for e in events}
    for w in list(events):
        if w.label != "racket" or w.partner is not None or w.basis.startswith("watch"):
            continue

        def fits(level_db: float, t: float) -> bool:
            drop = w.onset.level_db - level_db
            return (window[0] <= w.t - t <= window[1]
                    and QUIET_RACKET_DROP_DB[0] <= drop <= QUIET_RACKET_DROP_DB[1])

        before = [e for e in events if e.label == "unknown" and e.partner is None and not e.info
                  and fits(e.onset.level_db, e.t)]
        how = "a quieter sound"
        if before:
            r = max(before, key=lambda e: e.onset.score_db)
        elif audio is not None:
            cands = find_onsets(audio, threshold_db=WALL_SEARCH_MIN_SCORE_DB,
                                t_range=(w.t - window[1] - 0.005, w.t - window[0] + 0.005))
            cands = [c for c in cands if fits(c.level_db, c.t) and round(c.t, 4) not in taken]
            if not cands:
                continue
            r = Event(max(cands, key=lambda c: c.score_db))
            added.append(r)
            taken.add(round(r.t, 4))
            how = "targeted search: a quieter onset"
        else:
            continue
        gap = w.t - r.t
        r.label = "racket"
        r.basis = (f"gap pattern: {how} {1000 * gap:.0f} ms before a sound "
                   f"{w.onset.level_db - r.onset.level_db:.0f} dB louder (continuous drives: the louder one is the wall)")
        _pair(r, w, f"{1000 * gap:.1f} ms after a quieter racket sound (louder than it)")
    return added


def _split_feed_pairs(events: list[Event], watch_turn_dps: Callable[[float], float | None] | None,
                      feed: str | None) -> None:
    """Tap or drop session: a "racket" and "wall" pair that both come before a drive are two feed sounds.

    A toss and a tap, or a tap and the ball's bounce, can be as far apart as a racket and its
    wall sound (283 ms at 345.8 s on IMG_5341). From the sound alone the drive after them must
    be at least 6 dB louder than both; with the watch the arm must be slow at both and swing
    at the drive.
    """
    if feed not in ("tap", "drop"):
        return
    lead = (DROP_BOUNCE_S[0], FEED_LEAD_S[1]) if feed == "drop" else FEED_LEAD_S
    drives = [e for e in events if e.label == "racket"]
    for e in events:
        w = e.partner
        if e.label != "racket" or w is None or w.label != "wall" or e.basis.startswith("watch"):
            continue
        after = [d for d in drives
                 if d is not e and d.partner is not e and d.t > w.t and lead[0] <= d.t - e.t <= lead[1]]
        if not after:
            continue
        if watch_turn_dps is not None:
            turns = [watch_turn_dps(e.t), watch_turn_dps(w.t)]
            if any(t is None or t >= FEED_MAX_TURN_DPS for t in turns):
                continue
            swung = [d for d in after if (watch_turn_dps(d.t) or 0.0) >= FEED_MAX_TURN_DPS]
            if not swung:
                continue
            d, rule = swung[0], "watch"
        else:
            d, rule = max(after, key=lambda x: x.onset.level_db), "sound"
            if min(d.onset.level_db - e.onset.level_db, d.onset.level_db - w.onset.level_db) < FEED_QUIETER_DB:
                continue
        for x in (e, w):
            quieter = d.onset.level_db - x.onset.level_db
            x.label, x.partner = "feed", None
            x.basis = (f"feed: one of two sounds {1000 * (w.t - e.t):.0f} ms apart, {d.t - x.t:.2f} s before "
                       f"{'a swing' if rule == 'watch' else f'a sound {quieter:.0f} dB louder'}")
            x.info = {"rule": rule, "pair": True, "drive_s": round(d.t, 5), "lead_s": round(d.t - x.t, 3),
                      "quieter_by_db": round(quieter, 1),
                      "turn_dps": None if watch_turn_dps is None else round(watch_turn_dps(x.t), 1)}


def _mark_feeds(events: list[Event], watch_turn_dps: Callable[[float], float | None] | None,
                min_score_db: float, feed: str | None = None) -> None:
    """Relabel the sounds that set up a drive as "feed" (see the module notes). Never invents one."""
    lead = (DROP_BOUNCE_S[0], FEED_LEAD_S[1]) if feed == "drop" else FEED_LEAD_S
    short_win = DROP_BOUNCE_S if feed == "drop" else FEED_BOUNCE_S
    drives = [e for e in events if e.label == "racket"]
    for e in events:
        if e.label not in ("racket", "unknown") or e.basis.startswith("watch"):
            continue
        if e.onset.score_db < min_score_db:
            continue
        turn = watch_turn_dps(e.t) if watch_turn_dps is not None else None
        if turn is not None and turn >= FEED_MAX_TURN_DPS:
            continue  # the forearm was swinging: not a feed, whatever the sound says
        # A sound with its own wall sound behaves like a hit, so only unpaired sounds can be feeds.
        # With feed "none" nothing is a feed, but the watch can still say a sound had no swing.
        after = [] if e.partner is not None or feed == "none" else [
            d for d in drives if d is not e and lead[0] <= d.t - e.t <= lead[1]]
        if turn is not None:
            # A feed sets up a drive: the next racket sound the arm really swings through.
            swung = [x for x in after if (watch_turn_dps(x.t) or 0.0) >= FEED_MAX_TURN_DPS]
            if not swung:
                if e.label == "racket" and e.partner is None:  # no swing at it and none after it: not a drive
                    e.label = "unknown"
                    e.basis += f"; not a drive: arm turning only {turn:.0f} deg/s and no swing follows"
                    e.info = {"rule": "watch", "turn_dps": round(turn, 1), "not_swinging": True}
                elif e.label == "racket":
                    e.basis += f"; arm turning only {turn:.0f} deg/s"
                    e.info = {"rule": "watch", "turn_dps": round(turn, 1), "not_swinging": True}
                continue
            d = swung[0]
            e.label = "feed"
            e.basis = (f"feed: forearm turning {turn:.0f} deg/s (under {FEED_MAX_TURN_DPS:.0f}), "
                       f"{d.t - e.t:.2f} s before a drive")
            e.info = {"rule": "watch", "drive_s": round(d.t, 5), "lead_s": round(d.t - e.t, 3),
                      "quieter_by_db": round(d.onset.level_db - e.onset.level_db, 1), "turn_dps": round(turn, 1)}
            continue
        if not after or e.label != "racket":
            continue  # from the sound alone, only racket-like sounds with something after them are judged
        d = max(after, key=lambda x: x.onset.level_db)
        quieter = d.onset.level_db - e.onset.level_db
        bounce = [x for x in after if short_win[0] <= x.t - e.t <= short_win[1]
                  and x.onset.level_db >= e.onset.level_db - FEED_BOUNCE_MAX_DROP_DB]
        info = {"rule": "sound", "drive_s": round(d.t, 5), "lead_s": round(d.t - e.t, 3),
                "quieter_by_db": round(quieter, 1), "turn_dps": None}
        if quieter >= FEED_QUIETER_DB:
            e.label = "feed"
            e.basis = f"feed: no wall sound, {d.t - e.t:.2f} s before a sound {quieter:.0f} dB louder"
            e.info = info
        elif bounce and feed == "drop":
            b = bounce[0]
            e.label = "feed"
            e.basis = f"feed: the drop's bounce, {b.t - e.t:.2f} s before a racket sound"
            e.info = {"rule": "drop bounce", "drive_s": round(b.t, 5), "lead_s": round(b.t - e.t, 3),
                      "quieter_by_db": round(b.onset.level_db - e.onset.level_db, 1), "turn_dps": None}
        elif bounce:
            b = bounce[0]
            e.basis += (f"; possible feed: like the fed ball's bounce, a sound "
                        f"{b.onset.level_db - e.onset.level_db:+.1f} dB {b.t - e.t:.2f} s later")
            e.info = {"rule": "sound (possible feed)", "drive_s": round(b.t, 5), "lead_s": round(b.t - e.t, 3),
                      "quieter_by_db": round(b.onset.level_db - e.onset.level_db, 1), "turn_dps": None,
                      "possible_feed": True, "bounce": True}
        elif quieter > 0:
            e.basis += f"; possible feed: a sound {quieter:.1f} dB louder {d.t - e.t:.2f} s later"
            e.info = info | {"rule": "sound (possible feed)", "possible_feed": True}


def _mark_feed_sequences(events: list[Event], feed: str | None) -> None:
    """A tapped feed's three sounds: the tap stays "feed", the fed ball's wall and floor sounds get their own labels."""
    if feed not in ("tap", None):
        return
    drives = [e for e in events if e.label == "racket"
              and not e.info.get("possible_feed") and not e.info.get("not_swinging")]
    used: set[int] = set()

    def found(window: tuple[float, float], ref: float, unknown_too: bool) -> list[Event]:
        near = [e for e in events if id(e) not in used and window[0] <= ref - e.t <= window[1]]
        out = [e for e in near if not e.basis.startswith("watch")
               and (e.label == "feed" or (e.label == "racket" and e.info.get("possible_feed")))]
        if not out and unknown_too:  # a faint tap or bounce that only passed the onset detector
            out = [e for e in near if e.label == "unknown" and not e.info]
        return out

    for d in drives:
        bounces = found(FEED_BOUNCE_S, d.t, unknown_too=True)
        if not bounces:
            continue
        floor = bounces[-1]
        walls = found(FEED_WALL_TO_FLOOR_S, floor.t, unknown_too=False)
        if not walls:
            continue
        wall = max(walls, key=lambda e: e.onset.level_db)
        taps = found(FEED_TAP_TO_WALL_S, wall.t, unknown_too=True)
        if not taps:
            continue
        tap = max(taps, key=lambda e: e.onset.level_db)
        drive_s = round(d.t, 5)
        tap.label, tap.partner = "feed", None
        tap.basis = f"feed: the tap to the front wall, {d.t - tap.t:.2f} s before a drive"
        tap.info = {"rule": "feed sequence", "part": "tap", "drive_s": drive_s, "lead_s": round(d.t - tap.t, 3),
                    "quieter_by_db": round(d.onset.level_db - tap.onset.level_db, 1),
                    "turn_dps": tap.info.get("turn_dps")}
        wall.label, wall.partner = "wall", None
        wall.basis = f"the fed ball on the front wall, {wall.t - tap.t:.2f} s after the feed"
        wall.info = {"rule": "feed sequence", "part": "wall", "drive_s": drive_s, "lead_s": round(d.t - wall.t, 3)}
        floor.label, floor.partner = "floor", None
        floor.basis = f"the fed ball's bounce, {d.t - floor.t:.2f} s before the drive"
        floor.info = {"rule": "feed sequence", "part": "floor", "drive_s": drive_s, "lead_s": round(d.t - floor.t, 3)}
        used.update(id(x) for x in (tap, wall, floor))
        for e in events:
            if tap.t < e.t < d.t and e.label == "feed" and id(e) not in used:
                e.label = "unknown"
                e.basis = f"between a feed and its drive: not the tap, the wall sound or the bounce"
                e.info = {"rule": "feed sequence", "part": "other", "drive_s": drive_s}


def _reject_unfed(events: list[Event], feed: str | None) -> None:
    """Tap or drop session, sound only: a racket sound with no wall sound is a drive only when it was fed."""
    if feed not in ("tap", "drop"):
        return
    feeds = [e for e in events if e.label == "feed" or (e.label == "racket" and e.info.get("possible_feed"))]
    sequenced = {e.info["drive_s"] for e in events if e.info.get("rule") == "feed sequence" and e.info.get("part") == "tap"}
    bounce = DROP_BOUNCE_S if feed == "drop" else FEED_BOUNCE_S
    gone: set[float] = set()
    for e in events:
        if e.label != "racket" or e.partner is not None or e.basis.startswith("watch") or round(e.t, 5) in sequenced:
            continue
        before = [f for f in feeds if f is not e and DROP_BOUNCE_S[0] <= e.t - f.t <= FEED_LOOKBACK_S]
        # The fed ball bounces just before the drive: after a tap that is a sound of its own, after a
        # drop the bounce is the feed itself.
        bounced = any(x is not e and bounce[0] <= e.t - x.t <= bounce[1]
                      and (feed == "drop" or any(f.t < x.t for f in before)) for x in events)
        if before and bounced:
            continue
        missing = "bounce" if before else "feed"
        e.label = "unknown"
        e.basis += (f"; not a hit: no wall sound and no {'bounce just before it' if before else 'feed in the 2.5 s before it'}"
                    " (a pickup off the wall, a clap or another sound)")
        e.info = e.info | {"rule": e.info.get("rule", "sound"), "not_fed": True, "missing": missing, "possible_feed": False}
        gone.add(round(e.t, 5))
    for e in events:
        if e.label == "feed" and e.info.get("drive_s") in gone:
            e.label = "unknown"
            e.basis += "; the sound after it was not a hit"
            e.info = e.info | {"orphan": True}


def _clear_possible_feeds(events: list[Event], tol_s: float = 0.030) -> None:
    """A possible feed whose targeted wall sound sits at the session's usual drive gap is a drive after all."""
    gaps = [e.partner.t - e.t for e in events if e.label == "racket" and e.partner is not None
            and not e.partner.basis.startswith("targeted")]
    if len(gaps) < 3:
        return
    usual = float(np.median(gaps))
    for e in events:
        if e.label == "racket" and e.info.get("possible_feed") and e.partner is not None:
            gap = e.partner.t - e.t
            if abs(gap - usual) <= tol_s:
                e.info = e.info | {"possible_feed": False,
                                   "cleared": f"wall sound {1000 * gap:.0f} ms after it, like the drives' "
                                              f"{1000 * usual:.0f} ms"}
                e.basis += f"; cleared: wall sound at a drive's gap ({1000 * gap:.0f} ms)"


def label_events(
    onsets: list[Onset],
    watch_impacts: np.ndarray | list[float] | None = None,
    audio=None,
    geometry=None,
    flight_window_s: tuple[float, float] | None = None,
    racket_min_score_db: float = RACKET_MIN_SCORE_DB,
    watch_tol_s: float = WATCH_TOL_S,
    watch_turn_dps: Callable[[float], float | None] | None = None,
    feed: str | None = None,
) -> list[Event]:
    """Label every onset. Watch impacts (phone-clock seconds) override the gap pattern.

    audio: when given, rackets with no wall sound get a targeted second search.
    geometry: when given, the racket-to-wall window comes from the measured distances.
    watch_turn_dps: the forearm's fastest turn (deg/s) near a phone-clock time, or None
    where the watch has no data (sync.interp.turn_dps_at). It decides feeds when given.
    feed: how the ball reached the player, from session.yaml (geometry.feed_type): "tap",
    "drop" or "none". None when nobody said, which judges feeds like "tap" but never
    rejects a hit as not fed.
    """
    if feed is not None and feed not in FEED_TYPES:
        raise ValueError(f"feed must be one of {', '.join(FEED_TYPES)} (or None), not {feed!r}")
    window = flight_window_s or flight_window(geometry)
    events = [Event(o) for o in sorted(onsets, key=lambda o: o.t)]
    if watch_impacts is not None and len(watch_impacts):
        _match_watch(events, np.asarray(watch_impacts, dtype=float), watch_tol_s)
    else:
        for e in events:
            if e.onset.score_db >= racket_min_score_db:
                e.label, e.basis = "racket", "gap pattern: strong sharp onset"
    # Claps first (a run of claps must not be read as racket-wall pairs), then walls in
    # time order, so a strong wall sound is taken back from the racket list.
    if watch_impacts is None or not len(watch_impacts):
        _find_claps(events)
    _find_walls(events, window)
    _repair_bounces(events, window, feed)
    added = _find_quiet_rackets(events, audio, window, feed) if watch_impacts is None or not len(watch_impacts) else []
    events = sorted(events + added, key=lambda e: e.t)
    # Feeds before the targeted wall search: its lower threshold must not hand a feed a wall.
    _split_feed_pairs(events, watch_turn_dps, feed)
    _mark_feeds(events, watch_turn_dps, racket_min_score_db, feed)
    _mark_feed_sequences(events, feed)
    if audio is not None:
        events = sorted(events + _search_missing_walls(events, audio, window), key=lambda e: e.t)
        _clear_possible_feeds(events)
    if watch_turn_dps is None:
        _reject_unfed(events, feed)
    _find_floors(events)
    for e in events:
        if e.label == "racket" and e.partner is None:
            e.basis += "; no wall sound found"
    return events


def hits_from_events(events: list[Event]) -> list[Hit]:
    """Group labelled events into hits (one per racket sound)."""
    floors = {id(e.partner): e for e in events if e.label == "floor" and e.partner is not None}
    hits: list[Hit] = []
    for e in events:
        if e.label != "racket":
            continue
        h = Hit(racket=e)
        if e.partner is not None and e.partner.label == "wall":
            h.wall = e.partner
            h.floor = floors.get(id(e.partner))
        else:
            h.notes.append("no wall sound found")
        hits.append(h)
    return hits


def events_to_dicts(events: list[Event]) -> list[dict]:
    index = {id(e): i for i, e in enumerate(events)}
    out = []
    for e in events:
        d = e.onset.to_dict()
        d.update(label=e.label, basis=e.basis, pair=None if e.partner is None else index.get(id(e.partner)))
        if e.info:
            d["info"] = dict(e.info)
        out.append(d)
    return out


__all__ = ["Event", "FEED_TYPES", "Hit", "LABELS", "flight_window", "label_events", "hits_from_events",
           "events_to_dicts", "feed_log"]


def feed_log(events: list[Event]) -> list[dict]:
    """One row per feed and the fed ball's other sounds, bounce before contact, possible feed, sound that was
    not fed, and sound the watch says had no swing."""
    rows = []
    for e in events:
        if e.label == "feed" or any(e.info.get(k) for k in ("possible_feed", "not_swinging", "not_fed", "orphan")) \
                or e.info.get("rule") in ("bounce before contact", "feed sequence"):
            rows.append({"t_s": round(e.t, 5), "label": e.label, "level_db": round(e.onset.level_db, 1),
                         "score_db": round(e.onset.score_db, 1), **e.info})
    return rows
