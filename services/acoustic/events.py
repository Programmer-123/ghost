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
- Three to eight strong onsets, evenly spaced 0.2 to 0.8 s apart, of similar loudness,
  are "clap" (the start-of-recording routine). Claps are found before walls, so a run of
  claps is never read as racket-wall pairs.

With the watch (impact times already on the phone clock, see services/sync), an onset
within 20 ms of a watch impact is a racket hit. That is the reliable signal, and the
basis says "watch".

Every label carries a basis, so a report can say how much to trust it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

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

LABELS = ("racket", "wall", "floor", "clap", "unknown")


@dataclass(eq=False)
class Event:
    onset: Onset
    label: str = "unknown"
    basis: str = ""
    partner: "Event | None" = field(default=None, repr=False)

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
        if e.label != "wall":
            continue
        for f in events[i + 1 :]:
            gap = f.t - e.t
            if gap > FLOOR_WINDOW_S[1]:
                break
            if gap < FLOOR_WINDOW_S[0] or f.label != "unknown":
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


def label_events(
    onsets: list[Onset],
    watch_impacts: np.ndarray | list[float] | None = None,
    audio=None,
    geometry=None,
    flight_window_s: tuple[float, float] | None = None,
    racket_min_score_db: float = RACKET_MIN_SCORE_DB,
    watch_tol_s: float = WATCH_TOL_S,
) -> list[Event]:
    """Label every onset. Watch impacts (phone-clock seconds) override the gap pattern.

    audio: when given, rackets with no wall sound get a targeted second search.
    geometry: when given, the racket-to-wall window comes from the measured distances.
    """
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
    if audio is not None:
        events = sorted(events + _search_missing_walls(events, audio, window), key=lambda e: e.t)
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
        out.append(d)
    return out


__all__ = ["Event", "Hit", "LABELS", "flight_window", "label_events", "hits_from_events", "events_to_dicts"]
