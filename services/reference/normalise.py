"""One swing in the reference layer's common frame: right-handed, on the court's axes, hip-centred, time zero at contact.

    norm = normalise(swing, hand="L", t_contact_s=12.3456)   # a hit-table hit: contact from its sound
    norm = normalise(swing, contact_rule="peak_speed")         # either side of a comparison with PRO SHAPE
    poses = warp(norm, PHASE_GRID)                             # the joints at fixed phase times

Steps (Prompt 14, item 1):

1. A left-hander is mirrored into right-hand space with reference.mirror (x -> -x, every left joint swapped
   for its right partner), so every later step assumes the racket hand is the right hand.
2. The court's axes (physics.skeleton.court_axes): x along the front wall to the right, y up, z back from
   the front wall, the player facing -z. Every player is filmed by the same phone on the same court, so the
   camera's own frame is the session's court frame, the same assumption physics.metrics makes (FRONT_AXIS).
3. Every frame is centred on the mid-hip.
4. Time zero is contact, and real milliseconds (t_ms) come from the frames' own time stamps, never from frame
   numbers:
   - "sound" (the default, for every hit in the hit table): the moment of contact from the hit's t_contact_s,
     when the racket's sound reached the phone, on the phone's audio clock, which is the clock the frame times
     are on: t_contact_s less the sound's travel the skeleton file records (measure.timing.moment_of_contact;
     a file without one is taken at t_contact_s). Without a t_contact_s inside the clip, the swing's
     contactFrame is used and contact_from says so.
   - "peak_speed": the frame where the racket hand moves fastest relative to the hips (proshape.phases).
     PRO SHAPE's clips have no sound, so a comparison with PRO SHAPE uses this rule on BOTH sides.
5. Phase marks come from proshape.phases.phase_marks, the rule PRO SHAPE uses: top = the hand furthest from
   where it will be at contact (within 0.6 s before), forward = 15% of the way from top to contact, contact,
   finish = the hand furthest from contact within 0.4 s after. A speed threshold moved by more than 20 degrees
   of elbow angle when the same swing was resampled (proshape/sensitivity.py), so none is used.
6. Phase time is piecewise linear between the marks (top 0, forward 1, contact 2, finish 3). Before the top
   it runs at the forward swing's mean rate (top to contact is 2), since the backswing has no mark of its own;
   after the finish it carries on at the follow-through's rate. Swings of different tempo line up in phase
   time; t_ms stays alongside.

Per-hit skeleton files are the contract coach/own_swing.py (showcase add-on 1) uses too:

    data/processed/sessions/<session>/swings/<hit_id>.json
    a Swing (lib/ghost/types.ts): {"id", "fps", "contactFrame", "frames": [{"t", "joints", ...}], "metadata"?: {"hand"}}

The frame times t are on the same clock as the hit table's t_contact_s (the phone's audio clock).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import PROCESSED_SESSIONS
from measure.timing import moment_of_contact
from physics.skeleton import L_HIP, R_HIP, court_axes, to_array
from proshape import PHASES
from proshape.phases import phase_marks
from proshape.skeleton import Track
from reference.mirror import right_hand_swing, swing_hand

PHASE_TIME: dict[str, float] = {p: float(i) for i, p in enumerate(PHASES)}  # top 0, forward 1, contact 2, finish 3
CONTACT_RULES = ("sound", "peak_speed")
# Phase times the template is built on: the backswing up to three forward swings' time before the top, through
# to one follow-through's time after the finish. Phase times few swings reach are left out by the template.
PHASE_GRID = np.round(np.arange(-6.0, 4.0 + 1e-9, 0.05), 6)
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class NormaliseError(ValueError):
    """The swing can't be put in the common frame: missing times, hips, a hand or ordered phase marks."""


@dataclass(frozen=True)
class NormalSwing:
    hit_id: str
    hand: str  # the player's real racket hand, before mirroring: "R" or "L"
    mirrored: bool
    P: np.ndarray  # (frames, 35, 3): court axes, centred on the mid-hip each frame, racket hand = right
    t: np.ndarray  # the frames' own times, seconds (the phone's audio clock for a hit-table hit)
    t_ms: np.ndarray  # real milliseconds from contact
    phase: np.ndarray  # phase time of each frame: top 0, forward 1, contact 2, finish 3
    marks: dict[str, int]  # the frame of each phase mark
    mark_ms: dict[str, float]  # each phase mark in real ms from contact (contact is 0)
    contact_rule: str  # "sound" or "peak_speed"
    contact_from: str  # what timed contact, in words
    fps_real: float  # from the frame time stamps
    meta: dict[str, Any] = field(default_factory=dict)

    def frame_at(self, mark: str) -> int:
        return self.marks[mark]

    def ms_at_phase(self, phase: float | np.ndarray) -> np.ndarray:
        """Real ms from contact at the given phase time(s)."""
        return np.interp(phase, self.phase, self.t_ms, left=np.nan, right=np.nan)


def _times(swing: dict) -> np.ndarray:
    frames = swing.get("frames")
    if not isinstance(frames, list) or len(frames) < 3:
        raise NormaliseError(f"swing {swing.get('id')!r} needs at least three frames")
    try:
        t = np.array([float(f["t"]) for f in frames])
    except (KeyError, TypeError, ValueError):
        raise NormaliseError(f"swing {swing.get('id')!r}: every frame needs a time t") from None
    if not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
        raise NormaliseError(f"swing {swing.get('id')!r}: frame times must increase")
    return t


def phase_time(t_ms: np.ndarray, knots_ms: list[float]) -> np.ndarray:
    """Piecewise-linear phase time through (knots_ms[i], i); before the top at the forward swing's mean rate
    (top to contact = 2), after the finish at the follow-through's rate."""
    k = np.asarray(knots_ms, dtype=float)
    if len(k) != len(PHASES) or not np.all(np.diff(k) > 0):
        raise NormaliseError(f"phase marks must come in order (top < forward < contact < finish), got {k.tolist()} ms")
    t_ms = np.asarray(t_ms, dtype=float)
    y = np.arange(len(k), dtype=float)
    out = np.interp(t_ms, k, y)
    lo, hi = t_ms < k[0], t_ms > k[-1]
    out[lo] = 2.0 * (t_ms[lo] - k[0]) / (k[2] - k[0])
    out[hi] = y[-1] + (t_ms[hi] - k[-1]) / (k[-1] - k[-2])
    return out


def normalise(swing: dict, *, hand: str | None = None, t_contact_s: float | None = None,
              contact_rule: str = "sound", hit_id: str | None = None) -> NormalSwing:
    """The swing in the common frame (see the module docstring).

    hand: session.yaml's hand for the hit's block ("R"/"L" or "right"/"left"); it wins over the swing's own.
    t_contact_s: the hit table's contact time (when the racket's sound reached the phone), on the frames' clock;
        contact is that less the sound's travel the file records (measure.timing.moment_of_contact).
    """
    if contact_rule not in CONTACT_RULES:
        raise NormaliseError(f"contact_rule must be one of {CONTACT_RULES}, not {contact_rule!r}")
    try:
        real_hand = swing_hand(swing, hand)
    except ValueError as exc:
        raise NormaliseError(str(exc)) from None
    righty = right_hand_swing(swing, real_hand)
    t = _times(righty)
    P = to_array(righty)
    try:
        Q = court_axes(P)
    except ValueError as exc:
        raise NormaliseError(f"swing {swing.get('id')!r}: {exc}") from None
    hip = (Q[:, L_HIP] + Q[:, R_HIP]) / 2
    if not np.isfinite(hip).all(axis=1).any():
        raise NormaliseError(f"swing {swing.get('id')!r}: the hips are never tracked")
    Q = Q - hip[:, None, :]
    fps = float(1.0 / np.median(np.diff(t)))
    track = Track(id=str(swing.get("id")), t=t, world=Q[:, :33], fps_real=fps, hand="R")

    if contact_rule == "sound":
        tc = moment_of_contact(t_contact_s, swing)
        if tc is not None and t[0] <= tc <= t[-1]:
            contact_t, frame = tc, int(np.argmin(np.abs(t - tc)))
            contact_from = "sound (the hit's t_contact_s less the sound's travel to the phone)"
        else:
            cf = swing.get("contactFrame")
            if isinstance(cf, bool) or not isinstance(cf, int) or not 0 <= cf < len(t):
                raise NormaliseError(f"swing {swing.get('id')!r} has neither a sound contact time inside the clip "
                                     "nor a usable contactFrame")
            contact_t, frame = float(t[cf]), cf
            contact_from = ("contactFrame (no t_contact_s given)" if tc is None
                            else "contactFrame (t_contact_s falls outside the clip)")
        try:
            marks = phase_marks(track, contact=frame)
        except ValueError as exc:
            raise NormaliseError(f"swing {swing.get('id')!r}: {exc}") from None
    else:
        try:
            marks = phase_marks(track)
        except ValueError as exc:
            raise NormaliseError(f"swing {swing.get('id')!r}: {exc}") from None
        contact_t = float(t[marks["contact"]])
        contact_from = "peak racket-hand speed (the PRO SHAPE rule)"

    t_ms = (t - contact_t) * 1000.0
    knots = [float(t_ms[marks["top"]]), float(t_ms[marks["forward"]]), 0.0, float(t_ms[marks["finish"]])]
    phase = phase_time(t_ms, knots)
    frames = {p: int(marks[p]) for p in PHASES}
    meta = {k: marks[k] for k in ("peak_speed", "forward_s", "top_to_contact_s", "swing_s")}
    return NormalSwing(hit_id=str(hit_id if hit_id is not None else swing.get("id")), hand=real_hand,
                       mirrored=real_hand == "L", P=Q, t=t, t_ms=t_ms, phase=phase, marks=frames,
                       mark_ms=dict(zip(PHASES, knots)), contact_rule=contact_rule, contact_from=contact_from,
                       fps_real=fps, meta=meta)


def warp(norm: NormalSwing, grid: np.ndarray | list[float] = PHASE_GRID) -> np.ndarray:
    """The joints at each phase time in grid, (len(grid), 35, 3), linear between frames; NaN outside the swing."""
    g = np.asarray(grid, dtype=float)
    out = np.full((len(g), norm.P.shape[1], 3), np.nan)
    for j in range(norm.P.shape[1]):
        for d in range(3):
            y = norm.P[:, j, d]
            ok = np.isfinite(y)
            if ok.sum() >= 2:
                x = norm.phase[ok]
                col = np.interp(g, x, y[ok], left=np.nan, right=np.nan)
                out[:, j, d] = col
    return out


# ---- per-hit skeleton files ------------------------------------------------------------------------------

def skeleton_path(session: str, hit_id: str, sessions_dir: Path = PROCESSED_SESSIONS) -> Path:
    for what, value in (("session", session), ("hit_id", hit_id)):
        if not isinstance(value, str) or not SAFE_ID.match(value):
            raise ValueError(f"{what} {value!r} is not a plain name (letters, digits, '.', '_' and '-')")
    return sessions_dir / session / "swings" / f"{hit_id}.json"


def load_skeleton(session: str, hit_id: str, sessions_dir: Path = PROCESSED_SESSIONS) -> dict | None:
    """One hit's Swing from data/processed/sessions/<session>/swings/<hit_id>.json, or None when there is none."""
    path = skeleton_path(session, hit_id, sessions_dir)
    if not path.is_file():
        return None
    try:
        swing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return swing if isinstance(swing, dict) and isinstance(swing.get("frames"), list) else None


def normalise_row(row: dict[str, Any], swing: dict, hand: str | None = None,
                  contact_rule: str = "sound") -> NormalSwing:
    """normalise() for one hit-table row and its skeleton: the row's own contact time and hit id."""
    return normalise(swing, hand=hand, t_contact_s=row.get("t_contact_s"), contact_rule=contact_rule,
                     hit_id=str(row.get("hit_id")))


__all__ = ["CONTACT_RULES", "NormalSwing", "NormaliseError", "PHASE_GRID", "PHASE_TIME", "load_skeleton",
           "normalise", "normalise_row", "phase_time", "skeleton_path", "warp"]
