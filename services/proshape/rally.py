"""Which shot did a pro actually play? Labelled by where the next ball was hit.

Pros hit drives, crosscourts, drops, boasts, lobs and volleys in a match, often
with the same preparation. A template that mixes them would quietly describe no
shot at all, and Ghost coaches one shot: the straight forehand drive. There is no
ball tracking, so the label comes from something the code can measure: in squash
the players must hit alternately, so the next swing in the rally is the
opponent's, and where the opponent stands when they hit it says where the ball
went.

  next hit at the back, same side as the hitter      straight drive (lob if slow)
  next hit at the back, other side                   crosscourt (lob if slow)
  next hit at the front, same side                   straight drop
  next hit at the front, other side                  boast or crosscourt drop
  anything else                                      unknown, left out

Not every swing the pose finds is a hit: the player waiting at the T moves the racket too. Before chaining,
mark_hits drops swings within NEAR_MID_M of the middle line (where the waiting player stands), and when swings come
closer together than SAME_HIT_S it keeps only the one farthest from the middle line. Both rules were measured on
aryan's labels (3 Dec 2026, match swings): 33 of 46 "no shot" swings and 7 of 16 swings that boxed the opponent are
dropped, 27 of 36 real hits by the boxed player are kept, and the next-ball rule names 13 of the 37 shot types aryan
gave instead of 9 (12 right). The hits it drops stand near the middle line, where the rule below names no shot anyway.

A swing is unknown when there is no next hit within MAX_GAP_S, the next swing is
by the same player (a swing was missed, so the chain is broken), the camera cut
in between, a player stands near the middle line, or the opponent took the ball
in mid-court (a volley or an intercept). Unknown swings are left out, never
guessed.

The thresholds are first guesses from court geometry, marked as such. label.py
measures how often this rule agrees with a person watching the same swings.
"""

from __future__ import annotations

import numpy as np

from proshape.court import MID_X, SHORT_Y
from proshape.joints import normalise

MIN_GAP_S = 0.35        # faster than any shot reaching the opponent: a double-counted swing
MAX_GAP_S = 3.0         # longer: the rally ended or a hit was missed
DEEP_Y = 6.5            # GUESS: the opponent hits from beyond this (m from the front wall) = the ball went deep
FRONT_Y = 4.5           # GUESS: the opponent hits from in front of this = the ball went short
MIN_SIDE_M = 0.5        # GUESS: closer than this to the middle line, the side is unclear
MAX_DRIVE_GAP_S = 1.9   # GUESS: a deep ball that takes longer to be hit back is a lob
NEAR_MID_M = 0.5        # measured: aryan's "no shot" swings stand a median 0.35 m from the middle line, real hits 1.22 m
SAME_HIT_S = MIN_GAP_S  # swings closer together than this are one hit
DRIVE = "straight-drive"
LABELS = (DRIVE, "straight-lob", "crosscourt-drive", "crosscourt-lob", "straight-drop",
          "boast-or-cross-drop", "unknown")

REPLAY_WINDOW_S = 120.0
REPLAY_FLOOR_M = 0.3
REPLAY_POSE = 0.06      # mean joint distance at contact and finish, torso lengths
POSE_JOINTS = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)


def _side(x: float) -> int:
    d = x - MID_X
    return 0 if abs(d) < MIN_SIDE_M else int(np.sign(d))


def _clear_between(t: np.ndarray, main: np.ndarray | None, cut: np.ndarray | None,
                   t0: float, t1: float) -> bool:
    if main is None and cut is None:
        return True
    sel = (t >= t0) & (t <= t1)
    if main is not None and not np.asarray(main)[sel].all():
        return False
    if cut is not None and np.asarray(cut)[sel].any():
        return False
    return True


def outcome(hit: dict, nxt: dict | None, t: np.ndarray | None = None, main: np.ndarray | None = None,
            cut: np.ndarray | None = None) -> dict:
    """Shot label for one swing, from the next swing in the rally."""
    out = {"label": "unknown", "why": "", "zone": None}
    if hit.get("floor") is not None:
        out["zone"] = "back" if hit["floor"][1] >= SHORT_Y else "front"
    if nxt is None:
        out["why"] = "no next hit"
        return out
    gap = float(nxt["t_clip"] - hit["t_clip"])
    out["gap_s"] = round(gap, 3)
    if gap < MIN_GAP_S or gap > MAX_GAP_S:
        out["why"] = f"next hit {gap:.2f} s later"
        return out
    if nxt.get("slot") == hit.get("slot"):
        out["why"] = "next swing by the same player (a hit was missed)"
        return out
    if t is not None and not _clear_between(t, main, cut, hit["t_clip"], nxt["t_clip"]):
        out["why"] = "camera cut or other view in between"
        return out
    if hit.get("floor") is None or nxt.get("floor") is None:
        out["why"] = "feet not on the court map"
        return out
    (hx, _), (nx, ny) = hit["floor"], nxt["floor"]
    out["next"] = [round(nx, 2), round(ny, 2)]
    sh, sn = _side(hx), _side(nx)
    if sh == 0 or sn == 0:
        out["why"] = "a player near the middle line"
        return out
    if ny >= DEEP_Y:
        depth = "deep"
    elif ny <= FRONT_Y:
        depth = "front"
    else:
        out["why"] = "next ball taken in mid-court (volley or intercept)"
        return out
    same = sh == sn
    slow = gap > MAX_DRIVE_GAP_S
    if depth == "deep":
        out["label"] = ("straight" if same else "crosscourt") + ("-lob" if slow else "-drive")
    else:
        out["label"] = "straight-drop" if same else "boast-or-cross-drop"
    out["why"] = "next hit position"
    return out


def _from_middle(s: dict) -> float:
    return abs(float(s["floor"][0]) - MID_X) if s.get("floor") is not None else -1.0


def mark_hits(swings: list[dict]) -> None:
    """Set "hit" on every swing in place, with "not_hit_why" when it is not one (see the module notes)."""
    for s in swings:
        if s.get("floor") is not None and _from_middle(s) < NEAR_MID_M:
            s["hit"], s["not_hit_why"] = False, "near the middle line, where the player waiting at the T stands"
        else:
            s["hit"] = True
            s.pop("not_hit_why", None)
    live = sorted((s for s in swings if s["hit"]), key=lambda s: s["t_clip"])
    i = 0
    while i < len(live):
        j = i
        while j + 1 < len(live) and live[j + 1]["t_clip"] - live[j]["t_clip"] < SAME_HIT_S:
            j += 1
        group = live[i:j + 1]
        best = max(group, key=_from_middle)
        for s in group:
            if s is not best:
                s["hit"] = False
                s["not_hit_why"] = (f"another swing {abs(s['t_clip'] - best['t_clip']):.2f} s away stands farther "
                                    "from the middle line")
        i = j + 1


def label_rally(swings: list[dict], t: np.ndarray | None = None, main: np.ndarray | None = None,
                cut: np.ndarray | None = None) -> list[dict]:
    """Label every swing in place and return them sorted by time. Swings marked "hit": False (mark_hits) are left
    out of the chain and labelled unknown; without marks every swing counts as a hit."""
    ordered = sorted(swings, key=lambda s: s["t_clip"])
    hits = [s for s in ordered if s.get("hit", True)]
    for i, s in enumerate(hits):
        s["outcome"] = outcome(s, hits[i + 1] if i + 1 < len(hits) else None, t, main, cut)
    for s in ordered:
        if not s.get("hit", True):
            zone = None if s.get("floor") is None else ("back" if s["floor"][1] >= SHORT_Y else "front")
            s["outcome"] = {"label": "unknown", "why": f"not a hit: {s.get('not_hit_why', '')}", "zone": zone}
    return ordered


def _pose(s: dict) -> np.ndarray | None:
    tr, marks = s.get("_track"), s.get("marks")
    if tr is None or not marks:
        return None
    return np.stack([normalise(tr.world, marks[p])[list(POSE_JOINTS)] for p in ("contact", "finish")])


def drop_replays(swings: list[dict]) -> int:
    """A replay from the main camera shows a swing a second time. Mark the later copy of any
    accepted swing that matches an earlier one in floor position and pose. Returns the count."""
    kept: list[tuple[dict, np.ndarray]] = []
    n = 0
    for s in sorted(swings, key=lambda s: s["t_clip"]):
        if not s.get("ok") or s.get("floor") is None:
            continue
        pose = _pose(s)
        if pose is None:
            continue
        twin = None
        for k, kp in kept:
            if s["t_clip"] - k["t_clip"] > REPLAY_WINDOW_S:
                continue
            if np.hypot(s["floor"][0] - k["floor"][0], s["floor"][1] - k["floor"][1]) > REPLAY_FLOOR_M:
                continue
            with np.errstate(invalid="ignore"):
                d = float(np.nanmean(np.linalg.norm(pose - kp, axis=-1)))
            if np.isfinite(d) and d < REPLAY_POSE:
                twin = k
                break
        if twin is None:
            kept.append((s, pose))
        else:
            s["ok"] = False
            s.setdefault("reasons", []).append(f"repeat of {twin['id']} (replay)")
            n += 1
    return n
