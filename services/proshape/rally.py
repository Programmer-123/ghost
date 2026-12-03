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
mark_hits gives every swing a hit score in metres: how far the swinger stands from the middle line, minus NEAR_MID_M,
plus REL_WEIGHT times how much farther the swinger stands from the waiting spot behind the T (WAIT_Y) than the other
player does. The hitter is usually the one out of position; the one nearer the T is usually waiting. A score of 0 or
less is not a hit, and of swings closer together than SAME_HIT_S only the highest score is. A player who is not
tracked at contact takes their nearest tracked position within OTHER_WITHIN_S; without the other player the score is
the old middle-line rule. Measured on aryan's match labels against the middle-line rule alone. On the pose they were
made on: swings that boxed the opponent dropped 10 of 16 instead of 7, "no shot" swings dropped 37 of 46 instead of 33,
real hits kept 29 of 36 instead of 27 (10 labels better, 1 worse). On the 3 Dec pose rerun, of the 67 labels found
again: 5 of 10, 21 of 28 and 24 of 29 instead of 4, 19 and 23 (4 better, none worse).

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

from proshape.court import MID_X, SHORT_Y, Court, foot_pixels, on_court
from proshape.joints import normalise

MIN_GAP_S = 0.35        # faster than any shot reaching the opponent: a double-counted swing
MAX_GAP_S = 3.0         # longer: the rally ended or a hit was missed
DEEP_Y = 6.5            # GUESS: the opponent hits from beyond this (m from the front wall) = the ball went deep
FRONT_Y = 4.5           # GUESS: the opponent hits from in front of this = the ball went short
MIN_SIDE_M = 0.5        # GUESS: closer than this to the middle line, the side is unclear
MAX_DRIVE_GAP_S = 1.9   # GUESS: a deep ball that takes longer to be hit back is a lob
NEAR_MID_M = 0.5        # measured: aryan's "no shot" swings stand a median 0.35 m from the middle line, real hits 1.22 m
SAME_HIT_S = MIN_GAP_S  # swings closer together than this are one hit
WAIT_Y = 6.5            # measured without labels: in every frame of the 10 matches with both players tracked, the one
                        # nearer the middle line stands a median 6.54 m from the front wall (6.25 to 6.79 per match)
REL_WEIGHT = 0.25       # GUESS: 1 m farther from the waiting spot than the other player counts as 0.25 m
REL_CAP_M = 2.0         # GUESS: differences beyond this say nothing more
OTHER_WITHIN_S = 0.5    # GUESS: a player not tracked at contact takes their nearest tracked position this close in time
NO_FLOOR_SCORE = 0.05   # feet not on the court map: a weak hit, kept unless a located swing near it scores higher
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


def player_floors(court: Court, img: np.ndarray) -> np.ndarray:
    """Every player's floor position in every frame: (frames, players, 2) metres from img (frames, players, 33, 3),
    NaN where the feet are not tracked or land off the court (the same test as court.floor_position)."""
    xy = np.array(court.floor(foot_pixels(img)), dtype=float)
    xy[~np.isfinite(xy).all(axis=-1) | ~on_court(xy)] = np.nan
    return xy


def _nearest_floor(floors: np.ndarray, t: np.ndarray, frame: int, slot: int,
                   within_s: float = OTHER_WITHIN_S, half: int = 3) -> np.ndarray | None:
    """One player's floor position at a frame: the median of the tracked frames around the nearest tracked one within
    within_s, or None."""
    lo = int(np.searchsorted(t, t[frame] - within_s))
    hi = int(np.searchsorted(t, t[frame] + within_s, side="right"))
    seg = floors[lo:hi, slot]
    ok = np.flatnonzero(np.isfinite(seg[:, 0]))
    if not len(ok):
        return None
    c = ok[np.argmin(np.abs(ok + lo - frame))]
    return np.median(seg[ok[np.abs(ok - c) <= half]], axis=0)


def hit_score(s: dict, floors: np.ndarray | None = None, t: np.ndarray | None = None) -> tuple[float, str]:
    """How much a swing looks like the hit, in metres (above 0 = a hit), and why (see the module notes)."""
    wait = np.array([MID_X, WAIT_Y])
    me = None if s.get("floor") is None else np.asarray(s["floor"], dtype=float)
    other = None
    if floors is not None and t is not None and s.get("peak_frame") is not None and s.get("slot") is not None:
        f, slot = int(s["peak_frame"]), int(s["slot"])
        if me is None:
            me = _nearest_floor(floors, t, f, slot)
        for k in range(floors.shape[1]):
            p = None if k == slot else _nearest_floor(floors, t, f, k)
            if p is not None and (other is None or np.linalg.norm(p - wait) < np.linalg.norm(other - wait)):
                other = p
    if me is None:
        return NO_FLOOR_SCORE, "feet not on the court map"
    mid = abs(float(me[0]) - MID_X)
    score, why = mid - NEAR_MID_M, f"{mid:.2f} m from the middle line"
    if other is not None:
        rel = float(np.linalg.norm(me - wait) - np.linalg.norm(other - wait))
        score += REL_WEIGHT * float(np.clip(rel, -REL_CAP_M, REL_CAP_M))
        why += f", {abs(rel):.1f} m {'farther from' if rel >= 0 else 'nearer'} the T than the other player"
    return score, why


def mark_hits(swings: list[dict], floors: np.ndarray | None = None, t: np.ndarray | None = None) -> None:
    """Set "hit" and "hit_score" on every swing in place, with "not_hit_why" when it is not a hit (see the module
    notes). floors: player_floors for the clip and t its frame times; without them only the swinger's floor counts."""
    for s in swings:
        score, why = hit_score(s, floors, t)
        s["hit_score"] = round(score, 3)
        s["hit"] = score > 0
        if s["hit"]:
            s.pop("not_hit_why", None)
        else:
            s["not_hit_why"] = f"{why}: likely the player waiting at the T"
    kept: list[dict] = []
    for s in sorted((s for s in swings if s["hit"]), key=lambda s: (-s["hit_score"], s["t_clip"])):
        best = next((k for k in kept if abs(s["t_clip"] - k["t_clip"]) < SAME_HIT_S), None)
        if best is None:
            kept.append(s)
            continue
        s["hit"] = False
        s["not_hit_why"] = (f"another swing {abs(s['t_clip'] - best['t_clip']):.2f} s away is the likelier hit "
                            "(farther from the middle line, or with the other player nearer the T)")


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
