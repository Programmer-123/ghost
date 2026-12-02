"""Ghost and fault injector: change a swing's skeleton by a known amount. Owner: aryan.

One function, two jobs:
- Fault injector: take a good swing and add a fault of known size
  (e.g. elbow bend +12 deg) to make labelled synthetic training data (physics/synth.py).
- Ghost: take the player's swing and apply the opposite edit to show the fix
  (e.g. apply_fix(swing, "straighten_elbow", 12)).

How bone lengths stay fixed: every edit rotates a rigid part of the body around a
joint (forearm about the elbow, hand about the wrist, upper body or legs about the hips).
A rotation can't change the distance between two points, so no bone stretches. The one
exception is contact_shift, which replays the whole swing a few ms earlier or later: between
two frames it interpolates, which can shorten a fast-turning bone very slightly (the chord of
its turn in one frame) and never lengthens one.

Each edit fades in and out with a smooth cosine ramp so the replay never jumps.

Timing uses `fps_real`, the REAL capture rate (120 for a 4x slow-mo clip rendered at
30 fps). If it isn't given we use swing["fps"].
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from physics.metrics import (
    RELEASE_WINDOW_MS, contact_frame, front_foot, hand_vs_front_foot, real_fps, shoulder_coil, shoulder_yaw,
    stance_angle, wrist_angle,
)
from physics.skeleton import (
    ARM, L_HIP, R_HIP, RACKET_THROAT, RACKET_TIP, UPPER_BODY, from_array, mid,
    rotate, swing_hand, to_array, up_vector,
)

# Hips, legs and feet: what turns when the stance opens or closes. The upper body stays put.
LOWER_BODY = list(range(L_HIP, 33))

# Signed edits. The sign says which way; a fault and its fix are the same edit with
# opposite signs.
EDITS = {
    "elbow_bend": {
        "unit": "deg", "max_abs": 60.0,
        "doc": "+ bends the hitting elbow more around contact, - straightens it",
    },
    "shoulder_turn": {
        "unit": "deg", "max_abs": 60.0,
        "doc": "+ turns the shoulders further in the backswing, - turns them less. "
               "Full size at the top of the backswing, zero at contact (unless contact_turn_deg "
               "holds a turn at contact: then the coil still changes by exactly the size).",
    },
    "wrist_early": {
        "unit": "ms", "max_abs": 150.0,
        "doc": "+ breaks (uncocks) the wrist earlier, - holds the wrist cock longer",
    },
    "stance_open": {
        "unit": "deg", "max_abs": 90.0,  # the whole range: 0 = side-on, 90 = square
        "doc": "+ opens the stance (feet more square to the shot), - closes it (more side-on). "
               "Turns the hips and legs about the hip centre; blends in before contact and holds.",
    },
    "wrist_roll": {
        "unit": "deg", "max_abs": 90.0,
        "doc": "+ rolls the forearm over more through contact (pronation, which tilts a forehand's face "
               "down: closes it), - less (a firmer wrist, the face more open). The camera can't see "
               "forearm roll, so no joint moves: the PREDICTED ball carries the change "
               "(coach/rules_fix.py for the agent; compare() via physics/wrist_face.py). Needs watch data.",
    },
    "contact_shift": {
        "unit": "m", "max_abs": 0.5,
        "doc": "+ meets the ball further in front of the front foot (towards the front wall), - lets it "
               "come further back. The whole swing is replayed a little earlier or later, so at the "
               "contact frame the hitting wrist sits exactly `size` further along the floor towards the "
               "front wall against the front ankle (physics/metrics.py hand_vs_front_foot, the hit "
               "table's hand_vs_front_foot_m). The ball still arrives at the same frame.",
    },
}

# Coaching fixes the ghost can show: fix id -> (edit id, sign of the amount).
FIXES = {
    "straighten_elbow": ("elbow_bend", -1.0),
    "bend_elbow": ("elbow_bend", +1.0),
    "turn_shoulders_more": ("shoulder_turn", +1.0),
    "turn_shoulders_less": ("shoulder_turn", -1.0),
    "hold_wrist_cock": ("wrist_early", -1.0),
    "close_stance": ("stance_open", -1.0),
    "firm_wrist": ("wrist_roll", -1.0),
    # The blind trial's faults (late, early, open and closed) each need their own fix.
    "contact_forward": ("contact_shift", +1.0),  # meet the ball further in front: fixes late contact
    "contact_back": ("contact_shift", -1.0),  # let the ball come further back: fixes early contact
    "close_face": ("wrist_roll", +1.0),  # roll over more, face tilted down: fixes an open face
    "open_face": ("wrist_roll", -1.0),  # roll over less, face tilted up: fixes a closed face
}

# Elbow edit timing (ms around contact): full strength from 100 ms before to 50 ms after.
ELBOW_FULL_MS = (100.0, 50.0)
ELBOW_RAMP_MS = 150.0
# Stance edit timing (ms before contact): full strength from 200 ms before contact to the
# end, after a 300 ms ramp, so the ghost steps into the new stance during the backswing.
STANCE_FULL_MS = 200.0
STANCE_RAMP_MS = 300.0
# A shoulder turn held at contact (contact_turn_deg) stays at full size until this many ms after
# contact, then fades out over SHOULDER_FADE_MS in the follow-through (the elbow edit's timing).
SHOULDER_HOLD_AFTER_MS = ELBOW_FULL_MS[1]
SHOULDER_FADE_MS = ELBOW_RAMP_MS
# Contact-shift timing: the swing runs fully shifted from this many ms before contact to the end,
# after a ramp of at least CONTACT_RAMP_MS (3 x the shift when that is longer, so the replay's
# time never runs backwards). The shift is searched within CONTACT_MAX_SHIFT_MS of contact.
CONTACT_FULL_MS = 300.0
CONTACT_RAMP_MS = 300.0
CONTACT_MAX_SHIFT_MS = 150.0
CONTACT_SEARCH_STEP_MS = 0.25


def _envelope(n: int, fps: float, centre: int, before_ms: float, after_ms: float,
              ramp_ms: float, hold_after: bool = False) -> np.ndarray:
    """Weight per frame: 1 inside [centre-before, centre+after], cosine ramps to 0 outside."""
    t = (np.arange(n) - centre) / fps * 1000.0
    w = np.zeros(n)
    w[(t >= -before_ms) & (t <= after_ms)] = 1.0
    rise = (t < -before_ms) & (t > -before_ms - ramp_ms)
    w[rise] = 0.5 - 0.5 * np.cos(np.pi * (t[rise] + before_ms + ramp_ms) / ramp_ms)
    if hold_after:
        w[t > after_ms] = 1.0
    else:
        fall = (t > after_ms) & (t < after_ms + ramp_ms)
        w[fall] = 0.5 + 0.5 * np.cos(np.pi * (t[fall] - after_ms) / ramp_ms)
    return w


def _hinge_axes(a: np.ndarray, b: np.ndarray, min_sin: float = 0.05) -> np.ndarray:
    """Per-frame unit axis (a x b) for bending segment b relative to segment a.

    Rotating b by +x about this axis opens the angle between a and b by x.
    Where a and b are nearly in line (straight arm) the cross product is meaningless,
    so we borrow the nearest good frame's axis and make it perpendicular to b.
    NaN where no axis is available.
    """
    n = len(a)
    ax = np.cross(a, b)
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.linalg.norm(ax, axis=1)
        lens = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        good = np.isfinite(norm) & (lens > 0) & (norm > min_sin * lens)
        out = np.full((n, 3), np.nan)
        if not good.any():
            return out
        out[good] = ax[good] / norm[good, None]
        idx, bad = np.flatnonzero(good), np.flatnonzero(~good)
        if len(bad):
            pos = np.searchsorted(idx, bad)
            left = idx[np.clip(pos - 1, 0, len(idx) - 1)]
            right = idx[np.clip(pos, 0, len(idx) - 1)]
            near = np.where(np.abs(bad - left) <= np.abs(right - bad), left, right)
            borrowed = out[near]
            bn = b[bad] / np.linalg.norm(b[bad], axis=1, keepdims=True)
            borrowed = borrowed - np.sum(borrowed * bn, axis=1, keepdims=True) * bn
            bl = np.linalg.norm(borrowed, axis=1, keepdims=True)
            out[bad] = np.where(bl > 1e-6, borrowed / bl, np.nan)
    return out


def _bend(P: np.ndarray, joint: int, a: np.ndarray, b: np.ndarray, subtree: list[int],
          delta: np.ndarray) -> None:
    """Rotate `subtree` about `joint` so the angle between segments a and b opens by `delta`
    radians per frame (negative closes it). Clamped so a limb never folds through itself.
    Edits P in place."""
    axes = _hinge_axes(a, b)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    phi = np.arccos(np.clip(cos, -1, 1))
    delta = np.clip(delta, -phi, np.pi - phi)
    for i in range(len(P)):
        if not (np.isfinite(delta[i]) and delta[i] != 0 and np.isfinite(axes[i]).all()
                and np.isfinite(P[i, joint]).all()):
            continue
        P[i, subtree] = rotate(P[i, subtree], P[i, joint], axes[i], delta[i])


def _elbow_bend(P, size, *, hand, contact, fps, up):
    j = ARM[hand]
    upper = P[:, j["el"]] - P[:, j["sh"]]
    fore = P[:, j["wr"]] - P[:, j["el"]]
    w = _envelope(len(P), fps, contact, *ELBOW_FULL_MS, ELBOW_RAMP_MS)
    # Opening the upper-arm/forearm direction angle closes the inside elbow angle: + = more bend.
    hand_and_racket = [j["wr"], j["pinky"], j["index"], j["thumb"], RACKET_TIP, RACKET_THROAT]
    _bend(P, j["el"], upper, fore, hand_and_racket, np.radians(size) * w)


def _shoulder_turn(P, size, *, hand, contact, fps, up, contact_turn_deg=0.0):
    yaw = shoulder_yaw(P, up)
    _, turn = shoulder_coil(yaw, contact)
    if abs(turn) < 1.0:
        raise ValueError("the shoulders don't turn before contact, so there is no turn to change")
    if size <= -abs(turn):
        raise ValueError(f"can't reduce the shoulder turn by {-size:g} deg: it is only {abs(turn):.0f} deg")
    # Scale the coil: every frame before contact keeps its share of the turn, so the
    # top of the backswing moves by exactly `size` and contact doesn't move at all.
    s = np.sign(turn)
    w = np.zeros(len(P))
    pre = slice(0, contact + 1)
    w[pre] = np.clip(s * (yaw[pre] - yaw[contact]) / abs(turn), 0, 1)
    deg = s * size * np.nan_to_num(w)
    # contact_turn_deg: how much further the shoulders have turned through at contact (+ = more
    # open, - = less). Added to every frame up to contact, so it blends in with the scaled coil
    # (top of the backswing size + hold, contact hold) and the coil still changes by exactly
    # `size`; held to SHOULDER_HOLD_AFTER_MS after contact, then faded out in the follow-through.
    # Turning through is the heading's way from the top of the backswing to contact: -s.
    if contact_turn_deg:
        hold = _envelope(len(P), fps, contact, np.inf, SHOULDER_HOLD_AFTER_MS, SHOULDER_FADE_MS)
        deg = deg - s * contact_turn_deg * hold
    beta = np.radians(deg)
    centre = mid(P, L_HIP, R_HIP)
    for i in np.flatnonzero(beta):
        if np.isfinite(centre[i]).all():
            P[i, UPPER_BODY] = rotate(P[i, UPPER_BODY], centre[i], up, beta[i])


def _wrist_early(P, size, *, hand, contact, fps, up):
    j = ARM[hand]
    th = np.radians(wrist_angle(P, hand))
    ok = np.isfinite(th)
    if ok.sum() < 2:
        raise ValueError("the hitting wrist and hand aren't visible, so the wrist can't be edited")
    # Time-shift the wrist-angle curve: the new angle at time t is the old angle at
    # t + size. Full shift from the release window to the end; a ramp before it
    # (long enough that time never runs backwards).
    n = len(P)
    ramp = max(200.0, 3.0 * abs(size))
    w = _envelope(n, fps, contact, RELEASE_WINDOW_MS[0], 0.0, ramp, hold_after=True)
    t = np.arange(n) / fps
    tau = np.clip(t + size / 1000.0 * w, t[0], t[-1])
    target = np.interp(tau, t[ok], th[ok])
    fore = P[:, j["wr"]] - P[:, j["el"]]
    hand_dir = P[:, j["index"]] - P[:, j["wr"]]
    # Opening the forearm/hand direction angle by d closes the inside wrist angle by d.
    _bend(P, j["wr"], fore, hand_dir,
          [j["pinky"], j["index"], j["thumb"], RACKET_TIP, RACKET_THROAT], th - target)


def _stance_open(P, size, *, hand, contact, fps, up):
    ang = stance_angle(P, hand, contact, up)
    if not np.isfinite(ang):
        raise ValueError("the feet or the hitting arm aren't visible at contact, so the stance can't be edited")
    if size < 0 and -size > abs(ang):
        raise ValueError(f"can't close the stance by {-size:g} deg: it is only {abs(ang):.0f} deg open")
    if size > 0 and abs(ang) + size > 90.0:
        raise ValueError(f"can't open the stance by {size:g} deg: it is already {abs(ang):.0f} deg open "
                         "(90 = square to the shot)")
    # Turn the feet line away from the hitting direction to open, towards it to close.
    s = np.sign(ang) if ang != 0 else 1.0
    w = _envelope(len(P), fps, contact, STANCE_FULL_MS, 0.0, STANCE_RAMP_MS, hold_after=True)
    beta = np.radians(s * size) * w
    centre = mid(P, L_HIP, R_HIP)
    for i in np.flatnonzero(beta):
        if np.isfinite(centre[i]).all():
            P[i, LOWER_BODY] = rotate(P[i, LOWER_BODY], centre[i], up, beta[i])


def _wrist_roll(P, size, *, hand, contact, fps, up):
    """No joint moves: the pose has no forearm roll. compare() reads the edit (physics/wrist_face.py)."""


def _sample(P: np.ndarray, src: np.ndarray) -> np.ndarray:
    """P read at fractional frame positions `src` (one per output frame), linear between the two
    neighbouring frames. A point missing on one of them takes the other frame's value when that
    frame is the nearer one, else stays missing, so a lost point never spreads past its own frame."""
    n = len(P)
    s = np.clip(np.asarray(src, dtype=float), 0.0, n - 1.0)
    i0 = np.floor(s).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    f = (s - i0)[:, None, None]
    A, B = P[i0], P[i1]
    a_ok = np.isfinite(A).all(axis=2, keepdims=True)
    b_ok = np.isfinite(B).all(axis=2, keepdims=True)
    with np.errstate(invalid="ignore"):
        mixed = (1.0 - f) * A + f * B
    nearer_a = f < 0.5
    return np.where(a_ok & b_ok, mixed,
                    np.where(nearer_a & a_ok, A, np.where(~nearer_a & b_ok, B, np.nan)))


def _contact_shift(P, size, *, hand, contact, fps, up):
    """Replay the swing shifted in time so the wrist meets the ball `size` m further in front of the
    front ankle at the contact frame. Returns {"timeShiftMs": ...}: + = the ghost swings earlier."""
    foot = front_foot(P, hand, contact, up)
    now = hand_vs_front_foot(P, hand, contact, up, foot=foot)
    if not np.isfinite(now):
        raise ValueError("the hitting wrist or the front foot isn't visible at contact, "
                         "so the contact point can't be moved")
    target = now + size

    def ahead(shift_ms: np.ndarray) -> np.ndarray:
        """hand_vs_front_foot at the contact frame when the swing is read shift_ms later."""
        Q = _sample(P, contact + np.asarray(shift_ms, dtype=float) * fps / 1000.0)
        return np.array([hand_vs_front_foot(Q, hand, i, up, foot=foot) for i in range(len(Q))])

    # Search a fine grid of time shifts for the one nearest zero that puts the wrist on target.
    grid = np.arange(-CONTACT_MAX_SHIFT_MS, CONTACT_MAX_SHIFT_MS + CONTACT_SEARCH_STEP_MS / 2,
                     CONTACT_SEARCH_STEP_MS)
    miss = ahead(grid) - target
    ok = np.isfinite(miss)
    cross = np.flatnonzero(ok[:-1] & ok[1:] & (np.sign(miss[:-1]) != np.sign(miss[1:])))
    if not len(cross):
        reach = ahead(grid)[ok]
        span = (f"{reach.min():+.2f} to {reach.max():+.2f} m" if len(reach) else "nowhere measurable")
        raise ValueError(f"can't move the contact point {size:+.2f} m: within {CONTACT_MAX_SHIFT_MS:g} ms of "
                         f"contact the wrist only reaches {span} against the front foot (now {now:+.2f} m)")
    i = cross[np.argmin(np.minimum(np.abs(grid[cross]), np.abs(grid[cross + 1])))]
    lo, hi, m_lo = grid[i], grid[i + 1], miss[i]
    for _ in range(50):  # bisection: the reading is piecewise linear between frames, so this is exact
        mid_ms = 0.5 * (lo + hi)
        m = float(ahead(np.array([mid_ms]))[0] - target)
        if m == 0.0:
            lo = hi = mid_ms
            break
        if np.sign(m) == np.sign(m_lo):
            lo, m_lo = mid_ms, m
        else:
            hi = mid_ms
    shift_ms = 0.5 * (lo + hi)
    # Ramp the shift in during the backswing, hold it through contact to the end.
    ramp = max(CONTACT_RAMP_MS, 3.0 * abs(shift_ms))
    w = _envelope(len(P), fps, contact, CONTACT_FULL_MS, 0.0, ramp, hold_after=True)
    P[:] = _sample(P.copy(), np.arange(len(P)) + shift_ms * fps / 1000.0 * w)
    return {"timeShiftMs": round(float(shift_ms), 2)}


_EDIT_FUNCS = {"elbow_bend": _elbow_bend, "shoulder_turn": _shoulder_turn, "wrist_early": _wrist_early,
               "stance_open": _stance_open, "wrist_roll": _wrist_roll, "contact_shift": _contact_shift}


def edit_swing(swing: dict, edits: Mapping[str, float], fps_real: float | None = None,
               hand: str | None = None, *, contact_turn_deg: float = 0.0) -> dict:
    """Return a new swing with the edits applied, in order. Never mutates the input.

    edits: e.g. {"elbow_bend": 12, "shoulder_turn": -15, "wrist_early": 40, "stance_open": -20},
        or {"contact_shift": 0.1} to meet the ball 10 cm further in front of the front foot.
    fps_real: real capture rate (frames per real second). Default: swing["fps"].
    hand: "R" or "L". Default: the hand the pipeline recorded, else whichever wrist moves fastest.
    contact_turn_deg: for a shoulder_turn edit only (its size may be 0: the hold alone), a turn
        held at contact (+ = shoulders turned further through, more open; - = less). The coil
        still changes by exactly the edit's size.

    The result carries `contactFrame` (filled in if the input lacked it),
    `synthetic: true`, and an `edits` list saying what was changed (a contact_shift entry also
    says how many ms earlier the ghost swings, `timeShiftMs`).
    """
    if not swing.get("frames"):
        raise ValueError("swing has no frames")
    for k, v in edits.items():
        if k not in EDITS:
            raise ValueError(f"unknown edit {k!r}; known edits: {', '.join(EDITS)}")
        if not np.isfinite(v) or abs(v) > EDITS[k]["max_abs"]:
            raise ValueError(f"{k} must be within +/-{EDITS[k]['max_abs']:g} {EDITS[k]['unit']}, got {v}")
    if contact_turn_deg:
        lim = EDITS["shoulder_turn"]["max_abs"]
        if "shoulder_turn" not in edits:
            raise ValueError("contact_turn_deg only works with a shoulder_turn edit")
        if not np.isfinite(contact_turn_deg) or abs(contact_turn_deg) > lim:
            raise ValueError(f"contact_turn_deg must be within +/-{lim:g} deg, got {contact_turn_deg}")
    P = to_array(swing)
    fps = real_fps(swing, fps_real)
    hand = hand or swing_hand(swing, P)
    contact = contact_frame(swing, P, hand)
    up = up_vector(P)
    held = {"contact_turn_deg": float(contact_turn_deg)} if contact_turn_deg else {}
    notes: dict[str, dict] = {}
    for k, v in edits.items():
        if v != 0 or (k == "shoulder_turn" and held):
            note = _EDIT_FUNCS[k](P, float(v), hand=hand, contact=contact, fps=fps, up=up,
                                  **(held if k == "shoulder_turn" else {}))
            if note:
                notes[k] = note
    out = from_array(swing, P)
    out["contactFrame"] = contact
    out["synthetic"] = True
    out["edits"] = list(swing.get("edits") or []) + [
        {"id": k, "size": float(v), "unit": EDITS[k]["unit"],
         **({"contactTurnDeg": round(float(contact_turn_deg), 2)} if k == "shoulder_turn" and held else {}),
         **notes.get(k, {})}
        for k, v in edits.items()
    ]
    if "id" in swing:
        out["id"] = f"{swing['id']}+" + "+".join(f"{k}{v:+g}" for k, v in edits.items())
    return out


def inject_fault(swing: dict, fault_id: str, size: float, fps_real: float | None = None,
                 hand: str | None = None) -> dict:
    """Add one fault of known size, e.g. inject_fault(good, "elbow_bend", 12)."""
    return edit_swing(swing, {fault_id: size}, fps_real, hand)


def apply_fix(swing: dict, fix_id: str, amount: float, fps_real: float | None = None,
              hand: str | None = None, *, contact_turn_deg: float = 0.0) -> dict:
    """Return the ghost: the swing with one coaching fix applied. Never mutates the input.

    fix_id: one of FIXES, e.g. apply_fix(swing, "straighten_elbow", 12).
    contact_turn_deg: a shoulder turn held at contact (see edit_swing), e.g. to aim the ghost. For
        a fix other than the shoulder fixes it is added as a size-0 shoulder_turn edit after the
        fix, so the fix itself is unchanged and the backswing coil keeps its size.
    """
    if fix_id not in FIXES:
        raise ValueError(f"unknown fix {fix_id!r}; known fixes: {', '.join(FIXES)}")
    edit, sign = FIXES[fix_id]
    edits = {edit: sign * amount}
    if contact_turn_deg and edit != "shoulder_turn":
        edits["shoulder_turn"] = 0.0
    return edit_swing(swing, edits, fps_real, hand, contact_turn_deg=contact_turn_deg)
