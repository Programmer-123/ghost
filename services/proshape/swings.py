"""Find swings in a pro clip, decide forehand or backhand, and check each is usable.

Candidates come from the player pipeline's own swing finder
(pipeline.segment.find_swings), run on the racket wrist. The racket hand is one per
player: from the clip list, or, when the list says auto, one hand for the whole clip
by a vote of the faster wrist over all its swings (never decided swing by swing: in a
backhand the free arm often moves faster than the racket arm). A close vote leaves
every swing out until the clip list says the hand.
Then each swing gets:
- shot: forehand, backhand or unknown, from the swing itself (strokes.py)
- quality: share of frames with the racket arm tracked, arm visibility, and a
  check that the tracked person did not jump to the other player
- slowdown: from the clip, or guessed from how long the swing takes (labelled
  as a guess)
- phase marks and shape features with their frame-rate bands. Below 100 real
  frames per second the swing is first put on a smooth 240 per second curve through
  its real frames (dense.py), exactly as the player's own low-rate clips are.
"""

from __future__ import annotations

import numpy as np

from pipeline.segment import find_swings, torso_px, wrist_speed
from proshape import hits, strokes
from proshape.joints import L_EL, L_SH, L_WR, R_EL, R_SH, R_WR, facing_consistency
from proshape.dense import DENSE_BELOW_FPS, DENSE_FPS, densify, nearest_index
from proshape.phases import phase_frames, phase_marks
from proshape.shape import measure
from proshape.skeleton import Track, from_raw

MIN_TRACKED = 0.8          # share of frames with the racket arm tracked
MIN_ARM_VIS = 0.35         # median visibility of racket shoulder, elbow and wrist (low from behind)
MAX_JUMP_TORSO = 0.6       # hip-centre jump between frames, in torso lengths
PRE_S, POST_S = 0.7, 0.5   # window around each peak, real seconds
SNAPS = (1, 2, 4, 5, 8, 10, 16, 20)
MIN_GUESS = 3.0            # only a clear slow-motion guess is applied; slow club swings look like 1.5-2.5x
MIN_BACKSWING_S = 0.08     # top to contact, real seconds
MIN_FOLLOW_S = 0.08        # contact to finish, real seconds
MIN_FACING = 0.3           # face must point roughly the way the body frame says
HAND_VOTE_MIN = 0.65       # share of swings whose faster wrist agrees, for an auto hand to count as clear


def snap_slowdown(guess: float) -> tuple[float, bool]:
    """Round a guessed slowdown to a common slow-motion factor when it is close to one."""
    if not np.isfinite(guess) or guess <= 0:
        return 1.0, False
    if guess < 1.35:
        return 1.0, True
    best = min(SNAPS, key=lambda s: abs(np.log(guess / s)))
    if abs(np.log(guess / best)) < np.log(1.3):
        return float(best), True
    return round(float(guess), 1), False


def _candidates(raw: dict, slowdown: float, hands: list[str]) -> list[dict]:
    found = []
    for hand in hands:
        wrist = R_WR if hand == "R" else L_WR
        sp = wrist_speed(raw, wrist=wrist, slowdown=slowdown)
        if not np.isfinite(sp).any():
            continue
        min_speed = float(np.clip(0.45 * np.nanpercentile(sp, 99.5), 1.0, 8.0))
        for c in find_swings(raw, slowdown=slowdown, min_speed=min_speed, wrist=wrist,
                             speed_fallback=True):
            found.append(dict(c, hand=hand))
    # The same swing found from both wrists: keep the faster wrist.
    found.sort(key=lambda c: c["speed"], reverse=True)
    gap = max(1, int(0.3 * float(raw["fps"]) * slowdown))
    kept = []
    for c in found:
        if all(abs(c["peak"] - k["peak"]) >= gap for k in kept):
            kept.append(c)
    return sorted(kept, key=lambda c: c["peak"])


def _quality(raw: dict, track: Track, start: int, end: int, hand: str) -> dict:
    arm = (R_SH, R_EL, R_WR) if hand == "R" else (L_SH, L_EL, L_WR)
    W = np.asarray(raw["world"])[start:end]
    tracked = float(np.isfinite(W[:, list(arm)]).all(axis=(1, 2)).mean()) if len(W) else 0.0
    vis = np.asarray(raw["vis"])[start:end][:, list(arm)] if raw.get("vis") is not None else None
    arm_vis = float(np.nanmedian(vis)) if vis is not None and vis.size else float("nan")
    img = np.asarray(raw["img"])[start:end]
    hips = (img[:, 23, :2] + img[:, 24, :2]) / 2
    torso = torso_px(img)
    jumps = np.linalg.norm(np.diff(hips, axis=0), axis=1) / torso if np.isfinite(torso) else np.array([])
    max_jump = float(np.nanmax(jumps)) if np.isfinite(jumps).any() else float("nan")
    reasons = []
    if tracked < MIN_TRACKED:
        reasons.append(f"racket arm tracked in {tracked:.0%} of frames")
    if np.isfinite(arm_vis) and arm_vis < MIN_ARM_VIS:
        reasons.append(f"arm visibility {arm_vis:.2f}")
    if np.isfinite(max_jump) and max_jump > MAX_JUMP_TORSO:
        reasons.append("tracking jumped between people")
    return {"tracked": tracked, "arm_visibility": arm_vis, "max_jump_torso": max_jump,
            "ok": not reasons, "reasons": reasons}


def vote_hand(cands: list[dict]) -> tuple[str, str, bool]:
    """One racket hand for a clip from swings found on both wrists: (hand, how, clear)."""
    n_r = sum(c["hand"] == "R" for c in cands)
    n = len(cands)
    if not n:
        return "R", "no swings to vote on", False
    hand = "R" if n_r >= n - n_r else "L"
    share = max(n_r, n - n_r) / n
    return hand, f"vote: faster wrist {hand} in {max(n_r, n - n_r)} of {n} swings", share >= HAND_VOTE_MIN


def analyse(raw: dict, sens: dict, hand: str = "auto", slowdown: float | None = None,
            fps_unique: float | None = None, clip_id: str = "clip", view: str = "behind",
            model: dict | None = None) -> dict:
    """All swings in one clip, each with shot, quality, marks and shape features. hand is the player's racket hand,
    or auto for one hand per clip by vote. view is where the camera stands (behind or front; anything else is read
    as behind). model is a trained stroke classifier (strokes.load_model), else the side rule decides."""
    fps = float(raw["fps"])
    guessed = slowdown is None
    use = 1.0 if guessed else float(slowdown)
    hand_from, hand_clear = "clip list", True
    if hand == "auto":
        hand, hand_from, hand_clear = vote_hand(_candidates(raw, use, ["R", "L"]))
    cands = _candidates(raw, use, [hand])
    note = ""
    if guessed and cands:
        guesses = []
        for c in cands:
            tr = from_raw(raw, c["hand"], 1.0, clip_id)
            pre, post = int(PRE_S * fps), int(POST_S * fps)
            w = tr.window(c["peak"] - pre, c["peak"] + post)
            try:
                m = phase_marks(w, contact=c["peak"] - max(0, c["peak"] - pre))
                guesses.append(m["top_to_contact_s"] / sens["top_to_contact_s"])
            except ValueError:
                pass
        raw_guess = float(np.median(guesses)) if guesses else 1.0
        use, snapped = snap_slowdown(raw_guess)
        if use < MIN_GUESS:
            note = (f"swings look {raw_guess:.1f}x slower than the reference; kept at 1x. "
                    "Set slowdown in clips.json if this clip is slow motion") if use > 1 else ""
            use = 1.0
        else:
            note = f"slowdown {use:g}x guessed from swing duration" + ("" if snapped else " (not a common factor)")
            cands = _candidates(raw, use, [hand])
    unique_ratio = (fps_unique / fps) if fps_unique else 1.0
    swings = []
    sig = None
    for k, c in enumerate(cands):
        tr = from_raw(raw, c["hand"], use, clip_id)
        # Bands use distinct frames per real second, not the file's frame rate.
        fps_band = fps * unique_ratio * use
        pre, post = int(PRE_S * fps * use), int(POST_S * fps * use)
        start, end = max(0, c["peak"] - pre), min(len(tr), c["peak"] + post)
        w = tr.window(start, end)
        rec = {"id": f"{clip_id}-s{k + 1}", "clip": clip_id, "hand": c["hand"], "hand_from": hand_from,
               "peak_frame": int(c["peak"]), "t_clip": float(raw["t"][c["peak"]]),
               "fps_real": fps_band, "slowdown": use, "slowdown_note": note,
               "quality": _quality(raw, w, start, end, c["hand"])}
        try:
            if fps_band < DENSE_BELOW_FPS:
                # Smooth curve through the real frames; contact may land between them,
                # within one real frame of the candidate peak.
                t_peak = float(w.t[c["peak"] - start])
                w = densify(w)
                i = nearest_index(w, t_peak)
                k_frames = int(np.ceil(DENSE_FPS / max(fps_band, 1.0)))
                marks = phase_marks(w, window=(i - k_frames, i + k_frames + 1))
                rec["dense"] = True
            else:
                marks = phase_marks(w, contact=c["peak"] - start)
        except ValueError as exc:
            rec.update(shot="unknown", ok=False, reasons=[str(exc)])
            swings.append(rec)
            continue
        rec["marks"] = marks
        stroke_f = strokes.features(raw["img"], raw["world"], np.asarray(raw["t"]) / use, c["peak"], c["hand"],
                                    "front" if view == "front" else "behind", raw.get("vis"))
        rec.update(strokes.call(stroke_f, model))
        rec["features"] = measure(w.world, phase_frames(marks), fps_band, sens)
        reasons = list(rec["quality"]["reasons"])
        if not hand_clear:
            reasons.append(f"racket hand unclear ({hand_from}): set hand in clips.json")
        if not marks["ordered"]:
            reasons.append("phase marks out of order")
        if marks["top_to_contact_s"] < MIN_BACKSWING_S:
            reasons.append("no clear backswing")
        if w.t[marks["finish"]] - w.t[marks["contact"]] < MIN_FOLLOW_S:
            reasons.append("no clear follow-through")
        rec["quality"]["facing"] = facing_consistency(w.world)
        if not rec["quality"]["facing"] >= MIN_FACING:
            reasons.append("left and right look swapped (face and body disagree)")
        rec["ok"], rec["reasons"] = not reasons, reasons
        rec["_track"] = w
        # Evidence that this is a real shot, judged later by hits.mark once a model is trained (run.process).
        if sig is None:
            sig = hits.signals(raw, hand, use)
        rec["_hit_f"] = hits.features(sig, rec, stroke_f)
        swings.append(rec)
    return {"clip": clip_id, "fps_file": fps, "fps_unique": fps * unique_ratio,
            "slowdown": use, "slowdown_guessed": guessed, "note": note, "swings": swings,
            "hand": hand, "hand_from": hand_from, "hand_clear": hand_clear}
