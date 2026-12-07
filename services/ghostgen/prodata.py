"""The pro-swing skeletons as model swings, and the rule for which of them count. Owner: aryan.

The data: data/processed/pro_shape (proshape's output from broadcast and coaching clips; skeletons only, read
only). It is REFERENCE data: other people's swings, filmed by someone else. Nothing in it is a recording of
the player Ghost coaches, and nothing this package works out from it is MEASURED.

WHEN THIS WAS FIXED. What git can show: the rule below (parts 1 to 5) first appeared in an unreviewed
snapshot (commit ad41c28, 3 Dec 2026) and is unchanged since; that snapshot already held the scoring code, so
git cannot show whether anyone had run a score on the pro data by then; the minimums for a verdict were added
in commit 1fb08ee, after it, and git shows that order. What the builder states, which git cannot check: the
builder who finished the package read the rule against the structure and the counts of swings.json only (how
many candidates each rule leaves per clip, no error and no test), kept parts 1 to 5 unchanged, and added the
minimums and the rank rule before running any score on the pro data.

THE SUBSET RULE. A swing candidate in swings.json is usable when all of these hold:

1. proshape called it a forehand with p_forehand of 0.8 or more, and did not flag it as not a real shot.
2. It has phase marks with a contact mark.
3. Every entry in its `reasons` list is about WHO or WHICH SHOT, not about how well the body was tracked:
   the clip-level racket-hand vote ("racket hand unclear ...") or a which-shot note ("shot played: ...",
   "hit from in front of the short line"). Any other reason (tracking, visibility, jumps, a backswing or
   follow-through too short, marks out of order, not facing, a replay, a duplicate, a backhand, not a real
   shot) leaves the swing out. The spec's example rule ("ok is true and p_forehand at least 0.8") was not
   used as it stands because `ok` is false for every swing of a clip whose racket-hand vote is unclear,
   which removes all of fh-drive-slowmo-a and fh-drive-slowmo-b, two of the three clips the spec singles
   out. The count under the spec's example rule is reported beside this one.
4. Frames: in the window from 0.40 s before the contact mark to 0.25 s after it there are 12 or more real
   frames (repeated video frames dropped, proshape.dense.drop_repeats), no modelled joint goes without a
   frame for more than 0.1 s (proshape.dense.MAX_GAP_S; the window's two ends count), and the hips are
   seen either side of contact.
5. Its contact features can be measured on its fitted curve (features.py).

OTHER CHOICES, fixed at the same time:

- A PLAYER is a clip for a one-track clip, and a clip plus tracker slot for a two-track match clip. A slot
  follows whoever its tracker holds, so this is the nearest thing to one player that the data has. P1 runs
  on every such unit with 15 or more usable swings. P2 leaves a whole clip out (both its slots).
- Left-handers are mirrored (proshape.skeleton.from_raw). A slow-motion clip's real speed is unknown, so
  its time is kept as filmed (slowdown as swings.json has it).
- HEADING. A broadcast skeleton has no court. Each swing is turned about the vertical so that at contact
  its hip line lies along x and the pelvis faces +z (proshape.joints.body_axes). "Towards the front wall"
  in hand_vs_front_foot_m therefore means "the way the pelvis faces at contact" on this data, and the front
  foot is picked by z in that same frame. So hand_vs_front_foot_m moves with how the pelvis turns at contact,
  which could explain its spread within a player (R3) as well as tracking noise could.
- SCALE. No heights are known, so measure.body's "assumed" scale is used (torso = 0.5 m). Centimetres are
  torso lengths times the unit's median torso in MediaPipe's own metres.
- FEATURES given to every method: elbow_deg, stance_deg, hand_vs_front_foot_m, hand_speed_mps,
  contact_height_m, each measured by the hit table's formulas on the swing's own fitted curve.
- ERROR: the mean over the window (time-weighted over the swing's own real frames) of the mean distance
  between predicted and real positions of joints 11 to 16 and 23 to 28, in cm; and the same over the
  frames within 0.03 s of tau = -0.2 s.
- THE AVERAGED GHOST (the bar's baseline): the mean of the fitted curves of the 8 nearest training swings
  (coach.own_swing.K_DEFAULT) in the current method's distance (each feature divided by its spread, root
  mean square, coach.own_swing.distance), with no radius cut so every swing gets an answer. The current
  code path itself (frames joined by straight lines, averaged, bones rescaled) is also scored and
  REPORTED, but it is not the bar's baseline: straight lines between frames 40 ms apart would hand the
  model a win that has nothing to do with generating against averaging.
- RANK: chosen INSIDE each training fold only. For each held-out swing (P1) or held-out clip (P2) the rank
  is picked by 5-fold held-out likelihood (ranks 1 to 8) on the training swings alone; in P2 the inner folds
  keep whole clips together. The held-out swing never takes part in choosing it. Rank 1 is the floor of
  the search, so a rank of 1 does not show that the data supports a shared direction (P1f, added after
  review, compares rank 0 on held-out likelihood; nothing is scored with rank 0).
- TESTS: one-sided paired Wilcoxon signed-rank over all held-out swings, pooled over units.
- MINIMUMS FOR A VERDICT. P1 and P3 give a verdict only with at least one unit of 15 or more usable swings and
  at least 30 held-out swings in all; P2 only with at least 5 clips that have usable swings and at least 30
  swings scored. Below that the row says NOT RUN, prints no effect size and no p value (the JSON keeps them,
  marked not a result), and validate --real exits 3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ghostgen import body, io
from ghostgen import features as ft
from ghostgen.basis import Basis
from ghostgen.model import swing_features
from measure.hit_files import HitFileError, swing_record
from proshape.dense import DENSE_FPS, drop_repeats
from proshape.joints import body_axes
from proshape.pose2 import is_two, slot_raw
from proshape.skeleton import from_raw
from proshape.swings import POST_S, PRE_S

P_FOREHAND = 0.8
MIN_UNIT = 15  # P1 runs on a unit with this many usable swings or more
MIN_VERDICT_SWINGS = 30  # P1, P2 and P3 give a verdict only with this many held-out swings or more
MIN_VERDICT_CLIPS = 5  # P2 gives a verdict only with this many clips that have usable swings
ALLOWED_REASONS = ("racket hand unclear", "shot played:", "hit from in front of the short line")
REAL_LABEL = "PREDICTED"  # numbers worked out from real skeletons by this package: never MEASURED


def flag_rule(swing: dict[str, Any]) -> str | None:
    """Parts 1 to 3 of the subset rule: None when the candidate passes, else why it is left out."""
    if swing.get("shot") != "forehand" or not (float(swing.get("p_forehand") or 0.0) >= P_FOREHAND):
        return "not called a forehand with p of 0.8 or more"
    if swing.get("real_shot") is False:
        return "flagged as not a real shot"
    marks = swing.get("marks") or {}
    if marks.get("contact") is None:
        return "no contact mark"
    for reason in list(swing.get("reasons") or []) + list((swing.get("quality") or {}).get("reasons") or []):
        if not any(str(reason).startswith(ok) for ok in ALLOWED_REASONS):
            words = "".join(c for c in str(reason).split(":")[0].split("(")[0] if not c.isdigit())
            return f"left out by proshape: {' '.join(words.replace('%', '').split())[:40]}"
    return None


def spec_example_rule(swing: dict[str, Any]) -> bool:
    """The spec's example: ok is true and p_forehand at least 0.8."""
    return bool(swing.get("ok")) and float(swing.get("p_forehand") or 0.0) >= P_FOREHAND


@dataclass
class ProSwing:
    id: str
    clip: str
    unit: str
    prep: body.Prepared
    swing: dict[str, Any]  # the swing in the repo's file format, turned to face +z at contact
    feats: np.ndarray  # features.FEATURES on its own fitted curve
    fps: float


@dataclass
class ProData:
    swings: list[ProSwing]
    counts: dict[str, dict[str, int]]  # clip -> candidates, spec_example, flags, usable
    why: dict[str, int] = field(default_factory=dict)  # reason -> how many candidates it left out

    def units(self, at_least: int = 1) -> dict[str, list[ProSwing]]:
        out: dict[str, list[ProSwing]] = {}
        for s in self.swings:
            out.setdefault(s.unit, []).append(s)
        return {u: v for u, v in out.items() if len(v) >= at_least}


def _to_file_axes(world: np.ndarray, t: np.ndarray, t_contact: float) -> np.ndarray | None:
    """GL-axes frames turned about the vertical so the hip line at contact lies along x and the pelvis faces +z."""
    i1 = int(np.searchsorted(t, t_contact))
    if i1 <= 0 or i1 >= len(t):
        return None
    a = (t_contact - t[i1 - 1]) / (t[i1] - t[i1 - 1])
    at = (1.0 - a) * world[i1 - 1] + a * world[i1]
    right, up, fwd = body_axes(at[None])
    if not (np.isfinite(right).all() and np.isfinite(fwd).all()):
        return None
    return np.stack([-(world @ right[0]), world @ up[0], world @ fwd[0]], axis=-1)


def load(root: Path = io.PRO_DIR, basis: Basis | None = None, clips: list[str] | None = None) -> ProData:
    """Every usable pro swing, prepared. clips: only these (for a quick run)."""
    basis = basis or Basis()
    out, counts, why = [], {}, {}
    for clip in io.load_pro_index(root):
        name = str(clip.get("clip"))
        cands = clip.get("swings") or []
        count = {"candidates": len(cands), "spec_example": sum(spec_example_rule(s) for s in cands), "flags": 0,
                 "usable": 0}
        counts[name] = count
        keep = []
        for s in cands:
            reason = flag_rule(s)
            if reason is None:
                keep.append(s)
            else:
                why[reason] = why.get(reason, 0) + 1
        count["flags"] = len(keep)
        if not keep or (clips is not None and name not in clips):
            continue
        raw = io.load_pro_raw(name, root)
        if raw is None:
            why["no pose file"] = why.get("no pose file", 0) + len(keep)
            continue
        two = is_two(raw)
        tracks: dict[tuple[int, str], Any] = {}
        for s in keep:
            slot = int(s.get("slot") or 0) if two else 0
            key = (slot, str(s.get("hand")))
            if key not in tracks:
                tracks[key] = from_raw(slot_raw(raw, slot) if two else raw, key[1], float(s.get("slowdown") or 1.0),
                        name)
            made = _prepare(s, tracks[key], basis, f"{name}-p{slot + 1}" if two else name, name)
            if isinstance(made, str):
                why[made] = why.get(made, 0) + 1
            else:
                out.append(made)
                count["usable"] += 1
    return ProData(out, counts, why)


def _prepare(s: dict[str, Any], track: Any, basis: Basis, unit: str, clip: str) -> ProSwing | str:
    peak, marks = int(s["peak_frame"]), s["marks"]
    start = max(0, peak - int(PRE_S * track.fps_real))
    end = min(len(track), peak + int(POST_S * track.fps_real))
    win = track.window(start, end)
    src = drop_repeats(win)
    if len(src) < 3:
        return "too few frames"
    t_contact = (float(src.t[0] + marks["contact"] / DENSE_FPS) if s.get("dense")
                 else float(win.t[int(marks["contact"])]))
    P = _to_file_axes(np.asarray(src.world, dtype=float), np.asarray(src.t, dtype=float), t_contact)
    if P is None:
        return "hips not seen either side of contact"
    try:
        swing = swing_record(str(s["id"]), src.t, P, t_contact_s=t_contact, fps=float(track.fps_real), hand="R",
                             axes="y-up", before_s=-basis.tau_min + 1e-6, after_s=basis.tau_max + 1e-6,
                             metadata={"clip": clip, "unit": unit, "source": "proshape", "report_only": True})
        prep = body.prepare(swing, t_contact, basis)
    except HitFileError:
        return "fewer than 12 real frames in the window"
    except body.BodyError as exc:
        return ("a joint missing for more than 0.1 s" if "missing" in str(exc)
                else "fewer than 12 real frames in the window")
    feats = swing_features(basis, prep.w, prep.torso_m, "R", None)
    if not np.isfinite(feats[: len(ft.BODY_FEATURES)]).all():
        return "contact features can't be measured"
    return ProSwing(str(s["id"]), clip, unit, prep, swing, feats, float(track.fps_real))
