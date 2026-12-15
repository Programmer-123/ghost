"""The ghost built from the player's own real swings (showcase add-on 1, term 2 and claim C1). Owner: aryan.

The geometric ghost (physics/ghost.py) edits one joint angle of the clip's skeleton. This module
builds the ghost from swings the player really played instead: the average of their own training
hits nearest to the fix. Every frame is something they did, so the whole body moves together and
nothing is invented.

1. Neighbours (neighbours): for a fix (one feature moved by a given amount, inside the player's own
   range), the k clean training-day drives whose feature vector (FEATURE_COLUMNS, each scaled by its
   own spread over the training drives) is closest to "the current hits' mean with that one feature
   moved". Distance is the root mean square of the scaled differences over the columns both have
   (at least MIN_COLUMNS). Default k = 8; the ghost needs at least MIN_NEIGHBOURS within RADIUS. A feature
   any of the current hits' sessions left out on purpose (coach/hit_table.py LEFT_OUT: hand speed at 4K60) is
   left out of the target, so a 60 fps swing is matched on the features it has and never on hand speed.
2. The ghost (average_swing): each neighbour's skeleton aligned at its moment of contact from sound
   (t_contact_s less the racket sound's travel the file records, measure.timing.moment_of_contact),
   resampled to a common time base from 400 ms before contact to 250 ms after,
   hip-centred, averaged joint by joint, then every bone rescaled to the player's median bone length
   so the body cannot shrink. Labelled REAL-SWING AVERAGE.
3. MEASURED ON SIMILAR SWINGS (empirical): the mean and the 10th to 90th percentile of the measured
   ball speed, wall height and wall side (and the miss) over the neighbours, minus the same over the
   current hits.
4. The agreement rule (agreement, used by coach/tools.py find_smallest_fix): a fix is offered only
   when the model's predicted change in the miss and the neighbours' measured change have the same
   sign. Otherwise it is "not backed", and both numbers are shown.
5. Fallbacks: fewer than MIN_NEIGHBOURS within RADIUS scaled units, fewer than MIN_NEIGHBOURS of them
   with a recorded skeleton, or an averaged bone more than BONE_TOL off the median before rescaling:
   the geometric ghost is shown, labelled GEOMETRIC EDIT, and the empirical numbers are left out.

Skeleton files (the contract with the pipeline step; one per hit, a Swing as in lib/ghost/types.ts):

    data/processed/sessions/<session>/swings/<hit_id>.json
    {"id", "fps", "contactFrame", "frames": [{"t": seconds on the clip's clock, "joints": [33 x [x,y,z]],
     "racketTip"?, "racketThroat"?}], "metadata"?: {"hand": "R"}}

The frame times t must be on the same clock as the hit table's t_contact_s (the phone's audio clock).
t_contact_s is when the racket's sound reached the phone; a file written by measure.build records that
sound's travel (metadata.sound_travel_s), so its frames are aligned at the moment of contact. When a hit's
t_contact_s is missing or falls outside its frames, the swing's contactFrame is used and the result says so. The MOCK table has no skeleton files, so on MOCK the ghost always falls back.

Training-day hits: the sessions the player's frozen baseline was built from (coach/baseline.py);
on the MOCK table, the MOCK table's other hits, labelled MOCK.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from coach.baseline import Baseline, is_training_drive
from coach.hit_table import FEATURE_COLUMNS
from coach.hits import PROCESSED_SESSIONS, HitTable, HitTableError, features_left_out, finite, load_table, percentile
from measure.timing import moment_of_contact
from physics.skeleton import ARM, BONES, L_HIP, N_POINTS, R_HIP, racket_bones, to_array, up_vector

REAL = "REAL-SWING AVERAGE"
GEOMETRIC = "GEOMETRIC EDIT"
SIMILAR = "MEASURED ON SIMILAR SWINGS"
K_DEFAULT = 8
MIN_NEIGHBOURS = 6
RADIUS = 1.5  # scaled units (each feature divided by its own spread)
MIN_COLUMNS = 3
BEFORE_S, AFTER_S = 0.400, 0.250
RATE_HZ = 240.0  # the common time base: the phone's capture rate
BONE_TOL = 0.03  # an averaged bone more than 3% off the median before rescaling: fall back
EMPIRICAL_COLUMNS = ("speed_launch_mps", "wall_y_m", "wall_x_m", "miss_m")
OWN_SWING_ENV = "GHOST_OWN_SWING"  # "0" turns the agreement rule off; "1" turns it on for the MOCK table


class OwnSwingError(ValueError):
    """The real-swing ghost can't be built (the caller falls back to the geometric edit)."""


# ---- 1. neighbours ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Neighbours:
    rows: list[dict[str, Any]]  # nearest first, at most k, all within RADIUS
    distances: list[float]
    within_radius: int  # how many pool hits lie within RADIUS (before cutting to k)
    target: dict[str, float | None]  # the current mean with the one feature moved
    scale: dict[str, float]
    pool_size: int

    @property
    def enough(self) -> bool:
        return len(self.rows) >= MIN_NEIGHBOURS


def _vals(rows: Iterable[dict[str, Any]], col: str) -> list[float]:
    return [v for v in (finite(r.get(col)) for r in rows) if v is not None]


def scales(pool: list[dict[str, Any]], columns: Iterable[str] = FEATURE_COLUMNS) -> dict[str, float]:
    out = {}
    for c in columns:
        v = _vals(pool, c)
        if len(v) >= 2 and statistics.stdev(v) > 0:
            out[c] = statistics.stdev(v)
    return out


def distance(a: dict[str, Any], b: dict[str, Any], scale: dict[str, float]) -> float | None:
    terms = [((x - y) / s) ** 2 for c, s in scale.items()
             if (x := finite(a.get(c))) is not None and (y := finite(b.get(c))) is not None]
    if len(terms) < MIN_COLUMNS:
        return None
    return math.sqrt(sum(terms) / len(terms))


def neighbours(column: str, delta: float, current: list[dict[str, Any]], pool: list[dict[str, Any]],
               k: int = K_DEFAULT, radius: float = RADIUS) -> Neighbours:
    """The k clean training drives nearest to the current hits' mean with `column` moved by `delta`."""
    if k < MIN_NEIGHBOURS:
        raise ValueError(f"k must be at least {MIN_NEIGHBOURS}")
    drives = [r for r in pool if is_training_drive(r)]
    scale = scales(drives)
    gone = features_left_out(current, FEATURE_COLUMNS)  # hand speed at 4K60: left out, never filled in
    target: dict[str, float | None] = {c: (statistics.fmean(v) if c not in gone and (v := _vals(current, c)) else None)
                                       for c in FEATURE_COLUMNS}
    if target.get(column) is None:
        raise OwnSwingError(f"the current hits have no {column}")
    target[column] = float(target[column]) + float(delta)  # type: ignore[arg-type]
    scored = sorted(((d, r) for r in drives if (d := distance(target, r, scale)) is not None and d <= radius),
                    key=lambda x: (x[0], str(x[1].get("hit_id"))))
    near = scored[:k]
    return Neighbours(rows=[r for _, r in near], distances=[d for d, _ in near], within_radius=len(scored),
                      target=target, scale=scale, pool_size=len(drives))


# ---- 3. measured on similar swings, and 4. the agreement rule ----------------------------------------------

def _stats(rows: list[dict[str, Any]], col: str) -> dict[str, float] | None:
    v = sorted(_vals(rows, col))
    if not v:
        return None
    return {"mean": statistics.fmean(v), "p10": percentile(v, 10.0), "p90": percentile(v, 90.0), "hits": len(v)}


def empirical(near: list[dict[str, Any]], current: list[dict[str, Any]]) -> dict[str, Any]:
    """Neighbours' mean and 10th-90th percentile of each outcome, minus the same over the current hits."""
    out: dict[str, Any] = {}
    for col in EMPIRICAL_COLUMNS:
        a, b = _stats(near, col), _stats(current, col)
        if a is None or b is None:
            out[col] = None
            continue
        out[col] = {"similar": a, "current": b,
                    "change": {k: a[k] - b[k] for k in ("mean", "p10", "p90")}}
    return out


def agreement(predicted_gain_cm: float | None, emp: dict[str, Any] | None) -> dict[str, Any]:
    """Whether the model's predicted change and the similar swings' measured change point the same way.

    Both are "cm closer to the target": the model's PREDICTED gain, and the current hits' mean miss minus the
    similar swings' mean miss (MEASURED). A gain of exactly zero on either side is not a direction: not backed."""
    miss = (emp or {}).get("miss_m")
    if predicted_gain_cm is None or miss is None:
        return {"checked": False, "agree": None, "why": "no measured miss for the similar swings or no PREDICTED gain"}
    measured_cm = -100.0 * miss["change"]["mean"]  # the miss shrinking is a gain
    agree = (predicted_gain_cm > 0 and measured_cm > 0) or (predicted_gain_cm < 0 and measured_cm < 0)
    return {"checked": True, "agree": agree, "predicted_gain_cm": predicted_gain_cm, "measured_gain_cm": measured_cm,
            "similar_hits": miss["similar"]["hits"]}


# ---- 2. the averaged skeleton -------------------------------------------------------------------------------

def tau() -> np.ndarray:
    """The common time base, seconds from contact."""
    n = int(round((BEFORE_S + AFTER_S) * RATE_HZ)) + 1
    return np.linspace(-BEFORE_S, AFTER_S, n)


def align(swing: dict[str, Any], t_contact_s: float | None) -> tuple[np.ndarray, str]:
    """(frames on the common time base, hip-centred, NaN outside the clip; how contact was found)."""
    P = to_array(swing)
    times = np.array([float(f["t"]) for f in swing["frames"]])
    if len(times) < 2 or not np.all(np.diff(times) > 0):
        raise OwnSwingError(f"swing {swing.get('id')} has no increasing frame times")
    how = "sound"
    tc = moment_of_contact(t_contact_s, swing)
    if tc is None or not (times[0] <= tc <= times[-1]):
        cf = swing.get("contactFrame")
        if not isinstance(cf, int) or not 0 <= cf < len(times):
            raise OwnSwingError(f"swing {swing.get('id')} has neither a usable sound contact time nor a contactFrame")
        tc, how = float(times[cf]), "contactFrame (no sound contact time inside the clip)"
    at = tc + tau()
    Q = np.full((len(at), N_POINTS, 3), np.nan)
    for j in range(N_POINTS):
        for d in range(3):
            y = P[:, j, d]
            ok = np.isfinite(y)
            if ok.sum() >= 2:
                q = np.interp(at, times[ok], y[ok], left=np.nan, right=np.nan)
                lo, hi = times[ok][0], times[ok][-1]
                q[(at < lo) | (at > hi)] = np.nan
                Q[:, j, d] = q
    hip = (Q[:, L_HIP] + Q[:, R_HIP]) / 2
    return Q - hip[:, None, :], how


def _bone_pairs(hand: str, P: np.ndarray) -> list[tuple[int, int]]:
    pairs = list(BONES)
    if np.isfinite(P[:, racket_bones(hand)[0][0]]).any():
        pairs += racket_bones(hand)
    return pairs


def bone_medians(arrays: list[np.ndarray], pairs: list[tuple[int, int]]) -> dict[tuple[int, int], float]:
    out = {}
    for a, b in pairs:
        lens = np.concatenate([np.linalg.norm(P[:, b] - P[:, a], axis=1) for P in arrays])
        lens = lens[np.isfinite(lens)]
        if len(lens):
            out[(a, b)] = float(np.median(lens))
    return out


# Rescaling order: each bone moves its child (and everything hanging off the child) along the bone.
def _chains(hand: str) -> list[tuple[int, int, list[int]]]:
    """(parent, child, subtree moved with the child), parents before children."""
    out: list[tuple[int, int, list[int]]] = []
    for side in ("L", "R"):
        j = ARM[side]
        hand_pts = [j["pinky"], j["index"], j["thumb"]]
        racket = [33, 34] if side == hand else []
        out.append((j["sh"], j["el"], [j["el"], j["wr"], *hand_pts, *racket]))
        out.append((j["el"], j["wr"], [j["wr"], *hand_pts, *racket]))
        out += [(j["wr"], p, [p]) for p in hand_pts]
    out += [(23, 25, [25, 27, 29, 31]), (25, 27, [27, 29, 31]), (27, 29, [29]), (27, 31, [31]),
            (24, 26, [26, 28, 30, 32]), (26, 28, [28, 30, 32]), (28, 30, [30]), (28, 32, [32])]
    return out


def rescale(P: np.ndarray, medians: dict[tuple[int, int], float], hand: str) -> np.ndarray:
    """Every bone set to its median length, joint directions kept: the body can't shrink or stretch."""
    Q = P.copy()
    for (a, b) in ((11, 12), (23, 24)):  # shoulder and hip widths: about their midpoints
        L = medians.get((a, b))
        if L is None:
            continue
        mid = (Q[:, a] + Q[:, b]) / 2
        half = (Q[:, b] - Q[:, a]) / 2
        n = np.linalg.norm(half, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            unit = half / n
        shift_a = mid - unit * (L / 2) - Q[:, a]
        shift_b = mid + unit * (L / 2) - Q[:, b]
        # everything hanging off each shoulder / hip moves with it
        side_a = [11, 13, 15, 17, 19, 21] if a == 11 else [23, 25, 27, 29, 31]
        side_b = [12, 14, 16, 18, 20, 22] if a == 11 else [24, 26, 28, 30, 32]
        if a == 11:
            side_a = side_a + ([33, 34] if hand == "L" else [])
            side_b = side_b + ([33, 34] if hand == "R" else [])
        for k in side_a:
            Q[:, k] += np.nan_to_num(shift_a)
        for k in side_b:
            Q[:, k] += np.nan_to_num(shift_b)
    for parent, child, subtree in _chains(hand):
        L = medians.get((parent, child)) or medians.get((child, parent))
        if L is None:
            continue
        v = Q[:, child] - Q[:, parent]
        n = np.linalg.norm(v, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            shift = Q[:, parent] + v / n * L - Q[:, child]
        shift = np.nan_to_num(shift)
        for k in subtree:
            Q[:, k] += shift
    if np.isfinite(Q[:, 33]).any() and np.isfinite(Q[:, 34]).any():  # the racket: throat -> tip
        L = medians.get((33, 34)) or medians.get((34, 33))
        if L is not None:
            v = Q[:, 33] - Q[:, 34]
            n = np.linalg.norm(v, axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                Q[:, 33] = np.where(np.isfinite(n), Q[:, 34] + v / n * L, Q[:, 33])
    return Q


@dataclass
class AveragedSwing:
    swing: dict[str, Any]  # a Swing (lib/ghost/types.ts) on the common time base, contact at frame contactFrame
    P: np.ndarray
    hits: list[str]
    contact_from: dict[str, str]  # hit_id -> "sound" or the fallback used
    bone_error: dict[str, float]  # bone "a-b" -> averaged median / player's median - 1, before rescaling
    worst_bone_error: float


def average_swing(swings: dict[str, tuple[dict[str, Any], float | None]], hand: str) -> AveragedSwing:
    """The frame-by-frame average of these swings (hit_id -> (swing, t_contact_s)). Raises OwnSwingError with
    the reason when it can't be built or a bone is off by more than BONE_TOL before rescaling."""
    if len(swings) < MIN_NEIGHBOURS:
        raise OwnSwingError(f"only {len(swings)} of the similar swings have a recorded skeleton "
                            f"({MIN_NEIGHBOURS} needed)")
    aligned, how, ups = [], {}, []
    for hid, (swing, tc) in swings.items():
        Q, h = align(swing, tc)
        aligned.append(Q)
        how[hid] = h
        try:
            ups.append(float(np.sign(up_vector(Q)[1])))
        except ValueError:
            ups.append(0.0)
    if len({u for u in ups if u}) > 1:
        raise OwnSwingError("the similar swings come from skeletons with opposite 'up' conventions")
    stack = np.stack(aligned)  # (hits, frames, joints, 3)
    present = np.isfinite(stack).all(axis=3)  # (hits, frames, joints)
    enough = present.sum(axis=0) >= max(MIN_NEIGHBOURS // 2, (len(aligned) + 1) // 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices ("mean of empty slice")
        mean = np.nanmean(stack, axis=0)
    mean[~enough] = np.nan
    pairs = _bone_pairs(hand, mean)
    ref = bone_medians(aligned, pairs)  # the player's own median bone lengths
    avg = bone_medians([mean], pairs)
    err = {f"{a}-{b}": avg[(a, b)] / ref[(a, b)] - 1.0 for (a, b) in pairs if (a, b) in avg and ref.get((a, b))}
    if not err:
        raise OwnSwingError("no bone could be measured on the averaged skeleton")
    worst = max(err.values(), key=abs)
    if abs(worst) > BONE_TOL:
        bone = max(err, key=lambda k: abs(err[k]))
        raise OwnSwingError(f"an averaged bone ({bone}) is {100 * worst:+.1f}% off the player's median before "
                            f"rescaling (limit {100 * BONE_TOL:g}%)")
    P = rescale(mean, ref, hand)
    t = tau()
    # keep the frames where every body joint is known, around contact: a ghost never shows a joint at (0, 0, 0)
    whole = np.isfinite(P[:, :33]).all(axis=(1, 2))
    contact = int(np.argmin(np.abs(t)))
    if not whole[contact]:
        raise OwnSwingError("the averaged skeleton is missing a joint at contact")
    lo, hi = contact, contact
    while lo > 0 and whole[lo - 1]:
        lo -= 1
    while hi < len(t) - 1 and whole[hi + 1]:
        hi += 1
    P, t, contact = P[lo:hi + 1], t[lo:hi + 1], contact - lo
    frames = []
    for i in range(len(t)):
        f: dict[str, Any] = {"t": round(float(t[i]), 6), "joints": P[i, :33].round(5).tolist()}
        if np.isfinite(P[i, 33]).all():
            f["racketTip"] = P[i, 33].round(5).tolist()
        if np.isfinite(P[i, 34]).all():
            f["racketThroat"] = P[i, 34].round(5).tolist()
        frames.append(f)
    swing = {"id": "own-swing-ghost", "fps": RATE_HZ, "contactFrame": contact, "frames": frames,
             "metadata": {"hand": hand, "label": REAL, "hits": list(swings), "synthetic": False,
                          "note": "the frame-by-frame average of the player's own similar swings, bones rescaled to "
                                  "their median length"}}
    return AveragedSwing(swing=swing, P=P, hits=list(swings), contact_from=how, bone_error=err,
                         worst_bone_error=worst)


# ---- a SYNTHETIC swing, for the --demo figure and the tests only (never the player's data) -------------------

def demo_swing(rng: np.random.Generator, hit_id: str, t_contact_s: float = 0.5, fps: float = 240.0,
               duration_s: float = 1.0, timing_jitter_s: float = 0.0, arc_jitter_deg: float = 2.0,
               bone_jitter: float = 0.005, drop_jitter: float = 0.0, hand: str = "R") -> dict[str, Any]:
    """A made-up forehand: a standing body, y up, the hitting arm sweeping a horizontal arc through contact.
    Labelled synthetic in its metadata. timing_jitter_s shifts the arc against t_contact_s, as a badly found
    contact would; arc_jitter_deg, drop_jitter (how far the arm points down) and bone_jitter vary the swing
    and the body a little from hit to hit."""
    t = np.arange(0.0, duration_s, 1.0 / fps)
    s = 1.0 + rng.normal(0.0, bone_jitter)
    side = 1.0 if hand == "R" else -1.0
    P = np.zeros((len(t), N_POINTS, 3))
    base = {0: (0, 1.62, 0.05), 11: (-0.19, 1.42, 0), 12: (0.19, 1.42, 0), 23: (-0.13, 0.95, 0), 24: (0.13, 0.95, 0),
            25: (-0.14, 0.50, 0.02), 26: (0.14, 0.50, 0.02), 27: (-0.15, 0.08, 0), 28: (0.15, 0.08, 0),
            29: (-0.15, 0.03, -0.06), 30: (0.15, 0.03, -0.06), 31: (-0.15, 0.02, 0.12), 32: (0.15, 0.02, 0.12)}
    for j in range(1, 11):
        base[j] = (0.02 * (j - 5.5), 1.65, 0.07)
    for j, xyz in base.items():
        P[:, j] = np.array(xyz) * s
    hit, off = ARM[hand], ARM["L" if hand == "R" else "R"]
    # the free arm hangs still
    P[:, off["sh"]] = P[:, 11 if hand == "R" else 12]
    P[:, off["el"]] = P[:, off["sh"]] + np.array([0.0, -0.30, 0.0]) * s
    P[:, off["wr"]] = P[:, off["el"]] + np.array([0.0, -0.27, 0.0]) * s
    for k, d in ((off["pinky"], (-0.02, -0.08, 0)), (off["index"], (0.02, -0.08, 0)), (off["thumb"], (0.03, -0.05, 0))):
        P[:, k] = P[:, off["wr"]] + np.array(d) * s
    # the hitting arm: angle sweeps from behind (-100 deg) to across (+60 deg), reaching 0 (side-on) at contact
    tc = t_contact_s + timing_jitter_s
    ang = np.radians(np.clip(320.0 * (t - tc), -100.0, 60.0) + rng.normal(0.0, arc_jitter_deg))
    sh = P[:, hit["sh"]]
    upper, fore = 0.30 * s, 0.27 * s
    out = np.stack([side * np.cos(ang), np.full_like(ang, -0.35 + rng.normal(0.0, drop_jitter) if drop_jitter else -0.35), np.sin(ang)], axis=1)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    P[:, hit["el"]] = sh + out * upper
    P[:, hit["wr"]] = P[:, hit["el"]] + out * fore
    for k, d in ((hit["pinky"], 0.08), (hit["index"], 0.085), (hit["thumb"], 0.06)):
        P[:, k] = P[:, hit["wr"]] + out * d
    P[:, 34] = P[:, hit["wr"]] + out * 0.12  # racket throat
    P[:, 33] = P[:, hit["wr"]] + out * (0.12 + RACKET_LEN_DEMO * s)  # racket tip
    frames = []
    for i in range(len(t)):
        frames.append({"t": round(float(t[i]), 6), "joints": P[i, :33].round(5).tolist(),
                       "racketTip": P[i, 33].round(5).tolist(), "racketThroat": P[i, 34].round(5).tolist()})
    return {"id": hit_id, "fps": fps, "contactFrame": int(np.argmin(np.abs(t - t_contact_s))), "frames": frames,
            "metadata": {"hand": hand, "synthetic": True, "note": "SYNTHETIC: made up for the demo figure and tests"}}


RACKET_LEN_DEMO = 0.55


# ---- where the hits and skeletons come from ---------------------------------------------------------------------

def swing_path(session: str, hit_id: str, sessions_dir: Path = PROCESSED_SESSIONS) -> Path:
    return sessions_dir / session / "swings" / f"{hit_id}.json"


def load_swing(row: dict[str, Any], sessions_dir: Path = PROCESSED_SESSIONS) -> dict[str, Any] | None:
    path = swing_path(str(row.get("session")), str(row.get("hit_id")), sessions_dir)
    if not path.is_file():
        return None
    try:
        swing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return swing if isinstance(swing, dict) and isinstance(swing.get("frames"), list) else None


def save_ghost(swing: dict[str, Any], session: str, name: str, sessions_dir: Path = PROCESSED_SESSIONS) -> Path:
    """Write the averaged swing where the web app can load it: <session>/ghosts/<name>.json."""
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name).strip(".") or "ghost"
    path = sessions_dir / session / "ghosts" / f"{safe}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(swing), encoding="utf-8")
    return path


def training_pool(table: HitTable, baseline: Baseline | None, current: list[dict[str, Any]],
                  sessions_dir: Path = PROCESSED_SESSIONS) -> tuple[list[dict[str, Any]], str]:
    """(training-day rows, label). MOCK: the MOCK table without the current hits. Real: the baseline's sessions."""
    mine = {str(r.get("hit_id")) for r in current}
    if table.mock:
        return [r for r in table.rows if str(r.get("hit_id")) not in mine], "MOCK"
    if baseline is None or baseline.mock:
        return [], "MEASURED"
    rows: list[dict[str, Any]] = []
    for s in baseline.sessions:
        try:
            t = table if s == table.session else load_table(s, sessions_dir=sessions_dir, player=table.player)
        except HitTableError:
            continue
        rows.extend(r for r in t.rows if str(r.get("hit_id")) not in mine)
    return rows, "MEASURED"


def enabled(table: HitTable, baseline: Baseline | None) -> bool:
    """The agreement rule's default: on for a real session with a frozen baseline; on MOCK only with
    GHOST_OWN_SWING=1; GHOST_OWN_SWING=0 turns it off everywhere."""
    flag = os.environ.get(OWN_SWING_ENV, "").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    if table.mock:
        return flag in ("1", "true", "yes", "on")
    return baseline is not None and not baseline.mock


# ---- everything for one fix --------------------------------------------------------------------------------------

def similar_swings(column: str, delta: float, table: HitTable, current: list[dict[str, Any]],
                   baseline: Baseline | None, sessions_dir: Path = PROCESSED_SESSIONS, k: int = K_DEFAULT,
                   pool: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The neighbours of one fix and what they measured (no skeletons: the agreement rule needs only these)."""
    label = "MOCK" if table.mock else "MEASURED"
    if pool is None:
        pool, label = training_pool(table, baseline, current, sessions_dir)
    if not pool:
        return {"available": False, "why": "no training-day hits to compare with (no frozen baseline yet)",
                "label": label}
    try:
        nb = neighbours(column, delta, current, pool, k=k)
    except OwnSwingError as exc:
        return {"available": False, "why": str(exc), "label": label}
    if not nb.enough:
        return {"available": False, "label": label, "neighbours": nb,
                "why": f"only {len(nb.rows)} of the player's training drives lie within {RADIUS:g} scaled units of the "
                       f"changed swing ({MIN_NEIGHBOURS} needed)"}
    return {"available": True, "label": label, "neighbours": nb, "empirical": empirical(nb.rows, current)}


def build_ghost(column: str, delta: float, table: HitTable, current: list[dict[str, Any]],
                baseline: Baseline | None, sessions_dir: Path = PROCESSED_SESSIONS, k: int = K_DEFAULT,
                pool: list[dict[str, Any]] | None = None,
                swing_loader: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None) -> dict[str, Any]:
    """The ghost for one fix: REAL-SWING AVERAGE with the MEASURED ON SIMILAR SWINGS numbers, or the
    GEOMETRIC EDIT fallback with the reason and no empirical numbers."""
    sim = similar_swings(column, delta, table, current, baseline, sessions_dir, k, pool)
    if not sim["available"]:
        return {"ghost": GEOMETRIC, "why": sim["why"], "empirical": None}
    nb: Neighbours = sim["neighbours"]
    loader = swing_loader or (lambda r: load_swing(r, sessions_dir))
    swings = {}
    for r in nb.rows:
        s = loader(r)
        if s is not None:
            swings[str(r["hit_id"])] = (s, finite(r.get("t_contact_s")))
    hand = "L" if str(table.geometry.hand).lower().startswith("l") else "R"
    try:
        avg = average_swing(swings, hand)
    except OwnSwingError as exc:
        return {"ghost": GEOMETRIC, "why": str(exc), "empirical": None}
    except (ValueError, KeyError, TypeError, IndexError) as exc:  # a malformed skeleton file
        return {"ghost": GEOMETRIC, "why": f"a similar swing's skeleton file could not be read ({type(exc).__name__})",
                "empirical": None}
    return {"ghost": REAL, "why": None, "swing": avg.swing, "averaged": avg, "neighbours": nb,
            "empirical": sim["empirical"], "empirical_label": SIMILAR if sim["label"] != "MOCK" else f"{SIMILAR} (MOCK)"}


__all__ = [
    "BONE_TOL", "GEOMETRIC", "K_DEFAULT", "MIN_NEIGHBOURS", "RADIUS", "REAL", "SIMILAR", "AveragedSwing", "Neighbours",
    "OwnSwingError", "agreement", "align", "average_swing", "build_ghost", "demo_swing", "empirical", "enabled",
    "neighbours",
    "rescale", "save_ghost", "similar_swings", "swing_path", "tau", "training_pool",
]
