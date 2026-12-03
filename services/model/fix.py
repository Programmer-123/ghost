"""The smallest fix, from the learned model. Owner: aryan.

For the hits given (usually the last block), for each fix in physics/ghost.py:

1. Sizes: SIZE_STEPS of the room left between the hits' median and the player's own 10th or 90th
   percentile (the stored model's training rows) of the column the fix changes, so the changed column
   stays inside what the player has played. A fix with no room is skipped, with the reason.
2. The edit: each hit's skeleton (swings/<hit_id>.json, written by measure/hit_files.py) is edited with
   physics.ghost.apply_fix and re-measured with measure.body.body_numbers, the code that measures real
   swings. The change in every body number (edited minus unedited, both re-measured) is added to the hit's
   own row, so an edit that also moves the hand or the contact height says so. Forearm roll has no joint in
   the skeleton, so the roll fixes shift forearm_roll_deg directly. A hit with no skeleton file is shifted
   directly too, on the fix's own column only, and the candidate says so (method).
   A size is kept only when the hits' median of the changed column stays inside the own range.
3. The ball: the stored GP predicts wall height and wall sideways for each hit before and after. The
   predicted change is added to the hit's MEASURED wall point, so the model's own bias cancels, and the gain
   is how much closer to the target that point gets, in cm, averaged over the hits. The range comes from
   DRAWS draws of the GP's joint uncertainty about the change (the same relation before and after, so what
   the two share cancels): the 10th, 50th and 90th percentile of the mean gain.
4. Each fix keeps its size with the highest low end; fixes are ranked by that low end. search() returns
   no fix when no low end is above zero.

Everything here is PREDICTED.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import HitTable, finite
from coach.rules_fix import FIX_COLUMNS, measured_wall_point
from measure.body import BODY_COLUMNS, Pose, body_numbers
from measure.hit_files import Y_UP, HitFileError, swing_path
from model.store import FIX_OUTCOMES, StoredModel
from physics.ghost import EDITS, FIXES, apply_fix

SIZE_STEPS = (0.25, 0.5, 0.75, 1.0)  # shares of the room left inside the own range
DRAWS = 400
SKELETON = "skeleton edited and re-measured"
ROLL = "watch feature shifted (forearm roll has no joint in the skeleton)"
SHIFTED = "column shifted directly (no skeleton file for this hit)"
MIN_CHANGE = {"deg": 0.5, "m": 0.01, "ms": 1.0}


def swing_pose(swing: dict[str, Any]) -> Pose:
    """A stored skeleton (y up, [0, 0, 0] = missing) back into what measure.body measures (y down, NaN). A frame's
    "visibility", when the file has it, is kept, so a joint seen under measure.body's VIS_MIN stays a guess here
    as it was when the hit table's body numbers were measured."""
    frames = swing["frames"]
    fps = float(swing.get("fps") or 0) or 30.0
    t = np.array([float(f["t"]) if f.get("t") is not None else i / fps for i, f in enumerate(frames)])
    J = np.array([f["joints"] for f in frames], dtype=float)
    missing = (J == 0.0).all(axis=2) | ~np.isfinite(J).all(axis=2)
    J[missing] = np.nan
    index = np.array([int(f.get("clipFrame", i)) for i, f in enumerate(frames)])
    vis = np.where(missing, 0.0, 1.0)
    for i, f in enumerate(frames):
        v = f.get("visibility")
        if isinstance(v, list) and len(v) == vis.shape[1]:
            vis[i] = np.where(missing[i], 0.0, np.nan_to_num(np.asarray(v, dtype=float)))
    return Pose(index=index, t=t, world=J * Y_UP, vis=vis)


def contact_time(swing: dict[str, Any]) -> float:
    """The moment of contact on the skeleton's clock: metadata.t_hit_s (measure.build writes the hit table's
    t_contact_s less the racket sound's travel to the phone, measure/timing.py), else an older file's
    metadata.t_contact_s, else the contactFrame's time."""
    meta = swing.get("metadata") or {}
    for key in ("t_hit_s", "t_contact_s"):
        if finite(meta.get(key)) is not None:
            return float(meta[key])
    pose = swing_pose(swing)
    return float(pose.t[int(swing.get("contactFrame", 0))])


def remeasure(swing: dict[str, Any], hand: str, height_m: float | None) -> dict[str, float | None]:
    """The body columns of a skeleton, measured by measure.body.body_numbers."""
    nums, _ = body_numbers(swing_pose(swing), contact_time(swing), hand, height_m, float(swing.get("fps") or 0) or None)
    return {c: nums.get(c) for c in BODY_COLUMNS}


class Hits:
    """The hits a search works on, with their skeletons and measured wall points."""

    def __init__(self, model: StoredModel, table: HitTable, rows: list[dict[str, Any]],
                 sessions_dir: Path | None = None) -> None:
        self.model, self.table = model, table
        self.hand = "L" if table.geometry.hand == "left" else "R"
        self.height = finite((table.geometry.raw or {}).get("player_height_m"))
        geo = table.geometry
        self.target = (float(geo.forehand_x(float(geo.target[0]))), float(geo.target[1]))
        self.rows, self.left_out = [], []
        for r in rows:
            if any(finite(r.get(c)) is None for c in model.features):
                self.left_out.append((str(r.get("hit_id")), "a model feature is missing"))
            elif finite(r.get("wall_x_m")) is None or finite(r.get("wall_y_m")) is None or measured_wall_point(table, r) is None:
                self.left_out.append((str(r.get("hit_id")), "no measured wall point"))
            else:
                self.rows.append(r)
        self.skeletons: dict[str, dict[str, Any] | None] = {}
        self._base: dict[str, dict[str, float | None]] = {}
        for r in self.rows:
            self.skeletons[str(r["hit_id"])] = self._load(r, sessions_dir)

    def _load(self, row: dict[str, Any], sessions_dir: Path | None) -> dict[str, Any] | None:
        if sessions_dir is None:
            return None
        try:
            path = swing_path(str(row.get("session")), str(row["hit_id"]), Path(sessions_dir))
        except HitFileError:
            return None
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def base(self, hit_id: str) -> dict[str, float | None]:
        if hit_id not in self._base:
            self._base[hit_id] = remeasure(self.skeletons[hit_id], self.hand, self.height)
        return self._base[hit_id]

    def X(self, feats: list[dict[str, float]] | None = None) -> np.ndarray:
        src = feats if feats is not None else [{c: float(r[c]) for c in self.model.features} for r in self.rows]
        return np.array([[f[c] for c in self.model.features] for f in src], dtype=float)


def edit_hit(hits: Hits, row: dict[str, Any], fix: str, size: float) -> tuple[dict[str, float] | None, str]:
    """(the hit's features after the fix, method), or (None, why) when it can't be done."""
    edit, sign = FIXES[fix]
    column, csign = FIX_COLUMNS[fix]
    new = {c: float(row[c]) for c in hits.model.features}
    if edit == "wrist_roll":
        if column not in new:
            return None, f"{column} is not one of the model's features"
        new[column] += csign * size
        return new, ROLL
    hid = str(row["hit_id"])
    swing = hits.skeletons.get(hid)
    if swing is None:
        if column is None or column not in new:
            return None, "no skeleton file, and the fix changes no feature the model reads"
        new[column] += csign * size
        return new, SHIFTED
    before = hits.base(hid)
    try:
        after = remeasure(apply_fix(swing, fix, size, float(swing.get("fps") or 0) or None, hits.hand), hits.hand, hits.height)
    except ValueError as exc:
        return None, f"the edit failed on this skeleton: {exc}"
    changed = False
    for c in BODY_COLUMNS:
        if c in new and before.get(c) is not None and after.get(c) is not None:
            d = float(after[c]) - float(before[c])
            new[c] += d
            changed = changed or abs(d) > 1e-9
    if column is not None and (before.get(column) is None or after.get(column) is None):
        return None, f"the skeleton's {column} can't be re-measured"
    return (new, SKELETON) if changed else (None, "the edit moves nothing the model reads")


def _draw_changes(model: StoredModel, X0: np.ndarray, X1: np.ndarray, outcome: str, draws: int,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(mean change per hit, draws x hits of the change) in one outcome, from the GP's joint uncertainty."""
    n = len(X0)
    mean, cov = model.gps[outcome].latent(np.vstack([X0, X1]))
    d_mean = mean[n:] - mean[:n]
    d_cov = cov[n:, n:] + cov[:n, :n] - cov[:n, n:] - cov[n:, :n]
    e, V = np.linalg.eigh(0.5 * (d_cov + d_cov.T))
    root = V * np.sqrt(np.maximum(e, 0.0))
    return d_mean, d_mean + rng.standard_normal((draws, n)) @ root.T


def predict_gain(hits: Hits, feats: list[dict[str, float]], draws: int = DRAWS, seed: int = 0) -> dict[str, Any]:
    """The PREDICTED gain in miss distance (cm) for these hits moved to `feats`: middle, low and high of the
    mean over hits, plus the miss before and after and the speed change."""
    rng = np.random.default_rng(seed)
    X0, X1 = hits.X(), hits.X(feats)
    wy = np.array([float(r["wall_y_m"]) for r in hits.rows])
    wx = np.array([float(r["wall_x_m"]) for r in hits.rows])
    tx, ty = hits.target
    my, dy = _draw_changes(hits.model, X0, X1, "wall_y_m", draws, rng)
    mx, dx = _draw_changes(hits.model, X0, X1, "wall_x_m", draws, rng)
    miss0 = np.hypot(wx - tx, wy - ty)
    gains = 100.0 * (miss0[None, :] - np.hypot(wx + dx - tx, wy + dy - ty)).mean(axis=1)
    miss1 = np.hypot(wx + mx - tx, wy + my - ty)
    out = {"mid": float(np.percentile(gains, 50)), "low": float(np.percentile(gains, 10)),
           "high": float(np.percentile(gains, 90)), "hits": len(hits.rows),
           "miss_now_m": float(miss0.mean()), "miss_after_m": float(miss1.mean()),
           "wall_y_change_m": float(my.mean()), "wall_x_change_m": float(mx.mean())}
    if "speed_launch_mps" in hits.model.gps:
        s0, _ = hits.model.gps["speed_launch_mps"].latent(X0)
        s1, _ = hits.model.gps["speed_launch_mps"].latent(X1)
        out["speed_change_mps"] = float((s1 - s0).mean())
    return out


def evaluate_change(hits: Hits, fix: str, size: float, draws: int = DRAWS) -> dict[str, Any]:
    """One fix at one size on these hits: {"available": True, gain..., method, changes} or {"available": False, why}."""
    if not hits.rows:
        why = "; ".join(sorted({w for _, w in hits.left_out})) or "no hits"
        return {"available": False, "why": f"no hit can be predicted ({why})"}
    feats, methods, why = [], set(), None
    for r in hits.rows:
        f, how = edit_hit(hits, r, fix, size)
        if f is None:
            why = how
            break
        feats.append(f)
        methods.add(how)
    if why is not None:
        return {"available": False, "why": why}
    column, _ = FIX_COLUMNS[fix]
    changes = {c: statistics.median(f[c] - float(r[c]) for f, r in zip(feats, hits.rows)) for c in hits.model.features}
    gain = predict_gain(hits, feats, draws)
    return {"available": True, "fix": fix, "size": float(size), "column": column, "gain": gain,
            "method": " and ".join(sorted(methods)),
            "changes": {c: v for c, v in changes.items() if abs(v) > 1e-9},
            "column_now": statistics.median(float(r[column]) for r in hits.rows) if column in hits.model.features else None,
            "column_after": statistics.median(f[column] for f in feats) if column in hits.model.features else None}


def sizes_for(hits: Hits, fix: str) -> tuple[list[float], tuple[float, float] | None, str | None]:
    """(sizes to try, own range of the fix's column, why none)."""
    column, csign = FIX_COLUMNS[fix]
    if column is None:
        return [], None, "it changes nothing the hit table measures"
    if column not in hits.model.features:
        return [], None, f"{column} is not one of the model's features"
    own = hits.model.own_ranges.get(column)
    if own is None or not hits.rows:
        return [], own, "no own range for its column"
    now = statistics.median(float(r[column]) for r in hits.rows)
    room = (own[1] - now) if csign > 0 else (now - own[0])
    edit = FIXES[fix][0]
    room = min(room, EDITS[edit]["max_abs"])
    if room < MIN_CHANGE.get(EDITS[edit]["unit"], 0.0):
        return [], own, "no room: the hits are already at the edge of the player's own range that way"
    return [room * s for s in SIZE_STEPS], own, None


def search(model: StoredModel, table: HitTable, rows: list[dict[str, Any]], sessions_dir: Path | None = None,
           draws: int = DRAWS, hits: Hits | None = None) -> dict[str, Any]:
    """Every fix's best size on these hits. "fixes": those whose low end is above zero, best low end first;
    "best": the first of them, or None. "tried": every fix that could be predicted. "not_checked": the rest."""
    hits = hits or Hits(model, table, rows, sessions_dir)
    tried, not_checked = [], {}
    for fix in FIXES:
        sizes, own, why = sizes_for(hits, fix)
        if why:
            not_checked[fix] = why
            continue
        column = FIX_COLUMNS[fix][0]
        best, last_why = None, None
        for size in sizes:
            res = evaluate_change(hits, fix, size, draws)
            if not res["available"]:
                last_why = res["why"]
                continue
            after = res["column_after"]
            if after is not None and not (own[0] - 1e-9 <= after <= own[1] + 1e-9):
                last_why = f"the changed {column} would leave the player's own range"
                continue
            res.update(own_range=own, capped_by_own_range=math.isclose(size, sizes[-1]))
            if best is None or res["gain"]["low"] > best["gain"]["low"]:
                best = res
        if best is None:
            not_checked[fix] = last_why or "no size could be predicted"
        else:
            tried.append(best)
    tried.sort(key=lambda c: -c["gain"]["low"])
    fixes = [c for c in tried if c["gain"]["low"] > 0]
    return {"fixes": fixes, "best": fixes[0] if fixes else None, "tried": tried, "not_checked": not_checked,
            "hits_used": len(hits.rows), "left_out": hits.left_out, "outcomes": list(FIX_OUTCOMES)}


__all__ = ["DRAWS", "Hits", "ROLL", "SHIFTED", "SIZE_STEPS", "SKELETON", "edit_hit", "evaluate_change",
           "predict_gain", "remeasure", "search", "sizes_for", "swing_pose"]
