"""Combine accepted pro forehands into one shape template.

For each phase:
- pose: the median body-coordinate pose (right, up, forward; hip-centred; torso
  lengths), for drawing the violet PRO SHAPE skeleton
- features, by one of two rules (recorded as "basis"):
  - "each swing": median, 10th and 90th percentile over the swings where that
    feature is shape-safe at that clip's frame rate, when at least MIN_SAFE are.
  - "many swings": with at least MIN_MEDIAN_SWINGS swings whose frame rate leaves
    the feature unbiased (sensitivity.json: mean timing error at most half the
    5 degree or 0.05 threshold), every such swing counts even though each one alone
    is too uncertain. Frame timing is random from swing to swing, so the median
    settles; the 10-90% range is narrowed by the known timing spread so that it
    describes the pros, not the cameras. Never for hand-landmark features, which
    blur at broadcast frame rates in a way the calibration cannot see.
  Otherwise the feature is shown as not measured (PROS NOT MEASURED): these clips can't measure it.

Medians and percentiles, not means, so one odd clip cannot drag the template.

A template built from hand-checked swings carries a `hand_checked` record, and status() gives the words shown with it
wherever it appears: "hand-checked, N pro swings, not independently validated" (the labels that chose its swings
cannot also test it). It is called forehand drive shape: the swings are picked as straight drives, but the shape
cannot tell a straight drive from a crosscourt one (a crosscourt drive sat among the drives on the 3 Dec check).

Groups: one template for all pros (pro_template.json) and one each for men's and
women's pros (pro_template_men.json, pro_template_women.json). choose() gives the
player the group they asked for, or falls back to all pros, and says so, when that
group has fewer than MIN_GROUP_SWINGS swings.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from proshape import LABEL, PHASES
from proshape.joints import normalise
from proshape.phases import phase_frames
from proshape.shape import FEATURES, THRESHOLD, timing_stats

MIN_SAFE = 3
MIN_MEDIAN_SWINGS = 30
P10_P90_SD = 2.563   # width of the 10-90% range of a normal distribution, in standard deviations
MIN_GROUP_SWINGS = 6
GROUPS = ("all", "men", "women")


def swing_record(swing: dict, source: dict) -> dict:
    """Strip a swing from swings.analyse down to what the template needs (no track)."""
    track = swing["_track"]
    frames = phase_frames(swing["marks"])
    poses = {p: np.round(normalise(track.world, i), 4).tolist() for p, i in frames.items()}
    return {k: swing[k] for k in ("id", "clip", "hand", "shot", "fps_real", "slowdown", "features")} | {
        "marks": {k: swing["marks"][k] for k in ("top", "forward", "contact", "finish")},
        "poses": poses, "source": source, "group": source.get("group", "unknown"),
        "intent": swing.get("intent", "unknown"), "intent_from": swing.get("intent_from", "not labelled")}


def _many_swings(records: list[dict], phase: str, feature: str, sens: dict | None,
                 min_median: int) -> dict | None:
    """The "many swings" rule (module doc), or None when it does not apply."""
    if sens is None or FEATURES[feature]["hand"]:
        return None
    limit = THRESHOLD[FEATURES[feature]["kind"]] / 2
    vals, noise = [], []
    for r in records:
        v = r["features"][phase][feature]
        if v["value"] is None or not np.isfinite(v["value"]):
            continue
        ts = timing_stats(feature, phase, float(r["fps_real"]), sens)
        if ts is None or abs(ts[0]) > limit:
            continue
        vals.append(float(v["value"]))
        noise.append(ts[1] ** 2)
    if len(vals) < min_median:
        return None
    vals = np.array(vals)
    med, p10, p90 = (float(x) for x in np.percentile(vals, [50, 10, 90]))
    observed_sd = (p90 - p10) / P10_P90_SD
    noise_sd = float(np.sqrt(np.mean(noise)))
    keep = float(np.sqrt(max(0.0, 1.0 - noise_sd ** 2 / observed_sd ** 2))) if observed_sd > 0 else 0.0
    return {"median": med, "p10": med - (med - p10) * keep, "p90": med + (p90 - med) * keep,
            "n": int(len(vals)), "measurable": True, "basis": "many swings",
            "timing_sd": round(noise_sd, 4), "raw_p10": p10, "raw_p90": p90}


def build(records: list[dict], min_safe: int = MIN_SAFE, group: str = "all", sens: dict | None = None,
          min_median: int = MIN_MEDIAN_SWINGS, intent: str = "straight-drive") -> dict:
    if not records:
        raise ValueError("No accepted pro swings to build a template from")
    phases = {}
    for p in PHASES:
        poses = np.array([r["poses"][p] for r in records], dtype=float)
        feats = {}
        for f in FEATURES:
            vals = np.array([r["features"][p][f]["value"] for r in records
                             if r["features"][p][f]["safe"] and r["features"][p][f]["value"] is not None],
                            dtype=float)
            many = _many_swings(records, p, f, sens, min_median)
            if many is not None and many["n"] > len(vals):
                feats[f] = many
            elif len(vals) >= min_safe:
                feats[f] = {"median": float(np.median(vals)), "p10": float(np.percentile(vals, 10)),
                            "p90": float(np.percentile(vals, 90)), "n": int(len(vals)), "measurable": True,
                            "basis": "each swing"}
            else:
                feats[f] = {"n": int(len(vals)), "measurable": False}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # a joint missing in every swing stays NaN
            pose = np.nanmedian(poses, axis=0)
        phases[p] = {"pose": [[None if not np.isfinite(v) else round(float(v), 4) for v in j] for j in pose],
                     "features": feats}
    sources, seen = [], set()
    for r in records:
        s = r["source"]
        if s.get("id") not in seen:
            seen.add(s.get("id"))
            sources.append({k: s.get(k) for k in ("id", "url", "player", "credit", "title", "channel", "license")})
    return {
        "label": LABEL, "group": group, "intent": intent,
        "what": ("Median posture of pro forehand drives (picked as straight drives; the shape can't tell a "
                 "straight drive from a crosscourt one)" if intent == "straight-drive"
                 else "Median posture of pro forehands of any kind (comparison only)")
                + " at four phase marks. Shape only: no speed, timing or ball flight is taken from pro clips.",
        "n_swings": len(records), "n_clips": len(sources), "min_safe": min_safe,
        "min_median": min_median if sens is not None else None,
        "fps_real": sorted(round(r["fps_real"], 1) for r in records),
        "phases": phases, "sources": sources,
        "swings": [{k: r.get(k) for k in ("id", "clip", "fps_real", "slowdown", "intent", "intent_from")}
                   for r in records],
    }


def status(template: dict) -> str | None:
    """The words shown with a template built from hand-checked swings (its `hand_checked` record), else None."""
    if not template.get("hand_checked"):
        return None
    return f"hand-checked, {template['n_swings']} pro swings, not independently validated"


def hand_checked_on_file(all_path: str | Path) -> bool:
    """Whether the template at all_path was built from hand-checked swings: proshape.run then leaves it (and its
    men's and women's files) alone unless told to replace it."""
    try:
        return bool(json.loads(Path(all_path).read_text()).get("hand_checked"))
    except (OSError, ValueError, AttributeError):
        return False


def template_path(all_path: str | Path, group: str) -> Path:
    all_path = Path(all_path)
    return all_path if group == "all" else all_path.with_name(f"{all_path.stem}_{group}{all_path.suffix}")


def choose(all_path: str | Path, group: str = "all", min_swings: int = MIN_GROUP_SWINGS) -> tuple[dict, str]:
    """The template for this group, or all pros with a note saying why."""
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}")
    every = json.loads(Path(all_path).read_text())
    if group == "all":
        return every, ""
    path = template_path(all_path, group)
    if path.exists():
        t = json.loads(path.read_text())
        if t["n_swings"] >= min_swings:
            return t, ""
        n = t["n_swings"]
    else:
        n = 0
    return every, (f"Only {n} {group}'s pro swing{'s' * (n != 1)} so far (need {min_swings}), "
                   f"so this compares with all {every['n_swings']} pro swings.")
