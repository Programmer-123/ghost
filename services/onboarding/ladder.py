"""The sensor ladder: what each sensor set needs before its advice can be trusted, and what adding the watch saves. Owner: aryan.

For one order of blocks, every sensor set (model/data.py FEATURE_SETS: the camera alone, the watch alone, both)
is scored on the same training hits in the same order, the same held-out day and the same trials
(onboarding/metrics.py). The ladder puts their M1, M2 and held-out error at the full session side by side, then

    hits saved by adding the watch = M2(camera) - M2(both)

with a paired interval: each bootstrap draw resamples the held-out trials within each fault once and scores
both sensor sets on that same resample. (The held-out day has one block per fault, so the paired resample is
of the trials inside each fault block, not of whole blocks.) When M2 is "never" for either set, "never" is
printed and no difference is computed. The held-out error saved at the full session (camera minus both, per
wall outcome) uses the same whole-block resamples of the held-out day as M3.

A sensor is worth the hits it saves a new player (docs/frontier/ONBOARDING.md, "What a sensor is worth").
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from onboarding.boot import band, difference_interval, m2_draws

WITHOUT, WITH = "camera", "both"  # the saving compares the camera alone with the camera and the watch
OUTCOME_WORDS = {"wall_y_m": "wall height", "wall_x_m": "wall sideways"}


def _diff(v: float) -> Any:
    """A difference of two hit counts for printing and JSON: whole hits, or which side never got there."""
    if math.isnan(v):
        return None
    if math.isinf(v):
        return f"{WITHOUT} never" if v > 0 else f"{WITH} never"
    return int(v)


def mae_draws(err: np.ndarray, member: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """(draws, outcomes) mean absolute error on each whole-block resample of the held-out day. err is
    (rows, outcomes), member (blocks, rows) says which block each row is in, counts (draws, blocks)."""
    sizes = member.sum(axis=1)
    return (counts @ (member @ err)) / (counts @ sizes)[:, None]


def build(summaries: dict[str, dict[str, Any]], rights: dict[str, np.ndarray], ns: list[int], idx: np.ndarray,
          final_err: dict[str, np.ndarray], member: np.ndarray, counts: np.ndarray,
          outcomes: tuple[str, ...]) -> dict[str, Any]:
    """The ladder for one order. summaries: metrics.summarise output per sensor set; rights: (steps, trials) per
    set; ns: clean hits after each step (the same for every set); idx: the trial resamples; final_err: (rows,
    outcomes) absolute error at the full session per set; member and counts: the held-out block resamples."""
    first = next(iter(summaries.values()))
    label = first["label"]
    sets = {s: {"features": list(v["features"]), "m1": v["m1"], "m2": v["m2"], "m3_final": v["m3_final"]}
            for s, v in summaries.items()}
    out: dict[str, Any] = {"label": label, "report_only": True, "order": first["order"], "sets": sets,
                           "saving": None, "error_saving": None}
    if WITHOUT not in summaries or WITH not in summaries:
        return out
    a, b = summaries[WITHOUT]["m2"]["value"], summaries[WITH]["m2"]["value"]
    never = [s for s, v in ((WITHOUT, a), (WITH, b)) if v == "never"]
    if never:
        out["saving"] = {"value": "never", "computed": False, "unit": "clean hits", "label": label,
                         "why": f"M2 is never for {' and '.join(never)}, so no difference is computed"}
    else:
        da, db = m2_draws(rights[WITHOUT], ns, idx), m2_draws(rights[WITH], ns, idx)
        lo, hi, both_never = difference_interval(da, db)
        out["saving"] = {"value": int(a) - int(b), "interval": [_diff(lo), _diff(hi)], "computed": True,
                         "unit": "clean hits", "label": label, "draws": int(len(idx)),
                         "draws_both_never": both_never,
                         "interval_from": f"{len(idx)} paired resamples of the held-out trials within each fault"}
    d = mae_draws(final_err[WITHOUT], member, counts) - mae_draws(final_err[WITH], member, counts)
    lo, hi = band(d, axis=0)
    point = final_err[WITHOUT].mean(axis=0) - final_err[WITH].mean(axis=0)
    out["error_saving"] = {
        "n": int(ns[-1]),
        "mae_m": {c: {"value": float(point[j]), "interval": [float(lo[j]), float(hi[j])], "unit": "m",
                      "label": label} for j, c in enumerate(outcomes)},
        "interval_from": f"{len(counts)} paired resamples of the held-out day's blocks"}
    return out


def _count(v: Any) -> str:
    return "never" if v in ("never", None) else str(v)


def render(lad: dict[str, Any], policy: str) -> list[str]:
    """The ladder as text lines."""
    label = lad["label"]
    lines = [f"  SENSOR LADDER ({label}, report only), order: {policy}. Every set: the same hits in the same order, "
             "the same held-out day and the same trials.",
             "   sensors  features  M1 hits to gate [90%]   M2 hits to direction [90%]   "
             "held-out MAE at full session, m [90%]"]
    for s, v in lad["sets"].items():
        m1, m2, m3 = v["m1"], v["m2"], v["m3_final"]
        errs = ", ".join(f"{OUTCOME_WORDS.get(c, c)} {e['value']:.3f} ({e['interval'][0]:.3f} to {e['interval'][1]:.3f})"
                         for c, e in m3["mae_m"].items())
        cap = "" if m2["cap"] >= 0.7 else f" (cap {m2['cap']:.0%}: never by construction)"
        lines.append(f"   {s:<8s} {len(v['features']):^8d}  {_count(m1['value']):>5s} "
                     f"({_count(m1['interval'][0])} to {_count(m1['interval'][1])}){'':<6s}"
                     f"{_count(m2['value']):>5s} ({_count(m2['interval'][0])} to {_count(m2['interval'][1])}){cap}"
                     f"   {errs}")
    sv = lad.get("saving")
    if sv is not None:
        if sv["computed"]:
            lo, hi = (str(x) for x in sv["interval"])
            text = f"{sv['value']} clean hits (90% interval {lo} to {hi}) {label}"
        else:
            text = f"never: {sv['why']}"
        lines.append(f"   hits saved by adding the watch, M2(camera) - M2(both): {text}")
    es = lad.get("error_saving")
    if es is not None:
        parts = ", ".join(f"{OUTCOME_WORDS.get(c, c)} {e['value']:+.3f} m ({e['interval'][0]:+.3f} to "
                          f"{e['interval'][1]:+.3f})" for c, e in es["mae_m"].items())
        lines.append(f"   held-out error saved by adding the watch at {es['n']} hits (camera minus both): {parts} "
                     f"{label}")
    return lines


__all__ = ["WITH", "WITHOUT", "build", "mae_draws", "render"]
