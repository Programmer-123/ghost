"""Your hits beside the reference template, feature by feature (Prompt 14, item 6).

    compare(you_rows, template)                          every feature in the fixed list
    compare(you_rows, template, "elbow_top_deg")         one of them
    toward_reference("contact_forward", you_rows, template)

For each feature: your median over your clean hits, the reference's median and band (the 10th to 90th
percentile of its clean hits), the difference (yours minus the reference's median) with an 80% range, and
whether that range is clear of zero. The range is a bootstrap: both sets of hits are resampled with
replacement, the difference of the medians taken each time, and its 10th and 90th percentiles kept. A feature
that either side can't give (fewer than MIN_YOURS of your hits have it, or the template has too few) is
CANNOT MEASURE, with the reason.

Video measurements of the hitting arm are marked not trusted when the virtual watch check (results.json
c3.virtual_watch, MEASURED) has a median correlation below TRUST_CORRELATION: the skeleton's arm then didn't
turn like the real arm, so its angles are shown but not leaned on.

toward_reference(fix): for one candidate fix, whether it moves you toward the reference band, away from it, or
neither. It is shown only: it never changes which fix is picked, and in blind trials it changes nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import REPO_ROOT, finite
from coach.rules_fix import FIX_COLUMNS
from reference.features import ARM_FEATURES, BY_NAME, COLUMN_FEATURE, FEATURE_NAMES, feature, hit_features
from reference.normalise import NormaliseError, normalise_row
from reference.rows import exclude_reference

MIN_YOURS = 5
N_BOOT = 2000
SEED = 0
RANGE_PCT = (10.0, 90.0)
TRUST_CORRELATION = 0.7
RESULTS = REPO_ROOT / "docs" / "showcase" / "results.json"
CANNOT = "CANNOT MEASURE"


def arm_trust(results_path: Path = RESULTS) -> dict[str, Any]:
    """Whether the video's arm angles are trusted, from results.json c3.virtual_watch (None = not checked yet)."""
    try:
        entry = json.loads(Path(results_path).read_text(encoding="utf-8")).get("c3", {}).get("virtual_watch")
    except (OSError, json.JSONDecodeError, AttributeError):
        entry = None
    if not isinstance(entry, dict) or entry.get("label") != "MEASURED":
        return {"trusted": None, "why": "the virtual watch check has not run on real hits yet "
                                        "(scripts/virtual_watch_check.py)"}
    corr = finite(entry.get("median_correlation"))
    if corr is None:
        return {"trusted": None, "why": "the virtual watch check gave no correlation"}
    if corr < TRUST_CORRELATION:
        return {"trusted": False, "median_correlation": corr,
                "why": f"the skeleton's arm turned unlike the watch (median correlation {corr:.2f}, below "
                       f"{TRUST_CORRELATION}), so the video's arm angles are not trusted"}
    return {"trusted": True, "median_correlation": corr,
            "why": f"the skeleton's arm turned like the watch (median correlation {corr:.2f})"}


def feature_values(rows: list[dict[str, Any]], skeletons: dict[str, dict] | None = None,
                   hands: dict[str, str] | None = None,
                   roll_ranges: dict[str, float] | None = None) -> dict[str, list[tuple[str, float]]]:
    """feature -> [(hit id, value)] over the clean rows (right-hand space), the skeletons normalised by hit id."""
    skeletons, hands, roll_ranges = skeletons or {}, hands or {}, roll_ranges or {}
    out: dict[str, list[tuple[str, float]]] = {name: [] for name in FEATURE_NAMES}
    for row in rows:
        if row.get("clean") is not True:
            continue
        hid = str(row.get("hit_id"))
        norm = None
        if hid in skeletons:
            try:
                norm = normalise_row(row, skeletons[hid], hands.get(hid))
            except NormaliseError:
                norm = None
        for name, v in hit_features(row, norm, roll_ranges.get(hid)).items():
            if v is not None:
                out[name].append((hid, float(v)))
    return out


def _boot_diff(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    d = np.median(a[ia], axis=1) - np.median(b[ib], axis=1)
    lo, hi = np.percentile(d, RANGE_PCT)
    return float(lo), float(hi)


def compare_feature(name: str, yours: list[float], template: dict[str, Any], *, you_label: str = "MEASURED",
                    trust: dict[str, Any] | None = None, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    f = feature(name)
    ref = (template.get("features") or {}).get(name) or {}
    out: dict[str, Any] = {"feature": name, "source": f.source, "unit": f.unit, "phase": f.phase, "means": f.means}
    ref_label = template.get("label", "MEASURED")
    if f.arm and trust is not None:
        out["trusted"], out["trust_why"] = trust.get("trusted"), trust.get("why")
    why = None
    if not ref.get("enough"):
        why = ref.get("why") or f"the reference template has too few hits with {name}"
    elif len(yours) < MIN_YOURS:
        why = (f"{len(yours)} of your clean hits have {name}; the comparison needs {MIN_YOURS}"
               + (": it comes from the watch's own samples, which were not given"
                  if name == "forearm_roll_range_150ms_deg" and not yours else ""))
    if why:
        out.update({"status": CANNOT, "why": why})
        return out
    a = np.asarray(yours, dtype=float)
    b = np.asarray(ref["values"], dtype=float)
    med = float(np.median(a))
    diff = med - float(ref["median"])
    lo, hi = _boot_diff(a, b, n_boot, seed)
    p10, p90 = float(ref["p10"]), float(ref["p90"])
    position = "below the band" if med < p10 else "above the band" if med > p90 else "inside the band"
    out.update({
        "status": "measured",
        "you": {"median": med, "n": int(len(a)), "label": you_label},
        "reference": {"median": float(ref["median"]), "p10": p10, "p90": p90, "n": int(ref["n"]), "label": ref_label,
                      "shown_as": "REFERENCE"},
        "difference": {"value": diff, "range80": [lo, hi], "clear_of_zero": bool(lo > 0 or hi < 0),
                       "label": "MOCK" if "MOCK" in (you_label, ref_label) else "MEASURED"},
        "position": position,
    })
    return out


def compare(you_rows: list[dict[str, Any]], template: dict[str, Any], feature_name: str | None = None, *,
            you_skeletons: dict[str, dict] | None = None, hands: dict[str, str] | None = None,
            roll_ranges: dict[str, float] | None = None, you_label: str = "MEASURED", results_path: Path = RESULTS,
            n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Your clean hits against the template, for one feature or every feature (see the module docstring)."""
    names = [feature(feature_name).name] if feature_name else list(FEATURE_NAMES)
    rows = exclude_reference(list(you_rows))
    values = feature_values(rows, you_skeletons, hands, roll_ranges)
    trust = arm_trust(results_path) if any(BY_NAME[n].arm for n in names) else None
    results = [compare_feature(n, [v for _, v in values[n]], template, you_label=you_label, trust=trust,
                               n_boot=n_boot, seed=seed) for n in names]
    return {
        "label": "MOCK" if "MOCK" in (you_label, template.get("label")) else "MEASURED",
        "reference_player": template.get("player_id"),
        "reference_clean_hits": template.get("clean_hits"),
        "reference_override": template.get("override"),
        "your_clean_hits": sum(1 for r in rows if r.get("clean") is True),
        "range": "80%: the 10th to 90th percentile of a bootstrap of the difference of medians",
        "arm_trust": trust,
        "features": results,
    }


def toward_reference(fix: str, you_rows: list[dict[str, Any]], template: dict[str, Any],
                     size: float | None = None) -> dict[str, Any]:
    """Does this fix move your median toward the reference band, away from it, or neither? Shown only."""
    if fix not in FIX_COLUMNS:
        raise ValueError(f"unknown fix {fix!r}; known fixes: {sorted(FIX_COLUMNS)}")
    column, sign = FIX_COLUMNS[fix]
    out: dict[str, Any] = {"fix": fix, "column": column, "shown_only": True,
                           "rule": "shown beside the fix; it never changes which fix is picked"}
    name = COLUMN_FEATURE.get(column) if column else None
    if name is None:
        return {**out, "feature": None, "verdict": "neither",
                "why": "the reference's fixed list has no number that this fix changes"}
    ref = (template.get("features") or {}).get(name) or {}
    out.update({"feature": name, "unit": BY_NAME[name].unit})
    if not ref.get("enough"):
        return {**out, "verdict": "neither", "why": ref.get("why") or "the reference has too few hits with it"}
    yours = [v for v in (finite(r.get(column)) for r in exclude_reference(list(you_rows)) if r.get("clean") is True)
             if v is not None]
    if len(yours) < MIN_YOURS:
        return {**out, "verdict": "neither", "why": f"{len(yours)} of your clean hits have {column}; {MIN_YOURS} needed"}
    med = float(np.median(yours))
    lo, hi = float(ref["p10"]), float(ref["p90"])
    out.update({"your_median": med, "band": [lo, hi]})
    if lo <= med <= hi:
        return {**out, "verdict": "neither", "why": "your median is already inside the reference band"}
    below = med < lo
    toward = (sign > 0) if below else (sign < 0)
    out["verdict"] = "toward" if toward else "away"
    out["why"] = (f"your median is {'below' if below else 'above'} the reference band, and this fix "
                  f"{'raises' if sign > 0 else 'lowers'} {column}")
    s = finite(size)
    if s is not None and toward:
        after = med + sign * s
        past = (after > hi) if below else (after < lo)
        out["after"] = after
        out["lands"] = "past the band" if past else ("inside the band" if lo <= after <= hi else "short of the band")
    return out


__all__ = ["ARM_FEATURES", "CANNOT", "MIN_YOURS", "TRUST_CORRELATION", "arm_trust", "compare", "compare_feature",
           "feature_values", "toward_reference"]
