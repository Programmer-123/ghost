"""check_difference: a difference Claude saw on the contact sheet, measured by the code (Prompt 14, watch-both).

Claude names a feature from the fixed list (reference/features.py), the phase it saw it at and the way the
player differs (a direction from a small enum). The code measures it on the same hits and answers:

    SUPPORTED       the measurement shows it, clear of noise
    NOT SUPPORTED   the measurement doesn't show it (inside the noise, or the other way)
    CANNOT MEASURE  the code has no number for it (no such number at that phase, a direction that doesn't
                    apply to the feature, too few hits, or a measurement marked not trusted)

Against the reference (the default): the difference is your median minus the reference's median, with the
80% range compare.py gives (a bootstrap over both sets of hits). SUPPORTED when that whole range is on the
side the direction says. An arm angle from video is CANNOT MEASURE while the virtual watch check says the
skeleton's arm is not trusted.

Against PRO SHAPE (posture only): the feature is one of PRO SHAPE's shape features at one of its four phase
marks, measured the PRO SHAPE way on each of your hits (proshape.compare: peak hand speed for contact, the same
feature code). The pros' template gives only a median and a 10th to 90th percentile range, so SUPPORTED means
the 80% range of your median (a bootstrap over your hits) is wholly beyond the pros' range on the side the
direction says: different from pros in general, not just from the middle pro. A feature the template marks
not measurable is CANNOT MEASURE. PRO SHAPE never compares speed, timing or the ball.

Directions:
    more, less                      a bigger or smaller number (each feature says what bigger means)
    further_forward, further_back   the hand's place against the front foot (hand_vs_front_foot_m and _per_leg;
                                    PRO SHAPE's hand_ahead_ratio)
    earlier, later                  contact further in front or further back of the front foot, the way a coach
                                    says "take it earlier" (hand_vs_front_foot_m and _per_leg); PRO SHAPE has no
                                    timing, so never against the pros
    more_closed, more_open          the forearm's roll at contact: more pronation closes a forehand's face
"""

from __future__ import annotations

from typing import Any

import numpy as np

from coach.hits import finite
from coach.rules_fix import ROLL_CLOSES
from proshape import PHASES as PRO_PHASES
from proshape.shape import FEATURES as PRO_FEATURES
from reference.compare import CANNOT, MIN_YOURS, N_BOOT, RANGE_PCT, SEED
from reference.contact_sheet import PHASE_NAMES
from reference.features import BY_NAME, FEATURE_NAMES

SUPPORTED, NOT_SUPPORTED = "SUPPORTED", "NOT SUPPORTED"
VERDICTS = (SUPPORTED, NOT_SUPPORTED, CANNOT)
DIRECTIONS = ("more", "less", "earlier", "later", "more_open", "more_closed", "further_forward", "further_back")
AGAINST = ("reference", "pro")

# The phases at which each reference feature can be checked. A number read at a mark is checked at that mark;
# the forearm's turn rate and roll range cover the forward swing up to contact; ball numbers at any phase.
REFERENCE_PHASES: dict[str, tuple[str, ...]] = {
    "forearm_roll_at_contact_deg": ("contact",),
    "forearm_roll_range_150ms_deg": ("forward", "contact"),
    "peak_rot_dps": ("forward", "contact"),
    "wrist_ext_at_contact_deg": ("contact",),
    "hand_vs_front_foot_m": ("contact",),
    "hand_vs_front_foot_per_leg": ("contact",),
    "shoulder_turn_top_deg": ("top",),
    "elbow_at_contact_deg": ("contact",),
    "elbow_top_deg": ("top",),
    "speed_launch_mps": PHASE_NAMES,
    "wall_x_m": PHASE_NAMES,
    "wall_y_m": PHASE_NAMES,
}
assert set(REFERENCE_PHASES) == set(FEATURE_NAMES), "every feature needs its phases"

# What "more" means for each feature, in words.
BIGGER = {
    "forearm_roll_at_contact_deg": "more pronation at contact, which closes a forehand's face",
    "forearm_roll_range_150ms_deg": "the forearm rolled further in the 150 ms before contact",
    "peak_rot_dps": "the forearm turned faster",
    "wrist_ext_at_contact_deg": "a straighter wrist at contact (180 is straight)",
    "hand_vs_front_foot_m": "the hand further in front of the front foot at contact",
    "hand_vs_front_foot_per_leg": "the hand further in front of the front foot at contact, over leg length",
    "shoulder_turn_top_deg": "the shoulders turned further away from the front wall at the top",
    "elbow_at_contact_deg": "a straighter elbow at contact (180 is straight)",
    "elbow_top_deg": "a straighter elbow at the top (180 is straight)",
    "speed_launch_mps": "a faster ball off the racket",
    "wall_x_m": "the ball struck the front wall further from the forehand side wall",
    "wall_y_m": "the ball struck the front wall higher",
}
assert set(BIGGER) == set(FEATURE_NAMES)
FORWARD_FEATURES = ("hand_vs_front_foot_m", "hand_vs_front_foot_per_leg")
PRO_FORWARD_FEATURES = ("hand_ahead_ratio",)


def direction_sign(feature: str, direction: str, against: str = "reference") -> tuple[int | None, str]:
    """(+1 or -1, how the direction is read): the sign of "yours minus theirs" the direction claims. (None, why)
    when the direction doesn't apply to the feature."""
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {list(DIRECTIONS)}, not {direction!r}")
    pro = against == "pro"
    if direction in ("more", "less"):
        sign = 1 if direction == "more" else -1
        if pro:
            spec = PRO_FEATURES[feature]
            return sign, f"{'a bigger' if sign > 0 else 'a smaller'} {spec['label'].lower()} ({spec['note']})"
        word = BIGGER[feature]
        return sign, (word if sign > 0 else f"the opposite of: {word}")
    forward = PRO_FORWARD_FEATURES if pro else FORWARD_FEATURES
    if direction in ("further_forward", "further_back"):
        if feature not in forward:
            return None, (f"{direction} applies only to the hand's place against the "
                          f"{'hips (hand_ahead_ratio)' if pro else 'front foot (hand_vs_front_foot_m)'}")
        sign = 1 if direction == "further_forward" else -1
        return sign, "the hand further in front" if sign > 0 else "the hand further back"
    if direction in ("earlier", "later"):
        if pro:
            return None, "PRO SHAPE compares posture only, never timing; try further_forward with hand_ahead_ratio"
        if feature not in FORWARD_FEATURES:
            return None, ("earlier and later are read as contact further in front or further back of the front "
                          "foot, so they apply only to hand_vs_front_foot_m (and _per_leg); the fixed list has no "
                          "timing number")
        sign = 1 if direction == "earlier" else -1
        return sign, ("contact further in front of the front foot (taken earlier)" if sign > 0
                      else "contact further back (taken later)")
    # more_closed / more_open
    if pro or feature != "forearm_roll_at_contact_deg":
        return None, ("more_closed and more_open apply only to the forearm's roll at contact "
                      "(forearm_roll_at_contact_deg)" + ("; PRO SHAPE has no forearm roll" if pro else ""))
    closes = 1 if ROLL_CLOSES > 0 else -1
    sign = closes if direction == "more_closed" else -closes
    return sign, "the forearm rolled over further, closing the face" if direction == "more_closed" else \
        "the forearm rolled over less, which opens the face"


def _phase_problem(feature: str, phase: str) -> str | None:
    if phase not in PHASE_NAMES:
        raise ValueError(f"phase must be one of {list(PHASE_NAMES)}, not {phase!r}")
    allowed = REFERENCE_PHASES[feature]
    if phase in allowed:
        return None
    other = [n for n, ph in REFERENCE_PHASES.items() if phase in ph and n != feature and ph != PHASE_NAMES
             and BY_NAME[n].unit == BY_NAME[feature].unit]
    hint = f"; at {phase}, try {', '.join(other)}" if other else f"; the fixed list has no such number at {phase}"
    return f"{feature} is measured at {' or '.join(allowed)}, not at {phase}{hint}"


def _verdict(sign: int, lo: float, hi: float, edge_lo: float = 0.0, edge_hi: float = 0.0) -> str:
    return SUPPORTED if (sign > 0 and lo > edge_hi) or (sign < 0 and hi < edge_lo) else NOT_SUPPORTED


def check_reference(feature: str, phase: str, direction: str, compared: dict[str, Any]) -> dict[str, Any]:
    """The verdict against the reference, from compare.compare_feature's result for this feature."""
    if feature not in BY_NAME:
        raise ValueError(f"unknown feature {feature!r}; the fixed list is {list(FEATURE_NAMES)}")
    out: dict[str, Any] = {"feature": feature, "phase": phase, "direction": direction, "against": "reference",
                           "unit": BY_NAME[feature].unit, "source": BY_NAME[feature].source}
    why = _phase_problem(feature, phase)
    sign, reads = direction_sign(feature, direction)
    out["reads_as"] = reads
    if why is None and sign is None:
        why = reads
    if why is None and compared.get("status") == CANNOT:
        why = compared.get("why") or "the comparison could not measure it"
    if why is None and compared.get("trusted") is False:
        why = f"the video's arm angles are not trusted: {compared.get('trust_why')}"
    if why is not None:
        return {**out, "verdict": CANNOT, "why": why}
    d = compared["difference"]
    lo, hi = (float(v) for v in d["range80"])
    verdict = _verdict(sign, lo, hi)
    out.update({"verdict": verdict, "you": compared["you"], "reference": compared["reference"], "difference": d,
                "position": compared.get("position")})
    if compared.get("trusted") is None and "trusted" in compared:
        out["trust_note"] = compared.get("trust_why")
    if verdict == SUPPORTED:
        out["why"] = "the 80% range of the difference is wholly on that side of zero"
    elif (sign > 0 and hi < 0) or (sign < 0 and lo > 0):
        out["why"] = "the measurement goes the other way: the whole 80% range is on the opposite side of zero"
    else:
        out["why"] = "the 80% range of the difference includes zero, so the hits can't tell it from noise"
    return out


def _boot_median(values: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    lo, hi = np.percentile(np.median(values[idx], axis=1), RANGE_PCT)
    return float(lo), float(hi)


def check_pro(feature: str, phase: str, direction: str, per_hit: list[tuple[str, dict[str, Any]]],
              min_hits: int = MIN_YOURS) -> dict[str, Any]:
    """The verdict against PRO SHAPE, from proshape.compare's result for each of your hits (or {"error": ...})."""
    if feature not in PRO_FEATURES:
        raise ValueError(f"unknown PRO SHAPE feature {feature!r}; PRO SHAPE's features are {list(PRO_FEATURES)}")
    if phase not in PHASE_NAMES:
        raise ValueError(f"phase must be one of {list(PHASE_NAMES)}, not {phase!r}")
    kind = PRO_FEATURES[feature]["kind"]
    out: dict[str, Any] = {"feature": feature, "phase": phase, "direction": direction, "against": "pro",
                           "unit": "deg" if kind == "deg" else "", "label_pro": "PRO SHAPE · shape only"}
    sign, reads = direction_sign(feature, direction, "pro")
    out["reads_as"] = reads
    if phase not in PRO_PHASES:
        return {**out, "verdict": CANNOT, "why": f"PRO SHAPE has marks at {', '.join(PRO_PHASES)} only, no {phase}"}
    if sign is None:
        return {**out, "verdict": CANNOT, "why": reads}
    values: list[float] = []
    skipped: dict[str, list[str]] = {}
    pro_row: dict[str, Any] | None = None
    note = ""
    for hid, result in per_hit:
        if not isinstance(result, dict) or "error" in result or not isinstance(result.get("rows"), list):
            skipped.setdefault("no PRO SHAPE comparison for this hit", []).append(hid)
            continue
        note = note or str(result.get("group_note") or "")
        out.setdefault("template", result.get("template"))
        row = next((r for r in result["rows"] if r.get("phase") == phase and r.get("feature") == feature), None)
        if row is None:
            skipped.setdefault("no row for it", []).append(hid)
            continue
        pro_row = pro_row or row
        if row.get("verdict") == "PROS NOT MEASURABLE":
            return {**out, "verdict": CANNOT, "group_note": note,
                    "why": f"the pro clips can't measure {feature} at {phase} at their frame rates "
                           f"({row.get('pro_n')} pro swings had it safely), so PRO SHAPE marks it not measurable"}
        v = finite(row.get("you"))
        if row.get("verdict") == "YOUR CLIP TOO SLOW" or v is None:
            skipped.setdefault("your clip too slow for it", []).append(hid)
            continue
        values.append(v)
    out["group_note"] = note
    out["left_out"] = skipped
    if len(values) < min_hits or pro_row is None:
        return {**out, "verdict": CANNOT,
                "why": f"{len(values)} of your hits could be measured the PRO SHAPE way; {min_hits} are needed"}
    a = np.asarray(values, dtype=float)
    med = float(np.median(a))
    lo, hi = _boot_median(a)
    p10, p90, pmed = (float(pro_row[k]) for k in ("pro_p10", "pro_p90", "pro_median"))
    verdict = _verdict(sign, lo, hi, edge_lo=p10, edge_hi=p90)
    out.update({"verdict": verdict, "you": {"median": med, "range80": [lo, hi], "n": int(len(a))},
                "pro": {"median": pmed, "p10": p10, "p90": p90, "n": int(pro_row.get("pro_n") or 0)}})
    if verdict == SUPPORTED:
        out["why"] = "the 80% range of your median is wholly beyond the pros' 10-90% range on that side"
    elif (sign > 0 and hi < p10) or (sign < 0 and lo > p90):
        out["why"] = "the measurement goes the other way: your median is beyond the pros' range on the opposite side"
    else:
        out["why"] = "the 80% range of your median reaches into the pros' 10-90% range, so it isn't clear of it"
    return out


__all__ = ["AGAINST", "BIGGER", "DIRECTIONS", "NOT_SUPPORTED", "REFERENCE_PHASES", "SUPPORTED", "VERDICTS",
           "check_pro", "check_reference", "direction_sign"]
