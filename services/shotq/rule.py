"""The pre-registered scoring rule for one straight forehand drive: good, bad, uncertain or unlabelled. Owner: aryan.

Written before any real session's outcomes were scored, and not to be tuned to one (docs/frontier/SHOTQ.md, "The
rule"). Every constant below is a squash fact or a choice made from squash coaching, never fitted to data.

A shot is judged only by where the ball went, on planes whose position is known:

- height:  the front-wall point's height within HEIGHT_TOL_M of the session's target height, and at least
           TIN_CLEAR_M above the tin.
- aim:     the front-wall point's distance from the forehand side wall within WALL_X_TOL_M of the target's.
- tight:   the first floor bounce at most TIGHT_X_M from the forehand side wall (full rule only).
- length:  the first floor bounce at least SHORT_LINE_M + LENGTH_MARGIN_M from the front wall and inside the
           court (full rule only).

Each component has a margin m (metres; positive inside the good region) and an uncertainty u (metres). It is PASS
when m >= u, FAIL when m <= -u, and UNSURE in between: a component whose verdict could flip within its own
uncertainty is never called. The shot is "good" when every component PASSes, "bad" when any FAILs, "uncertain"
otherwise, and "unlabelled" (with the reason) when an input the rule needs is missing. A missing input never gives
a label, good or bad, so that hits whose bounce was out of view are not silently judged by the wall alone.

Uncertainties: the wall point's wall_unc_m (a generous half-width, measure.wall_point) with WALL_MAP_UNC_M added in
quadrature, because wall_unc_m leaves out the wall map's own error (WALL_MAP_UNC_PREDICTED_M instead when the wall
point is PREDICTED: the variant RULE_ID_PREDICTED_WALL, added after review); the bounce's unc_x_m and unc_y_m (2.5 sd
per axis, bounce's own convention) as they are. An uncertainty that is not a finite number, a negative wall_unc_m,
or a bounce uncertainty of 0 or less counts as a missing input (unlabelled), never as certainty. With a wall
calibration (shotq.wallcal, added 15 Dec 2026) the image part is widened per axis first (wall_unc_x_m for the aim,
wall_unc_y_m for the height, each at least wall_unc_m), and the map part is added to each as before.

Pace is not scored: speed on a stock phone clip leans on the taped hitting spot and the target. It is reported
beside the label. Spin is not used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from physics.ball import COURT_LENGTH_M, SHORT_LINE_M, TIN_M

RULE_ID = "shotq-straight-drive-v1"
# ---- pre-registered constants (set 13 Dec 2026, before any real outcome was scored) -------------------------
HEIGHT_TOL_M = 0.50  # front-wall height may be this far above or below the target height
TIN_CLEAR_M = 0.15  # and must clear the top of the tin by this much
WALL_X_TOL_M = 0.40  # front-wall point within this of the target's distance from the forehand side wall
TIGHT_X_M = 0.70  # first bounce at most this far from the forehand side wall (about half a service box's width)
LENGTH_MARGIN_M = 0.60  # first bounce at least this far behind the short line
WALL_MAP_UNC_M = 0.03  # ASSUMED: the wall map's own error, added in quadrature to wall_unc_m
# Added after review (a declared variant with its own id): a wall point labelled PREDICTED came from a map that is not
# known to be hand-clicked (a stand-in fit, autocal), whose error is larger (the 11 Dec stand-in: 1 to 9 cm across).
WALL_MAP_UNC_PREDICTED_M = 0.10  # ASSUMED
RULE_ID_PREDICTED_WALL = "shotq-straight-drive-v1+predicted-wall-map-0.10"
LENGTH_SCALE_M = 1.0  # the length margin is divided by this for the ranking score (the depth of a good length)
# The ranking score divides each margin by its component's scale, so a shot's score is its worst component's
# share of that component's tolerance: 1.0 is dead on the target, 0 is on the edge, negative is outside.
SCALES = {"height": HEIGHT_TOL_M, "aim": WALL_X_TOL_M, "tight": TIGHT_X_M, "length": LENGTH_SCALE_M}
WALL_COMPONENTS = ("height", "aim")
BOUNCE_COMPONENTS = ("tight", "length")
RULES = {"wall": WALL_COMPONENTS, "full": WALL_COMPONENTS + BOUNCE_COMPONENTS}

PASS, FAIL, UNSURE = "pass", "fail", "unsure"
GOOD, BAD, UNCERTAIN, UNLABELLED = "good", "bad", "uncertain", "unlabelled"
LABELS = ("MEASURED", "PREDICTED", "MOCK")
FAULT_WORDS = {"height": ("low", "high"), "aim": ("in from the target", "out from the target"),
               "tight": ("loose", "loose"), "length": ("short", "long")}


class RuleError(ValueError):
    """A rule input that makes no sense (an unknown rule name, a target off the wall)."""


@dataclass(frozen=True)
class Target:
    """The aim point on the front wall from session.yaml: from the forehand side wall and above the floor, m."""
    x_m: float
    y_m: float
    source: str = "session.yaml target"


@dataclass
class Outcome:
    """One hit's ball outcome as the rule reads it. None means not measured. Labels per input."""
    hit_id: str
    wall_x_m: float | None = None
    wall_y_m: float | None = None
    wall_unc_m: float | None = None
    wall_label: str | None = None
    wall_why: str = ""  # why there is no wall point
    bounce_x_m: float | None = None
    bounce_y_m: float | None = None
    bounce_unc_x_m: float | None = None
    bounce_unc_y_m: float | None = None
    bounce_label: str | None = None
    bounce_why: str = ""  # why there is no bounce
    # Added 15 Dec 2026: the wall point's image uncertainty per axis after a wall calibration (None: wall_unc_m)
    wall_unc_x_m: float | None = None  # across, for the aim
    wall_unc_y_m: float | None = None  # up, for the height


@dataclass
class Component:
    name: str
    margin_m: float
    unc_m: float
    verdict: str
    fault: str = ""  # which way it missed, when it did not pass


@dataclass
class ShotLabel:
    hit_id: str
    rule: str
    label: str  # good, bad, uncertain, unlabelled
    data_label: str  # MEASURED, PREDICTED or MOCK: the worst of the inputs' labels
    components: list[Component] = field(default_factory=list)
    score: float | None = None  # the worst component's margin over its scale (higher is better)
    score_unc: float | None = None  # that component's uncertainty over its scale
    why: str = ""  # for unlabelled: what is missing; for bad: which components failed
    faults: list[str] = field(default_factory=list)
    rule_id: str = RULE_ID  # RULE_ID_PREDICTED_WALL when the wall point is PREDICTED


def finite(x: Any) -> float | None:
    """A finite float, or None for None, NaN, inf or anything that is not a number."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def worst_label(labels: list[str | None]) -> str:
    """MOCK if any input is MOCK, else PREDICTED if any is PREDICTED or unknown, else MEASURED."""
    ls = [str(x).upper() if x else "PREDICTED" for x in labels]
    if "MOCK" in ls:
        return "MOCK"
    if not ls or any(x != "MEASURED" for x in ls):
        return "PREDICTED"
    return "MEASURED"


def verdict(margin: float, unc: float) -> str:
    """PASS when the margin clears its uncertainty, FAIL when it misses by more than it, UNSURE in between."""
    if margin >= unc:
        return PASS
    if margin <= -unc:
        return FAIL
    return UNSURE


def wall_unc(wall_unc_m: float, predicted_map: bool = False) -> float:
    """The wall point's uncertainty as the rule uses it: wall_unc_m and the wall map's error in quadrature (the
    larger PREDICTED-map error when the wall point is PREDICTED)."""
    return math.hypot(wall_unc_m, WALL_MAP_UNC_PREDICTED_M if predicted_map else WALL_MAP_UNC_M)


def predicted_wall(o: Outcome) -> bool:
    return str(o.wall_label or "").upper() == "PREDICTED"


def components(o: Outcome, target: Target, rule: str) -> tuple[list[Component], list[str]]:
    """Each component of the rule for one outcome, and what is missing (an empty list when nothing is)."""
    if rule not in RULES:
        raise RuleError(f"unknown rule {rule!r}: use one of {sorted(RULES)}")
    missing: list[str] = []
    out: list[Component] = []
    wx, wy, wu = finite(o.wall_x_m), finite(o.wall_y_m), finite(o.wall_unc_m)
    if wx is None or wy is None:
        missing.append("no front-wall point" + (f" ({o.wall_why})" if o.wall_why else ""))
    elif wu is None or wu < 0:
        missing.append(f"front-wall point has no usable wall_unc_m ({o.wall_unc_m!r})")
    else:
        ux_img, uy_img = finite(o.wall_unc_x_m), finite(o.wall_unc_y_m)  # a wall calibration's, never narrower
        u_a = wall_unc(max(wu, ux_img) if ux_img is not None else wu, predicted_wall(o))
        u_h = wall_unc(max(wu, uy_img) if uy_img is not None else wu, predicted_wall(o))
        dy = wy - target.y_m
        m_h = min(HEIGHT_TOL_M - abs(dy), wy - (TIN_M + TIN_CLEAR_M))
        out.append(Component("height", m_h, u_h, verdict(m_h, u_h),
                             FAULT_WORDS["height"][dy > 0] if m_h < u_h else ""))
        dx = wx - target.x_m
        m_a = WALL_X_TOL_M - abs(dx)
        out.append(Component("aim", m_a, u_a, verdict(m_a, u_a), FAULT_WORDS["aim"][dx > 0] if m_a < u_a else ""))
    if rule == "full":
        bx, by = finite(o.bounce_x_m), finite(o.bounce_y_m)
        ux, uy = finite(o.bounce_unc_x_m), finite(o.bounce_unc_y_m)
        if bx is None or by is None:
            missing.append("no floor bounce" + (f" ({o.bounce_why})" if o.bounce_why else ""))
        elif ux is None or uy is None or ux <= 0 or uy <= 0:
            missing.append(f"floor bounce has no usable uncertainty (unc_x_m {o.bounce_unc_x_m!r}, "
                           f"unc_y_m {o.bounce_unc_y_m!r})")
        else:
            m_t = TIGHT_X_M - max(bx, 0.0)  # a bounce measured outside the side wall counts as touching it
            out.append(Component("tight", m_t, ux, verdict(m_t, ux), FAULT_WORDS["tight"][0] if m_t < ux else ""))
            front, back = by - (SHORT_LINE_M + LENGTH_MARGIN_M), COURT_LENGTH_M - by
            m_l = min(front, back)
            fault = (FAULT_WORDS["length"][0] if front < back else FAULT_WORDS["length"][1]) if m_l < uy else ""
            out.append(Component("length", m_l, uy, verdict(m_l, uy), fault))
    return out, missing


def label_shot(o: Outcome, target: Target, rule: str, session_mock: bool = False) -> ShotLabel:
    """The rule's verdict on one shot (module doc)."""
    comps, missing = components(o, target, rule)
    inputs = [o.wall_label] + ([o.bounce_label] if rule == "full" else [])
    data_label = "MOCK" if session_mock else worst_label(inputs)
    rid = RULE_ID_PREDICTED_WALL if predicted_wall(o) else RULE_ID
    if missing:
        return ShotLabel(o.hit_id, rule, UNLABELLED, data_label, comps, why="; ".join(missing), rule_id=rid)
    worst = min(comps, key=lambda c: c.margin_m / SCALES[c.name])
    score, score_unc = worst.margin_m / SCALES[worst.name], worst.unc_m / SCALES[worst.name]
    fails = [c for c in comps if c.verdict == FAIL]
    faults = [f"{c.name}: {c.fault}" for c in comps if c.verdict != PASS and c.fault]
    if fails:
        return ShotLabel(o.hit_id, rule, BAD, data_label, comps, score, score_unc,
                         "failed " + ", ".join(c.name for c in fails), faults, rid)
    if all(c.verdict == PASS for c in comps):
        return ShotLabel(o.hit_id, rule, GOOD, data_label, comps, score, score_unc, "", [], rid)
    unsure = [c.name for c in comps if c.verdict == UNSURE]
    return ShotLabel(o.hit_id, rule, UNCERTAIN, data_label, comps, score, score_unc,
                     "could flip within its uncertainty: " + ", ".join(unsure), faults, rid)


def true_label(o: Outcome, target: Target, rule: str) -> str | None:
    """The rule with every uncertainty set to zero (for MOCK truth only): good or bad, or None if missing."""
    comps, missing = components(o, target, rule)
    if missing:
        return None
    return GOOD if all(c.margin_m >= 0 for c in comps) else BAD


def true_score(o: Outcome, target: Target, rule: str) -> float | None:
    comps, missing = components(o, target, rule)
    if missing:
        return None
    return min(c.margin_m / SCALES[c.name] for c in comps)


def rule_text() -> dict[str, Any]:
    """The rule's constants, for every output (so a report always says which rule made it)."""
    return {"rule_id": RULE_ID, "height_tol_m": HEIGHT_TOL_M, "tin_top_m": TIN_M, "tin_clear_m": TIN_CLEAR_M,
            "wall_x_tol_m": WALL_X_TOL_M, "tight_x_m": TIGHT_X_M, "short_line_m": SHORT_LINE_M,
            "length_margin_m": LENGTH_MARGIN_M, "court_length_m": COURT_LENGTH_M,
            "wall_map_unc_m": WALL_MAP_UNC_M, "wall_map_unc_label": "ASSUMED", "length_scale_m": LENGTH_SCALE_M,
            "wall_map_unc_predicted_m": WALL_MAP_UNC_PREDICTED_M, "rule_id_predicted_wall": RULE_ID_PREDICTED_WALL,
            "predicted_wall_note": "a PREDICTED wall point (map not known to be hand-clicked) uses the larger "
                                   "ASSUMED map error: a declared variant added after review",
            "verdict": "pass when margin >= unc, fail when margin <= -unc, else unsure",
            "shot": "good if every component passes, bad if any fails, uncertain otherwise, unlabelled if an "
                    "input is missing", "pace": "reported, not scored", "spin": "not used"}
