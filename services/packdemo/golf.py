"""The golf 7-iron report's own parts: the launch-monitor kit tier, the curve count and the flight the solver
refuses. Owner: aryan.

Kit tiers. Face angle, club path and club speed come only from a launch monitor (golf.md: a phone cannot measure
them to the 1 deg needed). Their numbers are their own kit tier: each carries the tier in the ledger and the
LAUNCH MONITOR tag on the page, beside its MEASURED (or MOCK) label. With no launch monitor in the kit they are NOT
MEASURED, even when the file holds a number; the start line and the curve seen on video only infer the face, and
are tagged with the phone tier.

Outcome. How far off the target line the ball started, either side (the start line's size). A good swing starts
within analysis.GOOD_M (2 deg, ASSUMED). The curve's direction is a word (left, straight, right): it is counted,
never given a median or a gap.

Flight. golf.md gives the ball's mass and size (the Rules of Golf), a (T) iron spin, and lift and drag only as
"published curves" with no numbers (research/golf.md: not sourced). The pack leaves drag_cd and lift_cl empty, so
strike.kernel.flight refuses to fly a golf ball, and the page says why rather than guess. Report only.
"""

from __future__ import annotations

from typing import Any

from strike.kernel.flight import ball_from_pack, coefficient
from strike.kernel.pack_v2 import PackError, PackV2

from packdemo import analysis, page
from packdemo.numbers import Ledger
from packdemo.page import e, n, own_best_section, tag, tier_tag, words

LAUNCH_MONITOR = "launch_monitor"
CURVE = {-1: "left", 0: "straight", 1: "right"}


def flight(p: PackV2) -> dict[str, Any]:
    """Ask the solver for the pack's drag, lift and ball; its refusal (a coefficient with no number) is the answer.
    Drag and lift are asked first: the ball's mass and size are open spec bounds, but drag and lift have no number."""
    try:
        for key in ("drag_cd", "lift_cl"):
            coefficient(p, key)
        ball, rec = ball_from_pack(p)
    except PackError as exc:
        return {"refused": True, "why": str(exc)}
    return {"refused": False, "why": "", "mass": ball.mass, "records": rec}  # only if a pack gives every number


def analyse(s: dict[str, Any], p: PackV2, rep: dict[str, Any]) -> None:
    """Adds the golf parts to the report (analysis.analyse calls this)."""
    vals, why = analysis._values(s, p, "curve_dir")
    good = analysis.good_flags(p, analysis.outcome_values(s, p))
    got = [(int(v), ok) for v, ok in zip(vals, good) if v is not None]
    rep["curve"] = {"measured": bool(got), "why": why,
                    "all": {w: sum(v == k for v, _ in got) for k, w in CURVE.items()},
                    "good": {w: sum(v == k and ok for v, ok in got) for k, w in CURVE.items()}}
    lm = [m for m in p.measures if m.kit == LAUNCH_MONITOR]
    have = LAUNCH_MONITOR in analysis.kit_of(s, p)
    rep["launch_monitor"] = {"have": have, "measures": [m.id for m in lm]}
    rep["golf_flight"] = flight(p)
    c = p.coefficient
    rep["golf_coefs"] = {"mass_max": c("ball_mass").pick("high"), "diameter_min": c("ball_diameter").pick("low"),
                         "spin_lo": c("iron_spin").pick("low"), "spin_hi": c("iron_spin").pick("high"),
                         "face_share": c("face_share_iron").pick(), "tempo": c("tempo_reference").pick(),
                         "downswing": c("downswing_reference").pick()}


def ledger(L: Ledger, rep: dict[str, Any], p: PackV2) -> None:
    page.outcome_ledger(L, rep["outcome"], "deg")
    L.set("good.deg", rep["good_m"], "deg", "a good swing starts within this of the target line, either side")
    for k, cnt in rep["curve"]["all"].items():
        L.count(f"curve.{k}", cnt, f"swings that curved {k} (phone video)", unit="n")
        L.count(f"curve.good.{k}", rep["curve"]["good"][k], f"good swings that curved {k}", unit="n")
    g = rep["golf_coefs"]
    L.set("spec.mass", g["mass_max"] * 1000, "g", "the ball's mass at most (R&A/USGA Equipment Rules)")
    L.set("spec.diameter", g["diameter_min"] * 1000, "spec mm", "the ball's diameter at least (R&A/USGA)")
    L.set("spec.spin.lo", g["spin_lo"], "rpm", "iron spin, low end (golf.md, marked (T): not re-checked)")
    L.set("spec.spin.hi", g["spin_hi"], "rpm", "iron spin, high end (golf.md, marked (T))")
    L.set("ref.face", g["face_share"] * 100, "%", "share of an iron's start set by the face (TrackMan)")
    L.set("ref.tempo", g["tempo"], "ratio", "published tempo (Garmin TruSwing; Grober): reference only")
    L.set("ref.downswing", g["downswing"], "s", "published downswing time (Grober): reference only")
    rows_ok = [r for r in rep["own_best"] if r["measured"]]
    L.count("lm.rows", sum(r["kit"] == LAUNCH_MONITOR for r in rows_ok), "rows from the launch monitor", unit="n")


def _launch_monitor_section(rep: dict[str, Any], N: dict[str, dict[str, Any]], p: PackV2) -> str:
    lm = rep["launch_monitor"]
    names = ", ".join(words(x) for x in lm["measures"])
    if lm["have"]:
        state = (f"Your kit has one, so {e(names)} are read from it: each carries the launch monitor's own tier "
                 f"{tier_tag(LAUNCH_MONITOR)} beside its label ({n(N, 'lm.rows')} rows above).")
    else:
        state = (f"Your kit has none, so {e(names)} are NOT MEASURED: the start line and the curve on video only "
                 "infer the face, and no face or path number is ever taken from video.")
    return (f'<section><h2>The launch-monitor tier</h2><p>Face angle, club path and club speed come only from a '
            f"launch monitor: a phone cannot measure them to the degree a fix needs. {state}</p>"
            f'<p class="soft">The face sets about {n(N, "ref.face")} {tag("ASSUMED")} of an iron&rsquo;s start '
            "and face minus path sets the curve (the D-plane): reference only, never a target.</p></section>")


def _curve_section(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    cv = rep["curve"]
    if not cv["measured"]:
        return (f'<section><h2>Curve</h2><p class="soft">curve dir: NOT MEASURED, {e(cv["why"] or "no value")}.'
                "</p></section>")
    cells = "".join(f"<td class=\"r\">{n(N, f'curve.{k}')}</td><td class=\"r tgt\">{n(N, f'curve.good.{k}')}</td>"
                    for k in CURVE.values())
    heads = "".join(f'<th class="lab r">{e(k)}</th><th class="lab r">good</th>' for k in CURVE.values())
    return (f'<section><h2>Curve {tag(rep["label"])}</h2><p class="soft">The curve&rsquo;s direction from '
            "down-the-line video (right-handed view), counted, never averaged. Your stock shot picks how it is read: "
            "a curve that is your pattern is not a fault.</p>"
            f'<div class="wrap"><table class="st"><thead><tr>{heads}</tr></thead><tbody><tr>{cells}</tr></tbody>'
            "</table></div></section>")


def _flight_section(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    fl = rep["golf_flight"]
    why = ("golf.md gives the lift and drag only as published curves, with no numbers, so the pack leaves them "
           "empty and the strike solver refuses to fly the ball: it never guesses a coefficient."
           if fl["refused"] else "the pack has every coefficient, but no launch data is measured here.")
    return (f'<section><h2>Ball flight: not predicted</h2><p>No predicted flight on this page: {why}</p>'
            f'<p class="soft">What golf.md does give, every one {tag("ASSUMED")}: the ball at most '
            f"{n(N, 'spec.mass')} and at least {n(N, 'spec.diameter')} across (the Rules of Golf), and an iron spin of "
            f"{n(N, 'spec.spin.lo')} to {n(N, 'spec.spin.hi')}, marked as not re-checked against its source. Launch "
            "data would be MEASURED only from a launch monitor, and any path from them PREDICTED.</p></section>")


def sections(rep: dict[str, Any], N: dict[str, dict[str, Any]], say_: Any, p: PackV2) -> list[str]:
    """The golf page's middle: own best, the launch-monitor tier, the curve and the refused flight."""
    intro = (f'<p class="soft">Outcome: how far off the target line each ball started, either side '
             f'({n(N, "o.landed")} of {n(N, "n.strikes")} had a start line, median {n(N, "o.median")}). A good '
             f'swing starts within {n(N, "good.deg")} {tag("ASSUMED")}: {n(N, "o.good")} did. Your own-best target '
             f'is the median over your best {n(N, "best.share")} by outcome, and has no value with fewer than '
             f'{n(N, "best.least")}. Tempo is read against your own best, never the published '
             f'{n(N, "ref.tempo")} or {n(N, "ref.downswing")} downswing.</p>')
    return [own_best_section(rep, N, say_, intro=intro), _launch_monitor_section(rep, N, p),
            _curve_section(rep, N), _flight_section(rep, N)]


__all__ = ["CURVE", "LAUNCH_MONITOR", "analyse", "flight", "ledger", "sections"]
