"""The three reports on the serve table, and the damp-ball landing check. Owner: aryan.

(a) Aim map, per target (and serve type): the landing spread ellipse (covariance; 1 sigma and the 95% ellipse,
    sqrt(5.991) sigma), the bias of the mean landing from the target spot, the in-rate with a Wilson 95% interval.
(b) Effort ladder, by serve type from second to first to flat out: the speed proxies (watch peak arm speed and the
    ball's average speed over the flight), the in-rate, and the scatter (RMS distance of each landing from its
    target group's mean landing).
(c) Miss finder, for each of the six measures named in advance (swing.MEASURES): the separation between serves
    that went in and serves that missed (out or net), d = (mean in - mean missed) / pooled SD, with a seeded
    bootstrap 95% interval. PRE-REGISTERED PASS RULE (written here before any session): a measure "separates" only
    if |d| >= D_BAR on BOTH days with the SAME sign, judged on the unrounded d (the rounded d is for display). A day
    with no d (fewer than MIN_GROUP serves in, or missed) counts as FAIL. One session gives REPORT only. The smallest
    d the sample can
    see (two-sided alpha 0.05, power 0.8) is (z_0.975 + z_0.8) sqrt(1/n_in + 1/n_missed): PREDICTED.
    Beside it, REPORT only and outside the pass rule: the same d with each measure first centred within its serve
    type, because a flat-out block changes both the swing and the miss rate.
(d) Landing check: clicked landings of the damp-ball serves against the tape-measured marks. Bar: at least 18 of 20
    within 20 cm (LANDING_BAR). Fewer than 20 marks gives REPORT. It also says how many tape marks fall inside the
    table's own 95% landing ellipse and the mean squared Mahalanobis distance of the tape marks from the clicks
    (about 2 when landing_unc_m is honest; well below 2: it is too large; well above: too small).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import norm

from serve import court as ct
from serve import labels as lb
from serve.errors import BadInputError

D_BAR = 0.5
ALPHA = 0.05
POWER = 0.8
N_BOOT = 2000
SEED = 20261213
MIN_GROUP = 3
CHI2_95_2D = 5.991
LANDING_TOL_M = 0.20
LANDING_BAR = (18, 20)  # at least 18 of 20 damp-ball landings within LANDING_TOL_M
MAHAL2_HONEST = 2.0  # the mean of e' cov^-1 e over landings when the 2 x 2 covariance is honest (chi-squared, 2 df)
# Pre-registered for the MOCK check L1b: mean Mahalanobis^2 between these, i.e. landing_unc_m within about 15% of
# honest either way (2 / 1.155^2 = 1.5, 2 / 0.866^2 = 2.67). Below: the uncertainty is overstated; above: understated.
MAHAL2_BAR = (1.5, 2.67)


def _f(v: Any, nd: int = 3) -> Any:
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def ellipse(xy: np.ndarray) -> dict[str, Any] | None:
    """1-sigma semi-axes, the 95% ellipse's, its area and the long axis's angle from +x (degrees)."""
    if len(xy) < 3:
        return None
    cov = np.cov(xy.T)
    w, v = np.linalg.eigh(cov)
    w = np.clip(w, 0, None)
    k = math.sqrt(CHI2_95_2D)
    return {"sd_long_m": _f(math.sqrt(w[1])), "sd_short_m": _f(math.sqrt(w[0])),
            "axis95_long_m": _f(k * math.sqrt(w[1])), "axis95_short_m": _f(k * math.sqrt(w[0])),
            "area95_m2": _f(math.pi * CHI2_95_2D * math.sqrt(w[0] * w[1])),
            "angle_deg": _f(math.degrees(math.atan2(v[1, 1], v[0, 1])), 1), "cov": cov.round(5).tolist()}


def _landed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r.get("landing_x_m") is not None]


def _in_rate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    called = [r for r in rows if r.get("in_out") in ("in", "out", "net")]
    k = sum(r["in_out"] == "in" for r in called)
    lo, hi = wilson(k, len(called))
    return {"n": len(called), "in": k, "in_rate": _f(k / len(called)) if called else None,
            "in_rate_95": [_f(lo), _f(hi)]}


def aim_map(table: dict[str, Any], targets: dict[str, tuple[float, float]] | None = None) -> dict[str, Any]:
    side = table["side"]
    groups = []
    for target in ct.TARGETS:
        for typ in ct.SERVE_TYPES:
            rows = [r for r in table["rows"] if r.get("target") == target and r.get("type") == typ]
            if not rows:
                continue
            land = _landed(rows)
            xy = np.array([[r["landing_x_m"], r["landing_y_m"]] for r in land], float).reshape(-1, 2)
            tgt = ct.target_xy(target, side, targets)
            g: dict[str, Any] = {"target": target, "type": typ, "target_xy_m": tgt.round(3).tolist(),
                                 "n_landed": len(land), **_in_rate(rows)}
            if len(land):
                mean = xy.mean(axis=0)
                bias_box = ct.to_box(mean, side)[0] - ct.to_box(tgt, side)[0]
                g.update(mean_xy_m=mean.round(3).tolist(), bias_side_m=_f(bias_box[0]), bias_depth_m=_f(bias_box[1]),
                         bias_m=_f(float(np.linalg.norm(mean - tgt))),
                         mean_dist_to_target_m=_f(float(np.mean(np.linalg.norm(xy - tgt, axis=1)))),
                         spread=ellipse(xy), points=xy.round(3).tolist())
            groups.append(g)
    return {"kind": "aim_map", "groups": groups,
            "reading": "bias_side_m > 0 means the serves land wider than the target on average; bias_depth_m > 0 "
                       "means deeper (closer to the service line). The 95% ellipse holds about 95% of landings if "
                       "they scatter normally."}


def effort_ladder(table: dict[str, Any]) -> dict[str, Any]:
    side = table["side"]
    steps = []
    for typ in ct.EFFORT_ORDER:
        rows = [r for r in table["rows"] if r.get("type") == typ]
        if not rows:
            continue
        step: dict[str, Any] = {"type": typ, "n": len(rows), **_in_rate(rows)}
        for k in ("peak_arm_speed_dps", "ball_speed_proxy_mps"):
            v = np.array([r[k] for r in rows if r.get(k) is not None], float)
            step[k] = {"n": int(v.size), "mean": _f(v.mean()) if v.size else None,
                       "sd": _f(v.std(ddof=1)) if v.size > 1 else None}
        resid = []
        for target in (*ct.TARGETS, None):
            land = [r for r in _landed(rows) if r.get("target") == target]
            if len(land) >= 2:
                xy = ct.to_box(np.array([[r["landing_x_m"], r["landing_y_m"]] for r in land]), side)
                resid.append(xy - xy.mean(axis=0))
        if resid:
            res = np.vstack(resid)
            step["scatter_rms_m"] = _f(float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)))))
            step["scatter_sd_side_m"] = _f(float(np.sqrt(np.mean(res[:, 0] ** 2))))
            step["scatter_sd_depth_m"] = _f(float(np.sqrt(np.mean(res[:, 1] ** 2))))
        else:
            step["scatter_rms_m"] = None
        steps.append(step)
    return {"kind": "effort_ladder", "steps": steps,
            "reading": "Speed proxies, not ball speeds: peak_arm_speed_dps is the watch's fastest wrist turn (a "
                       "lower bound at 100 Hz); ball_speed_proxy_mps is the average speed over the whole flight."}


def detectable_d(n1: int, n2: int, alpha: float = ALPHA, power: float = POWER) -> float | None:
    """The smallest standardised difference two groups of n1 and n2 see (two-sided alpha, power)."""
    if n1 < 2 or n2 < 2:
        return None
    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * math.sqrt(1 / n1 + 1 / n2))


def cohen_d(a: np.ndarray, b: np.ndarray) -> float | None:
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return None
    sp = math.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    return None if sp <= 0 else float((a.mean() - b.mean()) / sp)


def boot_d(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float | None, ...]:
    """Percentile 95% interval of d, resampling each group with replacement (seeded)."""
    if len(a) < MIN_GROUP or len(b) < MIN_GROUP:
        return None, None
    rng = np.random.default_rng(seed)
    A = a[rng.integers(0, len(a), (n_boot, len(a)))]
    B = b[rng.integers(0, len(b), (n_boot, len(b)))]
    n1, n2 = len(a), len(b)
    sp = np.sqrt(((n1 - 1) * A.var(axis=1, ddof=1) + (n2 - 1) * B.var(axis=1, ddof=1)) / (n1 + n2 - 2))
    ok = sp > 0
    d = (A.mean(axis=1)[ok] - B.mean(axis=1)[ok]) / sp[ok]
    if not d.size:
        return None, None
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def _groups(rows: list[dict[str, Any]], measure: str, centred: bool) -> tuple[np.ndarray, np.ndarray]:
    use = [r for r in rows if r.get(measure) is not None and r.get("in_out") in ("in", "out", "net")]
    vals = np.array([r[measure] for r in use], float)
    if centred and len(use):
        types = np.array([r.get("type") for r in use])
        for t in set(types):
            vals[types == t] -= vals[types == t].mean()
    went_in = np.array([r["in_out"] == "in" for r in use], bool)
    return vals[went_in], vals[~went_in]


def separation(rows: list[dict[str, Any]], measure: str, centred: bool = False, seed: int = SEED,
               n_boot: int = N_BOOT) -> dict[str, Any]:
    a, b = _groups(rows, measure, centred)
    out: dict[str, Any] = {"n_in": int(len(a)), "n_missed": int(len(b)), "d": None, "d_95": [None, None],
                           "detectable_d": _f(detectable_d(len(a), len(b)))}
    if len(a) < MIN_GROUP or len(b) < MIN_GROUP:
        out["why_empty"] = f"fewer than {MIN_GROUP} serves in, or fewer than {MIN_GROUP} missed, with this measure"
        return out
    d = cohen_d(a, b)
    lo, hi = boot_d(a, b, n_boot, seed)
    out.update(d=_f(d), d_unrounded=d, d_95=[_f(lo), _f(hi)], mean_in=_f(a.mean(), 4), mean_missed=_f(b.mean(), 4))
    return out


def pass_rule(d_days: list[float | None]) -> str:
    """The pre-registered rule: PASS ("separates") only with |d| >= D_BAR on both days and the same sign. Give the
    unrounded d. A day with no d counts as FAIL."""
    if len(d_days) < 2:
        return lb.REPORT
    d1, d2 = d_days[0], d_days[1]
    if d1 is None or d2 is None:
        return lb.FAIL
    return lb.PASS if abs(d1) >= D_BAR and abs(d2) >= D_BAR and np.sign(d1) == np.sign(d2) else lb.FAIL


def miss_finder(tables: list[dict[str, Any]], seed: int = SEED, n_boot: int = N_BOOT) -> dict[str, Any]:
    if not 1 <= len(tables) <= 2:
        raise BadInputError("the miss finder takes one session (REPORT) or two (the pass rule)")
    measures = tables[0]["measures"]
    out = []
    for m in measures:
        days = [separation(t["rows"], m, False, seed + i, n_boot) for i, t in enumerate(tables)]
        centred = [separation(t["rows"], m, True, seed + 100 + i, n_boot) for i, t in enumerate(tables)]
        verdict = pass_rule([d.get("d_unrounded") for d in days])  # the unrounded d: 0.4996 is not 0.5
        out.append({"measure": m, "days": days, "within_type_centred_REPORT": centred, "verdict": verdict,
                    "separates": verdict == lb.PASS})
    n = [sum(r.get("in_out") in ("in", "out", "net") for r in t["rows"]) for t in tables]
    plan = {f"80 serves, {int(p * 100)}% in": _f(detectable_d(int(round(80 * p)), 80 - int(round(80 * p))))
            for p in (0.5, 0.6, 0.7)}
    return {"kind": "miss_finder", "rule": f"a measure separates only if |d| >= {D_BAR} on both days with the same "
            "sign, on the unrounded d; a day with no d counts as FAIL (pre-registered; one session gives REPORT "
            "only)", "d_bar": D_BAR, "alpha": ALPHA, "power": POWER,
            "n_boot": n_boot, "seed": seed, "sessions": [t.get("session") for t in tables], "serves_with_outcome": n,
            "measures": out, "detectable_d_planned_PREDICTED": plan,
            "reading": "d > 0: serves that went in had the larger value. A d inside +-detectable_d is what chance "
                       "alone "
                       "often gives with this many serves."}


def landing_check(table: dict[str, Any], tape: list[dict[str, Any]]) -> dict[str, Any]:
    side = table["side"]
    by_id = {r["serve_id"]: r for r in table["rows"]}
    marks, unknown = [], []
    for m in tape:
        r = by_id.get(m["serve_id"])
        if r is None:
            unknown.append(m["serve_id"])
            continue
        if "x_m" in m:
            truth = np.array([m["x_m"], m["y_m"]])
        else:  # from the centre line towards the sideline; in front of the service line towards the net
            truth = ct.from_box(np.array([[m["from_centre_m"], ct.SERVICE_FROM_NET_M - m["from_service_line_m"]]]),
                                side)[0]
        item: dict[str, Any] = {"serve_id": m["serve_id"], "tape_xy_m": truth.round(3).tolist()}
        if r.get("landing_x_m") is None:
            item["why_empty"] = r["missing"].get("landing_x_m", "no landing")
        else:
            xy = np.array([r["landing_x_m"], r["landing_y_m"]])
            err = xy - truth
            item.update(clicked_xy_m=xy.round(3).tolist(), error_m=_f(float(np.linalg.norm(err))),
                        error_side_m=_f(float(ct.to_box(xy, side)[0, 0] - ct.to_box(truth, side)[0, 0])),
                        error_depth_m=_f(float(err[1])), within=bool(np.linalg.norm(err) <= LANDING_TOL_M))
            cov = np.array(r.get("landing_cov") or [[0, 0], [0, 0]], float)
            if np.linalg.det(cov) > 0:
                m2 = float(err @ np.linalg.solve(cov, err))
                item.update(mahalanobis2=_f(m2), in_95_ellipse=bool(m2 <= CHI2_95_2D))
        marks.append(item)
    scored = [m for m in marks if "error_m" in m]
    k = sum(m["within"] for m in scored)
    need, of = LANDING_BAR
    if len(marks) < of:
        verdict = lb.REPORT
    else:
        verdict = lb.PASS if k >= math.ceil(need / of * len(marks)) else lb.FAIL
    errs = np.array([m["error_m"] for m in scored], float)
    cover = [m["in_95_ellipse"] for m in scored if "in_95_ellipse" in m]
    m2s = [m["mahalanobis2"] for m in scored if m.get("mahalanobis2") is not None]
    return {"kind": "landing_check", "marks": marks, "unknown_serve_ids": unknown, "n_marks": len(marks),
            "n_scored": len(scored), "within": k, "tol_m": LANDING_TOL_M,
            "bar": f"at least {need} of {of} within {LANDING_TOL_M * 100:.0f} cm", "verdict": verdict,
            "median_error_m": _f(float(np.median(errs))) if errs.size else None,
            "rms_error_m": _f(float(np.sqrt(np.mean(errs ** 2)))) if errs.size else None,
            "mean_error_depth_m": _f(float(np.mean([m["error_depth_m"] for m in scored]))) if scored else None,
            "in_95_ellipse": f"{sum(cover)} of {len(cover)}" if cover else None,
            "mean_mahalanobis2": _f(float(np.mean(m2s))) if m2s else None,
            "mean_mahalanobis2_honest": MAHAL2_HONEST,
            "reading": "A steady POSITIVE depth error (the clicks land long) points first at clicking the ball in the "
                       "air on a frame next to the bounce, or at its centre: the ground homography maps a ball in the "
                       "air long, by about 7 x its height with the planned phone, which is 20 to 40 cm at 4K60. Click "
                       "where the ball meets the court, using v to see the frames either side. A steady depth error "
                       "of either sign that the corners' leave-one-out error also shows points at the calibration; a "
                       "spread error at the click or the frame timing (try 120 fps). in_95_ellipse well below 95%, or "
                       "mean_mahalanobis2 well above 2, means landing_unc_m is too small; mean_mahalanobis2 well "
                       "below 2 means it is too large."}


# ---- markdown ---------------------------------------------------------------------------------------------------


def _v(x: Any) -> str:
    return "n/a" if x is None else f"{x}"


def aim_md(rep: dict[str, Any]) -> list[str]:
    lines = ["## (a) Aim map", "",
             "| target | type | landed | in-rate (95%) | bias side, depth (m) | 95% ellipse long x "
             "short (m) |", "|---|---|---|---|---|---|"]
    for g in rep["groups"]:
        sp = g.get("spread") or {}
        lines.append(f"| {g['target']} | {g['type']} | {g['n_landed']} | {_v(g['in_rate'])} ({_v(g['in_rate_95'][0])} "
                     f"to {_v(g['in_rate_95'][1])}) | {_v(g.get('bias_side_m'))}, {_v(g.get('bias_depth_m'))} | "
                     f"{_v(sp.get('axis95_long_m'))} x {_v(sp.get('axis95_short_m'))} |")
    return lines + ["", rep["reading"], ""]


def ladder_md(rep: dict[str, Any]) -> list[str]:
    lines = ["## (b) Effort ladder", "",
             "| type | serves | in-rate | peak arm speed deg/s (n) | ball speed proxy m/s (n) "
             "| scatter RMS m |", "|---|---|---|---|---|---|"]
    for s in rep["steps"]:
        a, b = s["peak_arm_speed_dps"], s["ball_speed_proxy_mps"]
        lines.append(f"| {s['type']} | {s['n']} | {_v(s['in_rate'])} | {_v(a['mean'])} +- {_v(a['sd'])} ({a['n']}) | "
                     f"{_v(b['mean'])} +- {_v(b['sd'])} ({b['n']}) | {_v(s['scatter_rms_m'])} |")
    return lines + ["", rep["reading"], ""]


def miss_md(rep: dict[str, Any]) -> list[str]:
    lines = ["## (c) Miss finder", "", f"Rule (pre-registered): {rep['rule']}.", "",
             "| measure | day | in / missed | d (95% interval) | detectable d (PREDICTED) | within-type d (REPORT) | "
             "verdict |", "|---|---|---|---|---|---|---|"]
    for m in rep["measures"]:
        for i, (d, c) in enumerate(zip(m["days"], m["within_type_centred_REPORT"])):
            lines.append(f"| {m['measure']} | {i + 1} | {d['n_in']} / {d['n_missed']} | {_v(d['d'])} "
                         f"({_v(d['d_95'][0])} "
                         f"to {_v(d['d_95'][1])}) | {_v(d['detectable_d'])} | {_v(c['d'])} | "
                         f"{m['verdict'] if i == 0 else ''} |")
    plan = ", ".join(f"{k}: {v}" for k, v in rep["detectable_d_planned_PREDICTED"].items())
    return lines + ["", f"Detectable d for the planned session (PREDICTED): {plan}.", "", rep["reading"], ""]


def check_md(rep: dict[str, Any], label: str) -> str:
    lines = [f"# Landing check ({label}, report only)", "",
             f"{rep['within']} of {rep['n_scored']} clicked damp-ball landings are within {rep['tol_m'] * 100:.0f} cm "
             f"of the tape-measured mark ({rep['n_marks']} marks). Bar: {rep['bar']}. Verdict: {rep['verdict']}.", "",
             f"Median error {_v(rep['median_error_m'])} m, RMS {_v(rep['rms_error_m'])} m, mean depth error "
             f"{_v(rep['mean_error_depth_m'])} m (+ = long). Tape marks inside the table's 95% landing ellipse: "
             f"{_v(rep['in_95_ellipse'])}; mean Mahalanobis^2 {_v(rep['mean_mahalanobis2'])} (honest: about 2).", "",
             rep["reading"], ""]
    if rep["unknown_serve_ids"]:
        lines.append(f"Tape rows with no such serve: {', '.join(rep['unknown_serve_ids'])}.")
    return "\n".join(lines) + "\n"
