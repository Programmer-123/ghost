"""The six-part causal analysis of one session's instructed blocks. Report only. Owner: aryan.

    first_stage      1. what each instruction did to every feature, and whether it moved the one it was meant to
    drift_table      2. the change across the session read off the normal blocks, and what it cannot tell
    slopes           3. the within slope, the between slope, their difference, and the noise-corrected within slope
    instruments      4. instructions as instruments: 2SLS, LIML and JIVE with the first-stage strength
    (calib.py, rules.py)  5. the model's and RULES' interventional calibration
    fix_verdicts     6. per fix: supported, contradicted or not testable from this session's blocks

Every function takes a core.Hits and returns plain dicts and lists (ready for JSON). Block means and shifts
carry the label of the hits they came from (MEASURED or MOCK); slopes, instrument estimates, calibration slopes
and per-fix verdicts are fitted, labelled core.fitted_label ("FITTED from MEASURED hits", or MOCK). The caller
adds "report_only": true.

The gate on an instruction (STRONG): its target feature must have moved by at least MIN_SHIFT_SD of that
feature's spread inside blocks AND the shift must stand clear of hit noise with first-stage F >= MIN_F (16.38,
the Stock-Yogo value for one instrument; stricter than the usual rule of thumb of 10). Otherwise the report
says "the instruction did not move this feature" and gives no instrument estimate from it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats as st

from causal import calib, iv, rules
from causal import stats as cs
from causal.core import PRIMARY_OUTCOME, REPORT_ONLY, UNKNOWN, CausalError, Hits, fitted_label
from causal.plan import INSTRUCTIONS, fix_changes

MIN_SHIFT_SD = 0.25  # the spec's line: under a quarter of the within-block spread, the instruction did nothing
MIN_F = 16.38  # Stock and Yogo (2005): one instrument, one feature, at most 10% size distortion
ALSO_Z = 2.5  # another feature "also moved" when its shift is this many hit-noise standard errors from zero
DRAWS = 2000
DEALS = 1999  # re-deals of the observed shifts in the refitted permutation test (smallest p: 1 in 2,000)
PLANNED_INSTANCES = 16  # the pre-registered court test: eight instructed blocks in each of two data sessions
MIN_VERDICT_INSTANCES = 12  # fewer scored instructed blocks than this: no verdict (validate --real says NOT RUN)
NOT_MOVED = "the instruction did not move this feature"


def _f(x: Any) -> float | None:
    """A plain float for JSON, None for NaN or infinity."""
    v = float(x)
    return v if np.isfinite(v) else None


def block_table(hits: Hits, draws: int = DRAWS, seed: int = 0) -> dict[str, Any]:
    """Block means and shifts of every column (features then outcomes), with both readings' intervals."""
    V = np.column_stack([hits.X, hits.Y])
    cols = hits.features + hits.outcomes
    B = hits.n_blocks
    means, counts = cs.block_means(V, hits.block, B)
    variances = cs.block_vars(V, hits.block, B)
    normal = hits.normal_blocks()
    C = cs.shift_contrasts(hits.times, counts, normal, drift=True)
    safe = np.where(np.isfinite(means), means, 0.0)
    shift = C @ safe
    se = cs.hit_noise_se(C, variances, counts)
    rng = np.random.default_rng(seed)
    boot = cs.bootstrap_block_means(V, hits.block, B, draws, rng)
    boot = np.where(np.isfinite(boot), boot, 0.0)
    low, high = cs.percentile_interval(np.einsum("ab,dbv->dav", C, boot))
    sd = cs.within_sd(V, hits.block, B)
    return {"columns": cols, "means": means, "counts": counts, "variances": variances, "C": C, "shift": shift,
            "se": se, "low": low, "high": high, "within_sd": sd, "normal": normal,
            "noise": cs.block_noise_reading(safe, counts, hits.times, normal),
            "drift": cs.drift(safe, variances, counts, hits.times, normal)}


def gate(shift: float, se: float, sd: float) -> tuple[bool, str]:
    """(strong enough to use as an instrument?, why not)."""
    d = abs(shift) / sd if sd > 0 else 0.0
    F = (shift / se) ** 2 if se > 0 else 0.0
    if d < MIN_SHIFT_SD:
        return False, (f"{NOT_MOVED}: it moved by {d:.2f} of the feature's spread inside blocks, under the "
                       f"{MIN_SHIFT_SD:g} line")
    if F < MIN_F:
        return False, (f"{NOT_MOVED} clearly: its shift of {d:.2f} spreads has first-stage F {F:.1f}, below "
                       f"{MIN_F:g}, so it cannot be told from hit noise well enough to divide by")
    return True, ""


def first_stage(hits: Hits, table: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Per instructed block: its target feature's shift and verdict, and every other feature that moved."""
    t = table or block_table(hits)
    cols, out = t["columns"], []
    for b in hits.instructed_blocks():
        kind = hits.kinds[b]
        row: dict[str, Any] = {"block": hits.names[b], "instruction": kind, "hits": int(t["counts"][b]),
                               "compound": True}
        if t["counts"][b] < 2:
            row.update(usable=False, verdict="fewer than two usable hits in this block", strong=False, moved=[])
            out.append(row)
            continue
        feats = {}
        for j, f in enumerate(hits.features):
            feats[f] = {"shift": _f(t["shift"][b, j]), "low": _f(t["low"][b, j]), "high": _f(t["high"][b, j]),
                        "se": _f(t["se"][b, j]), "spreads": _f(t["shift"][b, j] / t["within_sd"][j]),
                        "z": _f(t["shift"][b, j] / t["se"][b, j]) if t["se"][b, j] > 0 else None,
                        "low_block_noise": _f(t["noise"].shift[b, j] - t["noise"].half_width[b, j]),
                        "high_block_noise": _f(t["noise"].shift[b, j] + t["noise"].half_width[b, j])}
        row["features"] = feats
        inst = INSTRUCTIONS.get(kind)
        target = inst.target if inst is not None and inst.target in hits.features else None
        moved = [f for f, v in feats.items() if f != target and v["z"] is not None and abs(v["z"]) >= ALSO_Z
                 and abs(v["spreads"]) >= MIN_SHIFT_SD]
        row["also_moved"] = moved
        if target is None:
            row.update(target=None, strong=False, as_meant=None,
                       verdict=("this block's name is in no plan, so it has no stated target" if kind == UNKNOWN else
                                f"its target {inst.target} is not among the features"))
        else:
            j = cols.index(target)
            strong, why = gate(t["shift"][b, j], t["se"][b, j], t["within_sd"][j])
            as_meant = bool(np.sign(t["shift"][b, j]) == inst.sign)
            F = (t["shift"][b, j] / t["se"][b, j]) ** 2 if t["se"][b, j] > 0 else 0.0
            if strong and as_meant:
                verdict = f"moved {target} as meant, by {feats[target]['spreads']:+.2f} spreads (F {F:.0f})"
            elif strong:
                verdict = f"moved {target} the WRONG way, by {feats[target]['spreads']:+.2f} spreads (F {F:.0f})"
            else:
                verdict = why
            row.update(target=target, sign=inst.sign, strong=strong, as_meant=as_meant, first_stage_F=_f(F),
                       verdict=verdict)
        if moved:
            row["verdict"] += "; also moved " + ", ".join(f"{f} ({feats[f]['spreads']:+.2f} spreads)" for f in moved)
        out.append(row)
    return out


def drift_table(hits: Hits, table: dict[str, Any] | None = None) -> dict[str, Any]:
    t = table or block_table(hits)
    d, nr = t["drift"], t["noise"]
    out: dict[str, Any] = {"available": d.available, "normal_blocks": d.normal_blocks,
                           "block_noise_dof": nr.dof if nr.available else 0,
                           "limit": ("Two normal blocks give one gap per number. That gap is drift, or block-to-block "
                                     "noise, or both, and nothing in one session can say which. Reading A treats it as "
                                     "a straight-line drift and takes it out of every shift. Reading B treats it as "
                                     "block noise: an honest 80% interval for one block's shift is then about 2.7 gaps "
                                     "either side, a width that is itself random with one degree of freedom (two "
                                     "normal blocks that happen to agree make it narrower than hit noise alone)."),
                           "columns": {}}
    if not d.available:
        out["why"] = d.why
        return out
    for j, c in enumerate(t["columns"]):
        out["columns"][c] = {"change": _f(d.change[j]), "se_hit_noise": _f(d.se_hit[j]), "z": _f(d.z[j]),
                             "p_hit_noise_only": _f(d.p[j]), "spreads": _f(d.change[j] / t["within_sd"][j])}
    return out


def slopes(hits: Hits, outcome: str, draws: int = DRAWS, seed: int = 0) -> dict[str, Any]:
    """Within and between slopes of one outcome on every feature, each with the other features held fixed."""
    B = hits.n_blocks
    y = hits.y(outcome)
    fit = cs.within_fit(hits.X, y, hits.block, B)
    boot = cs.within_bootstrap(fit, draws, np.random.default_rng(seed))
    w_low, w_high = cs.percentile_interval(boot)
    w_se = boot.std(axis=0, ddof=1)
    mx, counts = cs.block_means(hits.X, hits.block, B)
    my, _ = cs.block_means(y, hits.block, B)
    known = np.array([hits.noise_sd.get(f, 0.0) for f in hits.features])
    corrected = None
    if (known > 0).any():
        corrected = cs.noise_corrected(fit, hits.n, int((counts > 0).sum()), known)
    sd = cs.within_sd(hits.X, hits.block, B)
    rows = {}
    for j, f in enumerate(hits.features):
        others = np.delete(np.arange(len(hits.features)), j)
        partial = my[:, 0] - mx[:, others] @ fit.coef[others]
        row: dict[str, Any] = {"within": _f(fit.coef[j]), "within_low": _f(w_low[j]), "within_high": _f(w_high[j]),
                               "within_share_of_variance": _f(cs.variance_share_within(hits.X[:, j], hits.block, B))}
        try:
            bt = cs.between_fit(mx[:, j], partial, counts)
            diff = cs.slope_difference(bt, float(fit.coef[j]), float(w_se[j]))
            row.update(between=_f(bt.slope), between_low=_f(bt.low), between_high=_f(bt.high), between_dof=bt.dof,
                       **{k: _f(v) if k != "dof" else v for k, v in diff.items()})
            ratio = fit.coef[j] / bt.slope if bt.slope else np.nan
            row["noise_sd_that_would_explain_the_gap"] = _f(sd[j] * np.sqrt(1.0 - ratio)) if 0.0 < ratio < 1.0 else None
        except CausalError as exc:
            row.update(between=None, why_no_between=str(exc))
        if corrected is not None and known[j] > 0:
            row.update(noise_sd=_f(known[j]), within_noise_corrected=_f(corrected[j]),
                       reliability=_f(1.0 - known[j] ** 2 / sd[j] ** 2))
        rows[f] = row
    return {"outcome": outcome, "hits": hits.n, "blocks": int((counts > 0).sum()), "features": rows,
            "noise_known_for": [f for f, k in zip(hits.features, known) if k > 0]}


def instruments(hits: Hits, outcome: str, stage: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Instructions as instruments for the features they target: one system for all targeted features."""
    stage = stage if stage is not None else first_stage(hits)
    by_name = {r["block"]: r for r in stage}
    strong = [b for b in hits.instructed_blocks() if by_name[hits.names[b]].get("strong")]
    weak = {r["block"]: r["verdict"] for r in stage if r.get("target") and not r.get("strong")}
    targets = list(dict.fromkeys(by_name[hits.names[b]]["target"] for b in strong))
    out: dict[str, Any] = {"outcome": outcome, "no_estimate": weak, "features": {}, "available": False,
                           "instrument_blocks": [hits.names[b] for b in strong]}
    not_moved = sorted({r["target"] for r in stage if r.get("target") and not r.get("strong")} - set(targets))
    for f in not_moved:
        out["features"][f] = {"estimate": None, "why": NOT_MOVED + ": no instructed block moved it clearly"}
    if not strong:
        out["why"] = "no instruction moved its target feature clearly, so there is no instrument"
        return out
    normal = hits.normal_blocks()
    keep = np.isin(hits.block, strong + normal)
    y = hits.y(outcome)[keep]
    X = np.column_stack([hits.x(f) for f in targets])[keep]
    blk = hits.block[keep]
    Z = np.column_stack([(blk == b).astype(float) for b in strong])
    W = [np.ones(int(keep.sum()))]
    if len(normal) >= 2 and np.ptp(hits.times[normal]) > 0:
        W.append(hits.times[blk])  # a straight-line drift, pinned down by the normal blocks
    try:
        p = iv.parts(y, X, Z, np.column_stack(W))
        fs = iv.first_stage(p)
        fits = {"2sls": iv.two_sls(p), "liml": iv.liml(p), "jive": iv.jive(p)}
        ols = iv.k_class(p, 0.0, "least squares")
    except CausalError as exc:
        out["why"] = str(exc)
        return out
    sg = iv.sargan(p, fits["2sls"].coef)
    widen = float(np.sqrt(sg["ratio"])) if sg["dof"] > 0 and sg["ratio"] > 1.0 else 1.0
    q = float(st.t.ppf(cs.T_TAIL, sg["dof"])) if sg["dof"] > 0 else float(st.norm.ppf(cs.T_TAIL))
    out.update(available=True, hits=int(keep.sum()), instruments=int(p.q), drift_control=len(W) == 2,
               cragg_donald=_f(fs["cragg_donald"]), liml_k=_f(fits["liml"].k),
               over_identification={"J": _f(sg["J"]), "dof": sg["dof"], "p": _f(sg["p"]), "widen": widen})
    for j, f in enumerate(targets):
        row: dict[str, Any] = {"first_stage_F": _f(fs["F"][j]), "partial_r2": _f(fs["partial_r2"][j]),
                               "least_squares_same_hits": _f(ols.coef[j])}
        for name, fit in fits.items():
            half = q * widen * fit.se[j]
            row[name] = {"estimate": _f(fit.coef[j]), "se_hit_noise": _f(fit.se[j]), "low": _f(fit.coef[j] - half),
                         "high": _f(fit.coef[j] + half)}
        tol = q * widen * fits["liml"].se[j]
        row["estimators_disagree"] = bool(abs(fits["2sls"].coef[j] - fits["liml"].coef[j]) > tol
                                          or abs(fits["jive"].coef[j] - fits["liml"].coef[j]) > tol)
        row["blocks"] = [hits.names[b] for b in strong if by_name[hits.names[b]]["target"] == f]
        out["features"][f] = row
    return out


def effect_p(shift: float, se: float) -> float:
    """Two-sided p that a block's shift is zero under reading A (the gap between the normal blocks is drift):
    hit noise only, normal approximation. It ignores block noise; reading B's p (stats.block_noise_reading)
    does not, and is the one validate's C5 holds to the nominal rate."""
    return float(2.0 * st.norm.sf(abs(shift / se))) if se > 0 else float("nan")


def _interval_sign(low: float | None, high: float | None) -> int:
    """+1 or -1 when the interval lies wholly on one side of zero, else 0."""
    if low is None or high is None:
        return 0
    return 1 if low > 0 else (-1 if high < 0 else 0)


def calibration_rows(hits: Hits, table: dict[str, Any], outcome: str, blocks: tuple[int, ...], predicted: np.ndarray,
                     low: np.ndarray, high: np.ndarray, low_balls: np.ndarray | None = None,
                     high_balls: np.ndarray | None = None) -> list[dict[str, Any]]:
    """One row per instructed block: the predicted shift with its stated range beside the observed shift with
    both readings' intervals."""
    j = table["columns"].index(outcome)
    nr = table["noise"]
    rows = []
    for i, b in enumerate(blocks):
        row = {"block": hits.names[b], "instruction": hits.kinds[b], "predicted": _f(predicted[i]),
               "predicted_low": _f(low[i]), "predicted_high": _f(high[i]), "observed": _f(table["shift"][b, j]),
               "observed_se": _f(table["se"][b, j]),
               "observed_low": _f(table["low"][b, j]), "observed_high": _f(table["high"][b, j]),
               "observed_low_block_noise": _f(nr.shift[b, j] - nr.half_width[b, j]),
               "observed_high_block_noise": _f(nr.shift[b, j] + nr.half_width[b, j]),
               "observed_p_drift_reading": _f(effect_p(table["shift"][b, j], table["se"][b, j])),
               "observed_p_block_noise_reading": _f(nr.p[b, j]),
               "same_sign": bool(np.sign(predicted[i]) == np.sign(table["shift"][b, j]))}
        if low_balls is not None and high_balls is not None:
            row.update(predicted_low_with_ball_noise=_f(low_balls[i]), predicted_high_with_ball_noise=_f(high_balls[i]))
        rows.append(row)
    return rows


def fix_verdicts(hits: Hits, stage: list[dict[str, Any]], calibrations: dict[str, dict[str, list[dict[str, Any]]]],
                 fixes: dict[str, tuple[str, float, str]]) -> list[dict[str, Any]]:
    """Per fix and per model: supported, contradicted or not testable from this session's blocks.

    A fix asks for a change of one feature in one direction. The evidence is the instructed block that moved
    that feature that way (first stage, strong), and what the wall point did in it. The model's prediction for
    that block is the one from calibration (fitted without the block). The outcome judged is the wall
    coordinate whose predicted change is largest against the block's own hit noise. Rules: no such block, a
    predicted range that includes zero, or a predicted change smaller than the block's own 80% half-width, is
    "not testable"; an observed 80% interval (reading A) wholly on the predicted side is "supported";
    wholly on the other side is "contradicted"; an interval that includes zero is "not testable". The row
    also says whether the observed shift stays clear of zero under reading B (block noise)."""
    by_block = {r["block"]: r for r in stage}
    out = []
    for fix, (column, sign, fault) in fixes.items():
        base = {"fix": fix, "feature": column, "direction": "up" if sign > 0 else "down", "names_fault": fault}
        blocks = [r["block"] for r in stage if r.get("target") == column and r.get("strong")
                  and np.sign(r["features"][column]["shift"]) == sign]
        if column not in hits.features:
            out.append({**base, "blocks": [], "verdicts": {m: f"not testable: {column} is not in the data"
                                                          for m in calibrations}})
            continue
        if not blocks:
            out.append({**base, "blocks": [], "verdicts": {
                m: f"not testable from this session's blocks: no instruction moved {column} "
                   f"{base['direction']} clearly" for m in calibrations}})
            continue
        row = {**base, "blocks": blocks, "also_moved": {b: by_block[b].get("also_moved", []) for b in blocks},
               "verdicts": {}, "evidence": {}}
        for model, per_outcome in calibrations.items():
            best = None
            for outcome, rows in per_outcome.items():
                for r in rows:
                    if r["block"] in blocks and r["predicted"] is not None and r["observed_se"]:
                        clear = abs(r["predicted"]) / r["observed_se"]  # how visible the predicted change would be
                        if best is None or clear > best[0]:
                            best = (clear, outcome, r)
            if best is None:
                row["verdicts"][model] = "not testable: the model gave no prediction for this block"
                continue
            _, outcome, r = best
            want = _interval_sign(r["predicted_low"], r["predicted_high"])
            if abs(r["predicted"]) <= (r["observed_high"] - r["observed_low"]) / 2.0:
                want = 0  # smaller than the block's own 80% half-width: one block could not show it
            seen = _interval_sign(r["observed_low"], r["observed_high"])
            robust = _interval_sign(r["observed_low_block_noise"], r["observed_high_block_noise"])
            row["evidence"][model] = {"outcome": outcome, "block": r["block"], "predicted": r["predicted"],
                                      "predicted_low": r["predicted_low"], "predicted_high": r["predicted_high"],
                                      "observed": r["observed"], "observed_low": r["observed_low"],
                                      "observed_high": r["observed_high"],
                                      "clear_of_zero_under_block_noise": bool(robust != 0)}
            if want == 0:
                v = (f"not testable: the predicted change in {outcome} is not clear of zero, or is too small for "
                     f"one block of hits to show")
            elif seen == 0:
                v = (f"not testable from this session's blocks: {outcome} did not move clearly in block "
                     f"{r['block']} (its 80% interval includes zero)")
            elif seen == want:
                v = (f"supported: {outcome} moved the way the model predicts in block {r['block']}"
                     + ("" if robust == seen else " (only if the gap between the normal blocks is drift, not "
                                                  "block noise)"))
            else:
                v = (f"contradicted: {outcome} moved the opposite way to the model's prediction in block "
                     f"{r['block']}" + ("" if robust == seen else " (only if the gap between the normal blocks "
                                                                    "is drift, not block noise)"))
            row["verdicts"][model] = v
        out.append(row)
    return out


def analyse(hits: Hits, table: Any = None, rows: list[dict[str, Any]] | None = None, *, deals: int = DEALS,
            draws: int = DRAWS, seed: int = 0) -> dict[str, Any]:
    """The six parts for one session. `table` and `rows` (the hit table and its usable rows, io.from_table) are
    needed only for RULES, which flies the ball from each hit's own launch."""
    calib.require_blocks(hits)
    tb = block_table(hits, draws, seed)
    stage = first_stage(hits, tb)
    counts = tb["counts"]
    out: dict[str, Any] = {
        "session": hits.session, "label": hits.label, "report_only": REPORT_ONLY, "hits": hits.n,
        "labels": {"observed": hits.label, "fitted": fitted_label(hits.label),
                   "predicted": "MOCK" if hits.label == "MOCK" else "PREDICTED"},
        "blocks": [{"name": n, "kind": k, "hits": int(c), "time": _f(t)}
                   for n, k, c, t in zip(hits.names, hits.kinds, counts, hits.times)],
        "first_stage": stage, "drift": drift_table(hits, tb), "slopes": {}, "instruments": {},
    }
    for o in hits.outcomes:
        try:
            out["slopes"][o] = slopes(hits, o, draws, seed)
        except CausalError as exc:
            out["slopes"][o] = {"outcome": o, "features": {}, "why": str(exc)}
        out["instruments"][o] = instruments(hits, o, stage)
    model_cal, rules_cal, arrays = {}, {}, {}
    zeros = None
    for o in hits.outcomes:
        ms = calib.model_shifts(hits, o, ranges=True, deals=deals, seed=seed)
        zeros = np.zeros(len(ms.blocks), dtype=int)
        model_cal[o] = {
            "blocks": calibration_rows(hits, tb, o, ms.blocks, ms.predicted, ms.low, ms.high, ms.low_balls,
                                       ms.high_balls),
            "summary": calib.summarise(ms.predicted, ms.observed, zeros, ms.low, ms.high, ms.low_balls, ms.high_balls,
                                       seed, pred_deals=ms.predicted_deals, obs_deals=ms.observed_deals),
            "skipped": list(ms.skipped), "gp_fit_at_grid_edge": list(ms.grid_edge)}
        arrays[o] = ms
    rs = None
    if table is not None and rows is not None:
        rs = rules.rules_shifts(table, rows, hits, tb["shift"][:, :len(hits.features)])
    if rs is None or not rs.available:
        rules_cal = {"available": False, "why": "RULES needs the hit table's rows (each hit's own launch); a "
                     "simulated session has none" if rs is None else rs.why}
    else:
        rules_cal = {"available": True, "hits_flown": rs.hits_flown, "features": list(rs.columns), "outcomes": {}}
        for o in rules.OUTCOMES:
            if o not in hits.outcomes:
                continue
            j = tb["columns"].index(o)
            obs = tb["shift"][list(rs.blocks), j]
            rules_cal["outcomes"][o] = {
                "blocks": calibration_rows(hits, tb, o, rs.blocks, rs.predicted[o], rs.low[o], rs.high[o]),
                "summary": calib.summarise(rs.predicted[o], obs, np.zeros(len(rs.blocks), dtype=int), rs.low[o],
                                           rs.high[o], seed=seed, fitted=False)}
    out["calibration"] = {"model": model_cal, "rules": rules_cal}
    cals = {"model": {o: model_cal[o]["blocks"] for o in rules.OUTCOMES if o in model_cal}}
    if rules_cal.get("available"):
        cals["rules"] = {o: v["blocks"] for o, v in rules_cal["outcomes"].items()}
    out["fixes"] = fix_verdicts(hits, stage, cals, fix_changes())
    out["_arrays"] = {"model": arrays, "rules": rs, "table": tb}
    return out


def pool(results: list[dict[str, Any]], seed: int = 0) -> dict[str, Any]:
    """The calibration across every session given (each with its own intercept), and the pre-registered test."""
    out: dict[str, Any] = {"sessions": [r["session"] for r in results], "report_only": REPORT_ONLY, "model": {},
                           "rules": {}}
    labels = sorted({r["label"] for r in results})
    out["label"] = labels[0] if len(labels) == 1 else " + ".join(labels)
    out["fitted_label"] = fitted_label(out["label"])  # the pooled slopes are fitted, not measured
    cat = np.concatenate
    for o in results[0]["_arrays"]["model"]:
        ms = [r["_arrays"]["model"][o] for r in results if o in r["_arrays"]["model"]]
        groups = cat([np.full(len(m.blocks), i) for i, m in enumerate(ms)])
        deals = min(len(m.predicted_deals) for m in ms)
        out["model"][o] = calib.summarise(
            cat([m.predicted for m in ms]), cat([m.observed for m in ms]), groups, cat([m.low for m in ms]),
            cat([m.high for m in ms]), cat([m.low_balls for m in ms]), cat([m.high_balls for m in ms]), seed,
            pred_deals=cat([m.predicted_deals[:deals] for m in ms], axis=1),
            obs_deals=cat([m.observed_deals[:deals] for m in ms], axis=1))
    with_rules = [r for r in results if r["_arrays"]["rules"] is not None and r["_arrays"]["rules"].available]
    for o in rules.OUTCOMES if len(with_rules) == len(results) else ():
        rs = [r["_arrays"]["rules"] for r in with_rules]
        obs = cat([r["_arrays"]["table"]["shift"][list(x.blocks), r["_arrays"]["table"]["columns"].index(o)]
                   for r, x in zip(with_rules, rs)])
        groups = cat([np.full(len(x.blocks), i) for i, x in enumerate(rs)])
        out["rules"][o] = calib.summarise(cat([x.predicted[o] for x in rs]), obs, groups, cat([x.low[o] for x in rs]),
                                          cat([x.high[o] for x in rs]), seed=seed, fitted=False)
    main = out["model"].get(PRIMARY_OUTCOME, {"available": False, "why": f"{PRIMARY_OUTCOME} is not an outcome"})
    out["pre_registered"] = {
        "outcome": PRIMARY_OUTCOME, "instances": main.get("blocks"), "planned_instances": PLANNED_INSTANCES,
        "counts_as_the_registered_test": bool(out["label"] == "MEASURED"
                                              and (main.get("blocks") or 0) >= MIN_VERDICT_INSTANCES),
        "hypothesis": ("the slope of observed against model-predicted block-mean shift in wall height is above 0 "
                       "(one-sided refitted permutation p below 0.05); its 80% interval is reported against 1"),
        "not_supported_if": "the slope's whole 80% interval lies below 0.5",
        "result": main, "verdict": calib.verdict(main) if main.get("available") else main.get("why", "no verdict"),
    }
    fixes: dict[str, dict[str, list[str]]] = {}
    for r in results:
        for f in r["fixes"]:
            for model, v in f["verdicts"].items():
                fixes.setdefault(f["fix"], {}).setdefault(model, []).append(v.split(":")[0].split(" from")[0])
    out["fixes"] = {fix: {m: _combine(v) for m, v in per.items()} for fix, per in fixes.items()}
    return out


def _combine(verdicts: list[str]) -> str:
    """One word for a fix over several sessions: supported or contradicted only when no session says the other."""
    has_s, has_c = "supported" in verdicts, "contradicted" in verdicts
    if has_s and has_c:
        return "not testable (the sessions disagree)"
    return "supported" if has_s else ("contradicted" if has_c else "not testable")


__all__ = ["ALSO_Z", "DEALS", "DRAWS", "MIN_F", "MIN_SHIFT_SD", "MIN_VERDICT_INSTANCES", "NOT_MOVED",
           "PLANNED_INSTANCES", "analyse", "block_table", "calibration_rows", "drift_table", "effect_p",
           "first_stage", "fix_verdicts", "gate", "instruments", "pool", "slopes"]
