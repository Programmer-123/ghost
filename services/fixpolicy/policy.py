"""How Ghost picks a fix: candidates, the shot-count gate, the player's level and the one decision. Owner: aryan.

Input: drives as (stratum, row, score), score higher is better (data.scored); a stratum is one block of one
session. Each stratum's drives are split by its own median score into a better half and a worse half (the middle
drive of an odd count is left out), so a session or an instructed block that went well overall cannot fake a
difference: only shot-to-shot variation inside a block counts. Each measure is centred on its stratum's mean (a
"level" measure) or turned into the drive's distance from its stratum's median (a "spread" measure) before the
halves are compared, so drift between sessions and blocks does not count either.

Candidates (rules.py says which measure is which):

- Shared rule: allowed only when the rule is clearly broken (rules.py thresholds, ASSUMED), the better half
  differs from the worse half in the rule's own direction, the difference is significant (Welch t-test,
  p <= 0.05 / m over the m measures compared), and the shot-count gate passes.
- Style: allowed only when the player's own better half already does it differently from the worse half
  (significant, gate passed), and the proposed change points from their typical drive towards their own better
  half. No population or pro value is read anywhere.
- Rank: the PREDICTED outcome gain, the slope of the score on the measure across the player's own drives times
  the change to their better half's mean. Correlational, not a tested change: the next session tests it.

Level (stated by the player, then checked): the data say "advanced" when the contact spread is tight (within-
session sd of hand_vs_front_foot_m and of contact_height_m both <= ADV_SPREAD_M) AND no compared measure's |d| is
clearly bigger than ADV_MAX_D (the near end of its 95% interval, |d| - 1.96 SE, is at most ADV_MAX_D), on at least
ADV_MIN_DRIVES drives. All three numbers are ASSUMED. Recreational and club players get
one fix, a shared rule first. Advanced players get no automatic technical fix: experiment mode, and tactics (not
built).
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any

import numpy as np

from fixpolicy import rules, stats
from fixpolicy.rules import LEVEL, SHARED, SPREAD, STYLE, Measure

SCHEMA = "ghost-fixpolicy-v1"
MIN_PER_GROUP = 8  # values in each half before a measure is compared at all
ALPHA = 0.05  # before the Bonferroni split over the measures compared
LEVELS = ("recreational", "club", "advanced")
DEFAULT_LEVEL = "club"  # ASSUMED when the player states none and the data cannot say
ADV_SPREAD_M = 0.05  # ASSUMED: a tight contact spread, within-block sd
ADV_MAX_D = 0.30  # ASSUMED: no best-against-worst body difference clearly bigger than this
ADV_MIN_DRIVES = 60  # ASSUMED: drives before the data may call a player advanced

ALLOWED = "allowed"
NOT_ENOUGH = "not enough shots yet"
NO_CLEAR = "no clear difference"
NOT_BROKEN = "rule not broken"
WRONG_WAY = "the misses track it the other way from the rule"
NO_DATA = "not enough drives with this measure to compare"


def halves(drives: list[tuple[str, dict[str, Any], float]]) -> tuple[set[int], set[int]]:
    """Indices of the better and the worse half, split within each stratum (one block of one session)."""
    by_s: dict[str, list[int]] = defaultdict(list)
    for i, (s, _, _) in enumerate(drives):
        by_s[s].append(i)
    better, worse = set(), set()
    for idx in by_s.values():
        order = sorted(idx, key=lambda i: drives[i][2])
        h = len(order) // 2
        worse.update(order[:h])
        better.update(order[len(order) - h:])
    return better, worse


def values(m: Measure, drives: list[tuple[str, dict[str, Any], float]]) -> dict[int, tuple[float, float]]:
    """{drive index: (raw value, centred or spread value)} for drives that have the column."""
    raw: dict[int, float] = {}
    for i, (_, r, _) in enumerate(drives):
        v = r.get(m.column)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            raw[i] = float(v)
    by_s: dict[str, list[float]] = defaultdict(list)
    for i, v in raw.items():
        by_s[drives[i][0]].append(v)
    centre = {s: (statistics.median(vs) if m.form == SPREAD else statistics.fmean(vs)) for s, vs in by_s.items()}
    out = {}
    for i, v in raw.items():
        c = centre[drives[i][0]]
        out[i] = (v, abs(v - c) if m.form == SPREAD else v - c)
    return out


def _within_sd(vals: dict[int, tuple[float, float]], drives: list, column_form: str) -> float | None:
    """Pooled within-block sd of the raw column (block means removed)."""
    by_s: dict[str, list[float]] = defaultdict(list)
    for i, (v, _) in vals.items():
        by_s[drives[i][0]].append(v)
    means = {s: statistics.fmean(vs) for s, vs in by_s.items()}
    dev = [v - means[s] for s, vs in by_s.items() for v in vs]
    dof = len(dev) - len(by_s)
    if dof < 2:
        return None
    return math.sqrt(sum(x * x for x in dev) / dof)


def broken(m: Measure, vals: dict[int, tuple[float, float]], drives: list) -> tuple[bool | None, float | None]:
    """(clearly broken?, the statistic) for a shared rule: the median or the within-block sd of the column."""
    if not vals:
        return None, None
    if m.broken_stat == "median":
        stat = statistics.median(v for v, _ in vals.values())
    else:
        stat = _within_sd(vals, drives, m.form)
        if stat is None:
            return None, None
    assert m.threshold is not None
    return (stat < m.threshold if m.broken_if == "below" else stat > m.threshold), stat


def _gain(vals: dict[int, tuple[float, float]], drives: list, better: set[int]) -> tuple[float, float]:
    """(PREDICTED score gain, the change in the measure's compared form): slope times the move to the better half."""
    idx = list(vals)
    x = np.array([vals[i][1] for i in idx])
    y = np.array([drives[i][2] for i in idx])
    by_s: dict[str, list[int]] = defaultdict(list)
    for k, i in enumerate(idx):
        by_s[drives[i][0]].append(k)
    yc = y.copy()
    xc = x.copy()
    for ks in by_s.values():  # remove each block's mean, as the halves are split within blocks
        yc[ks] -= y[ks].mean()
        xc[ks] -= x[ks].mean()
    sxx = float((xc * xc).sum())
    slope = float((xc * yc).sum() / sxx) if sxx > 0 else 0.0
    bx = [xc[k] for k, i in enumerate(idx) if i in better]
    size = float(np.mean(bx)) if bx else 0.0
    return slope * size, size


def evaluate(drives: list[tuple[str, dict[str, Any], float]]) -> list[dict[str, Any]]:
    """Every measure in rules.TABLE, compared between the better and the worse half, with its status."""
    better, worse = halves(drives)
    out = []
    for m in rules.TABLE:
        vals = values(m, drives)
        b = [vals[i][1] for i in vals if i in better]
        w = [vals[i][1] for i in vals if i in worse]
        c: dict[str, Any] = {"key": m.key, "kind": m.kind, "column": m.column, "form": m.form, "n": len(vals),
                             "reason": m.reason}
        if m.kind == SHARED:
            is_broken, stat = broken(m, vals, drives)
            c.update(broken=is_broken, broken_stat=m.broken_stat, broken_value=stat, threshold=m.threshold,
                     broken_if=m.broken_if, unit=m.unit)
        if min(len(b), len(w)) < MIN_PER_GROUP:
            c.update(compared=False, status=NO_DATA)
            out.append(c)
            continue
        c.update(compared=True, **stats.compare(b, w))
        gain, size = _gain(vals, drives, better)
        c.update(pred_gain=gain, change=size, up=(c["d"] or 0) > 0,
                 better_median_raw=statistics.median(vals[i][0] for i in vals if i in better),
                 all_median_raw=statistics.median(v for v, _ in vals.values()),
                 own_p10=float(np.percentile([v for v, _ in vals.values()], 10)),
                 own_p90=float(np.percentile([v for v, _ in vals.values()], 90)))
        out.append(c)
    m_tested = sum(1 for c in out if c.get("compared") and c.get("ok"))
    for c in out:
        if not c.get("compared"):
            continue
        if not c.get("ok"):
            c["status"] = NO_DATA
            continue
        c["alpha"] = ALPHA / max(1, m_tested)
        c["significant"] = c["p"] <= c["alpha"]
        m = rules.BY_KEY[c["key"]]
        if m.kind == SHARED and c.get("broken") is False:
            c["status"] = NOT_BROKEN
        elif m.kind == SHARED and (c["d"] > 0) != (m.rule_better == "higher"):
            c["status"] = WRONG_WAY if c["significant"] else NO_CLEAR
        elif not c["enough"]:
            c["status"] = NOT_ENOUGH
        elif not c["significant"]:
            c["status"] = NO_CLEAR
        elif m.kind == SHARED and c.get("broken") is None:
            c["status"] = NOT_BROKEN
        else:
            c["status"] = ALLOWED
        c["words"] = rules.words(m, bool(c["up"]))
    return out


def level_check(drives: list, cands: list[dict[str, Any]]) -> dict[str, Any]:
    """The data's view of the level (True advanced, False not, None cannot say) with every number it used."""
    out: dict[str, Any] = {"rule": f"advanced when within-block sd of hand_vs_front_foot_m and contact_height_m "
                                   f"are both <= {ADV_SPREAD_M} m AND no compared |d| is clearly above {ADV_MAX_D} "
                                   f"(|d| - 1.96 SE <= {ADV_MAX_D}), on at "
                                   f"least {ADV_MIN_DRIVES} drives (all ASSUMED)",
                           "spread_max_m": ADV_SPREAD_M, "max_d": ADV_MAX_D, "min_drives": ADV_MIN_DRIVES}
    sds = {}
    for col in ("hand_vs_front_foot_m", "contact_height_m"):
        m = rules.Measure("x", STYLE, col, LEVEL, "", "", "")
        sds[col] = _within_sd(values(m, drives), drives, LEVEL)
    out["spread_sd_m"] = sds
    ok = [c for c in cands if c.get("compared") and c.get("ok")]
    ds = [abs(c["d"]) for c in ok]
    near = [abs(c["d"]) - 1.96 * stats.d_se(c["d"], c["n_better"], c["n_worse"]) for c in ok]
    out["max_abs_d"] = max(ds) if ds else None
    out["max_near_end_d"] = max(near) if near else None
    out["n_drives"] = len(drives)
    if len(drives) < ADV_MIN_DRIVES or any(v is None for v in sds.values()) or len(ds) < 3:
        out["advanced"] = None
        out["why"] = (f"{len(drives)} drives, {len(ds)} measures compared: the check needs {ADV_MIN_DRIVES} drives, "
                      "both contact columns and at least 3 measures")
        return out
    tight = all(v <= ADV_SPREAD_M for v in sds.values())
    small = max(near) <= ADV_MAX_D
    out.update(advanced=tight and small, tight=tight, small=small)
    return out


def treated_level(stated: str | None, check: dict[str, Any]) -> tuple[str, str]:
    adv = check.get("advanced")
    if adv is None:
        lvl = stated or DEFAULT_LEVEL
        return lvl, ("as you stated" if stated else "ASSUMED: no level stated") + \
            f"; the data could not check it: {check.get('why')}"
    if adv:
        return "advanced", ("as you stated, and " if stated == "advanced" else "") + \
            "the data agree: a tight contact and no big difference between your better and worse drives"
    if stated == "advanced":
        return "club", ("you said advanced, but the data show a loose contact or a clear difference between your "
                        "better and worse drives, so this session is treated as club")
    return (stated or DEFAULT_LEVEL), ("as you stated; the data do not say advanced" if stated else
                                       "ASSUMED: no level stated; the data do not say advanced")


def decide(cands: list[dict[str, Any]], level: str) -> dict[str, Any]:
    allowed = sorted((c for c in cands if c.get("status") == ALLOWED), key=lambda c: -c["pred_gain"])
    shared_ok = [c for c in allowed if c["kind"] == SHARED]
    style_ok = [c for c in allowed if c["kind"] == STYLE]
    if level == "advanced":
        return {"kind": "advanced", "fix": None, "allowed": [c["key"] for c in allowed],
                "why": "advanced: no automatic technical fix. Run experiment mode (python -m fixpolicy experiment) "
                       "to test a tweak from your own variation; tactics are not built yet"}
    if allowed:
        pick = (shared_ok or style_ok)[0]
        return {"kind": "fix", "fix": pick["key"], "fix_kind": pick["kind"], "allowed": [c["key"] for c in allowed],
                "why": "a shared rule first" if pick["kind"] == SHARED else "no shared rule is allowed; your own "
                       "best drives' style is"}
    waiting = [c for c in cands if c.get("status") == NOT_ENOUGH]
    closest = min(waiting, key=lambda c: c["drives_needed"]) if waiting else None
    return {"kind": "none", "fix": None, "allowed": [], "closest": None if closest is None else closest["key"],
            "why": "nothing passes the gate, so nothing is advised"}


def pick(drives: list[tuple[str, dict[str, Any], float]], stated: str | None = None) -> dict[str, Any]:
    if stated is not None and stated not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    cands = evaluate(drives)
    check = level_check(drives, cands)
    level, why = treated_level(stated, check)
    return {"candidates": cands, "level": {"stated": stated, "data_check": check, "treated": level, "why": why},
            "decision": decide(cands, level), "n_drives": len(drives),
            "gate": {"formula": "shots per group = ceil(15.7 / d^2); drives = 2 x that",
                     "k": stats.GATE_K, "alpha": stats.GATE_ALPHA, "power": stats.GATE_POWER}}


__all__ = ["ADV_MAX_D", "ADV_MIN_DRIVES", "ADV_SPREAD_M", "ALLOWED", "LEVELS", "MIN_PER_GROUP", "NOT_ENOUGH",
           "SCHEMA", "decide", "evaluate", "halves", "level_check", "pick", "treated_level", "values"]
