"""Where do skilled players differ from less skilled ones? Per subject, never per clip.

    python -m strokebank.analysis skill [--low beginner --high expert] [--out DIR]

For each stroke and feature: one mean per person (repeats averaged), then the skilled
group minus the less skilled group as Hedges' g, a bootstrap 95% interval over people,
and a permutation p-value over people, with Benjamini-Hochberg control across every
test run. Also each person's repeatability (spread across their own repeats).

A "tweak candidate" is a feature where the groups differ clearly (|g| >= 0.5, interval
clear of zero, BH q < 0.10) in at least two strokes of a family, all the same direction.
This says what separates the groups. It does NOT prove that moving a beginner toward
the expert value improves their result: that needs a cued, measured test.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from strokebank.features import FEATURES, RULER
from strokebank.rows import REPO, read_rows

DOCS = REPO / "docs" / "strokebank"
MIN_PER_GROUP = 6
G_BAR, Q_BAR = 0.5, 0.10


def hedges_g(hi: np.ndarray, lo: np.ndarray) -> float:
    n1, n2 = len(hi), len(lo)
    if n1 < 2 or n2 < 2:
        return float("nan")
    s = math.sqrt(((n1 - 1) * hi.var(ddof=1) + (n2 - 1) * lo.var(ddof=1)) / (n1 + n2 - 2))
    if s == 0:
        return float("nan")
    j = 1 - 3 / (4 * (n1 + n2) - 9)
    return float(j * (hi.mean() - lo.mean()) / s)


def boot_ci(hi: np.ndarray, lo: np.ndarray, rng: np.random.Generator, n: int = 2000) -> tuple[float, float]:
    gs = []
    for _ in range(n):
        g = hedges_g(rng.choice(hi, len(hi)), rng.choice(lo, len(lo)))
        if math.isfinite(g):
            gs.append(g)
    if len(gs) < n // 2:
        return float("nan"), float("nan")
    return float(np.percentile(gs, 2.5)), float(np.percentile(gs, 97.5))


def perm_p(hi: np.ndarray, lo: np.ndarray, rng: np.random.Generator, n: int = 4000) -> float:
    obs = abs(hi.mean() - lo.mean())
    allv = np.concatenate([hi, lo])
    k = len(hi)
    hits = 0
    for _ in range(n):
        rng.shuffle(allv)
        hits += abs(allv[:k].mean() - allv[k:].mean()) >= obs - 1e-12
    return (hits + 1) / (n + 1)


def bh(ps: list[float]) -> list[float]:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    q = [0.0] * m
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        prev = min(prev, ps[i] * m / rank)
        q[i] = prev
    return q


def per_subject(rows: list[dict]) -> dict:
    """(sport, family, stroke) -> skill -> subject -> feature -> list of values."""
    out: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for r in rows:
        if not r["quality"].get("usable"):
            continue
        key = (r["sport"], r["family"], r["stroke"])
        for f, v in r["features"].items():
            if v is not None:
                out[key][r["skill"]][r["subject"]][f].append(float(v))
    return out


def same_ruler(rows: list[dict]) -> list[dict]:
    """Only rows measured with Ghost's own phone-pose features (not lab motion capture)."""
    return [r for r in rows if r["quality"].get("ruler") == RULER]


def skill_compare(rows: list[dict], low: str, high: str, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    data = per_subject(rows)
    tests = []
    for key in sorted(data):
        groups = data[key]
        for f in FEATURES:
            lo = np.array([np.mean(v[f]) for v in groups.get(low, {}).values() if v.get(f)])
            hi = np.array([np.mean(v[f]) for v in groups.get(high, {}).values() if v.get(f)])
            if len(lo) < MIN_PER_GROUP or len(hi) < MIN_PER_GROUP:
                continue
            g = hedges_g(hi, lo)
            if not math.isfinite(g):
                continue
            ci = boot_ci(hi, lo, rng)
            tests.append({
                "sport": key[0], "family": key[1], "stroke": key[2], "feature": f,
                "n_low": int(len(lo)), "n_high": int(len(hi)),
                "mean_low": float(lo.mean()), "mean_high": float(hi.mean()),
                "g": g, "ci": list(ci), "p": perm_p(hi, lo, rng),
            })
    for t, q in zip(tests, bh([t["p"] for t in tests])):
        t["q"] = q
        t["clear"] = bool(abs(t["g"]) >= G_BAR and t["q"] < Q_BAR
                          and math.isfinite(t["ci"][0]) and (t["ci"][0] > 0 or t["ci"][1] < 0))

    by: dict = defaultdict(list)
    for t in tests:
        by[(t["sport"], t["family"], t["feature"])].append(t)
    candidates = []
    for (sport, family, f), ts in sorted(by.items()):
        clear = [t for t in ts if t["clear"]]
        signs = {np.sign(t["g"]) for t in clear}
        if len(clear) >= 2 and len(signs) == 1:
            candidates.append({
                "sport": sport, "family": family, "feature": f,
                "direction": f"{high} higher" if signs.pop() > 0 else f"{high} lower",
                "strokes_clear": sorted(t["stroke"] for t in clear),
                "strokes_tested": len(ts),
                "median_g": float(np.median([t["g"] for t in clear])),
            })
    candidates.sort(key=lambda c: -abs(c["median_g"]))
    return {"low": low, "high": high, "tests": tests, "candidates": candidates,
            "repeatability": repeatability(data, low, high),
            "rules": {"g_bar": G_BAR, "q_bar": Q_BAR, "min_per_group": MIN_PER_GROUP,
                      "unit": "one mean per person"}}


def repeatability(data: dict, low: str, high: str) -> list[dict]:
    """Median within-person spread (SD over their own repeats) of peak wrist speed per group."""
    out = []
    for key in sorted(data):
        row = {"sport": key[0], "stroke": key[2]}
        for grp in (low, high):
            sds = [np.std(v["wrist_speed_peak"], ddof=1) / np.mean(v["wrist_speed_peak"])
                   for v in data[key].get(grp, {}).values() if len(v.get("wrist_speed_peak", [])) >= 2]
            row[f"{grp}_cv_median"] = float(np.median(sds)) if sds else None
            row[f"{grp}_people"] = len(sds)
        out.append(row)
    return out


def write_report(res: dict, rows: list[dict], out: Path) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    jpath = out / "skill_compare.json"
    jpath.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    used = [r for r in rows if r["quality"].get("usable")]
    srcs = sorted({(r["source"], r["licence"], r["commercial_ok"]) for r in rows})
    L = [f"# Stroke bank: {res['high']} vs {res['low']}",
         "",
         "Written by `python -m strokebank.analysis skill`. Do not edit by hand.",
         "",
         "**RESEARCH USE ONLY.** " + "; ".join(f"{s} ({l}, commercial use {'allowed' if c else 'NOT allowed'})" for s, l, c in srcs),
         "",
         f"Rows: {len(rows)} strokes, {len(used)} usable, "
         f"{len({r['subject'] for r in used})} people. Unit of comparison: one mean per person.",
         "Peak frame = the hitting wrist's peak speed, a contact proxy (no ball in these clips).",
         "",
         "## Tweak candidates",
         "",
         f"Clear in two or more strokes of a family, same direction (|g| >= {G_BAR}, 95% interval clear of 0, BH q < {Q_BAR}).",
         "These separate the groups. They are not yet shown to improve anyone's result.",
         "",
         "| Sport | Family | Feature | Direction | Median g | Strokes clear |",
         "|---|---|---|---|---:|---|"]
    for c in res["candidates"]:
        L.append(f"| {c['sport']} | {c['family']} | {c['feature']} | {c['direction']} | "
                 f"{c['median_g']:+.2f} | {len(c['strokes_clear'])}/{c['strokes_tested']}: {', '.join(c['strokes_clear'])} |")
    if not res["candidates"]:
        L.append("| none | | | | | |")
    L += ["", "## Every clear difference", "",
          f"| Stroke | Feature | {res['low']} | {res['high']} | g [95%] | q |", "|---|---|---:|---:|---|---:|"]
    for t in sorted((t for t in res["tests"] if t["clear"]), key=lambda t: (t["stroke"], -abs(t["g"]))):
        L.append(f"| {t['stroke']} | {t['feature']} | {t['mean_low']:.3g} (n={t['n_low']}) | "
                 f"{t['mean_high']:.3g} (n={t['n_high']}) | {t['g']:+.2f} [{t['ci'][0]:+.2f}, {t['ci'][1]:+.2f}] | {t['q']:.3f} |")
    L += ["", "## Repeatability (peak wrist speed, median spread over own repeats)", "",
          f"| Stroke | {res['low']} CV | {res['high']} CV |", "|---|---:|---:|"]
    for r in res["repeatability"]:
        a, b = r.get(f"{res['low']}_cv_median"), r.get(f"{res['high']}_cv_median")
        L.append(f"| {r['stroke']} | {'' if a is None else f'{a:.3f}'} | {'' if b is None else f'{b:.3f}'} |")
    L += ["", f"{len(res['tests'])} tests in all; the full table is in skill_compare.json.", ""]
    mpath = out / "SKILL_COMPARE.md"
    mpath.write_text("\n".join(L))
    return jpath, mpath


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.analysis")
    ap.add_argument("step", choices=("skill",))
    ap.add_argument("--low", default="beginner")
    ap.add_argument("--high", default="expert")
    ap.add_argument("--rows", type=Path, nargs="*")
    ap.add_argument("--out", type=Path, default=DOCS)
    a = ap.parse_args(argv)
    rows = same_ruler(read_rows(a.rows))
    if not rows:
        print("No rows yet: run a source first (e.g. python -m strokebank.thetis rows --root ...)")
        return 1
    res = skill_compare(rows, a.low, a.high)
    j, m = write_report(res, rows, a.out)
    print(f"{len(res['tests'])} tests, {len(res['candidates'])} tweak candidates -> {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
