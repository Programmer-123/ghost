"""Driveline OpenBiomechanics baseball swings: what goes with bat speed, and by level.

    python -m strokebank.obp --root <openbiomechanics checkout> [--out DIR]

Source: github.com/drivelineresearch/openbiomechanics, baseball_hitting/data (in-repo
CSVs: metadata.csv, poi/poi_metrics.csv, poi/hittrax.csv). Marker motion capture in a
lab, so a different ruler from Ghost's phone pose: these numbers never mix with
MediaPipe features. Data licence CC BY-NC-SA 4.0: research only, commercial_ok = False,
and anything derived and shared must carry the same licence.

Three questions, each answered by code:
1. Level: which swing features differ between high-school and pro (MiLB + independent)
   hitters? One mean per athlete; Hedges' g, bootstrap interval, permutation p, BH q.
2. Across athletes: which features go with a faster bat (Spearman, athlete means)?
3. Within an athlete: on the swings where a hitter's bat was faster than their own
   average, which features were different? This is the "your own best swings" view
   that Ghost's fix picking uses, and the one closest to a coachable tweak.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from strokebank.analysis import DOCS, G_BAR, Q_BAR, bh, boot_ci, hedges_g, perm_p
from strokebank.rows import make_row, write_rows

LEVEL_SKILL = {"high_school": "intermediate", "college": "expert",
               "independent": "elite", "milb": "elite"}
OUTCOMES = ("exit_velo_mph_x", "blast_bat_speed_mph_x", "bat_speed_mph_contact_x",
            "sweet_spot_velo_mph_contact_x", "sweet_spot_velo_mph_contact_y",
            "sweet_spot_velo_mph_contact_z", "bat_speed_mph_max_x", "bat_speed_xy_max_x",
            "bat_max_x", "bat_min_x")
MIN_SWINGS_WITHIN = 4


def _num(v: str) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


DISCIPLINES = {
    "hitting": {"source": "obp_hitting", "key": "session_swing", "level": "highest_playing_level",
                "user": "user", "outcome": "bat_speed_mph_max_x", "stroke": "baseball_swing",
                "family": "swing", "drop": ("session_swing", "session")},
    "pitching": {"source": "obp_pitching", "key": "session_pitch", "level": "playing_level",
                 "user": "user", "outcome": "pitch_speed_mph", "stroke": "baseball_fastball",
                 "family": "throw", "drop": ("session_pitch", "session", "p_throws", "pitch_type")},
}


MASS_SCALED = ("grf", "moment", "transfer", "generation", "absorption")  # per kg after load()


def load(root: Path, discipline: str = "hitting") -> list[dict]:
    cfg = DISCIPLINES[discipline]
    d = root / f"baseball_{discipline}" / "data"
    key = cfg["key"]
    meta = {r[key]: r for r in csv.DictReader((d / "metadata.csv").open())}
    hit_path = d / "poi" / "hittrax.csv"
    hit = {r[key]: r for r in csv.DictReader(hit_path.open())} if hit_path.exists() else {}
    out = []
    for r in csv.DictReader((d / "poi" / "poi_metrics.csv").open()):
        m = meta.get(r[key])
        if not m or m.get(cfg["level"]) not in LEVEL_SKILL:
            continue
        poi = {k: _num(v) for k, v in r.items() if k not in cfg["drop"]}
        mass = _num(m.get("session_mass_kg")) or ((_num(m.get("session_mass_lbs")) or 0) * 0.45359237) or None
        for k in [k for k in poi if any(w in k for w in MASS_SCALED) and "angle" not in k]:
            # forces, moments and energy flows grow with body mass: compare them per kg
            poi[k] = poi[k] / mass if (poi[k] is not None and mass) else None
        h = hit.get(r[key], {})
        out.append({
            "swing": r[key], "athlete": m[cfg["user"]], "level": m[cfg["level"]],
            "discipline": discipline, "poi": poi,
            "ball": {"launch_angle_deg": _num(h.get("la")), "distance_ft": _num(h.get("dist")),
                     "pitch_mph": _num(h.get("pitch"))} if h else {},
        })
    return out


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _perm_corr_p(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n: int = 2000) -> float:
    obs = abs(_spearman(x, y))
    y = y.copy()
    hits = 0
    for _ in range(n):
        rng.shuffle(y)
        hits += abs(_spearman(x, y)) >= obs - 1e-12
    return (hits + 1) / (n + 1)


def analyse(swings: list[dict], seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    OUTCOME = DISCIPLINES[swings[0].get("discipline", "hitting")]["outcome"]
    feats = sorted({k for s in swings for k in s["poi"]} - set(OUTCOMES) - {OUTCOME})
    by_ath: dict = defaultdict(list)
    for s in swings:
        by_ath[s["athlete"]].append(s)

    def ath_mean(group: list[dict], f: str) -> float | None:
        v = [s["poi"].get(f) for s in group if s["poi"].get(f) is not None]
        return float(np.mean(v)) if v else None

    # 1. level
    lo_ath = [a for a, g in by_ath.items() if g[0]["level"] == "high_school"]
    hi_ath = [a for a, g in by_ath.items() if g[0]["level"] in ("milb", "independent")]
    level = []
    for f in feats + [OUTCOME]:
        lo = np.array([x for a in lo_ath if (x := ath_mean(by_ath[a], f)) is not None])
        hi = np.array([x for a in hi_ath if (x := ath_mean(by_ath[a], f)) is not None])
        if len(lo) < 5 or len(hi) < 5:
            continue
        g = hedges_g(hi, lo)
        if math.isfinite(g):
            level.append({"feature": f, "n_low": len(lo), "n_high": len(hi), "mean_low": float(lo.mean()),
                          "mean_high": float(hi.mean()), "g": g, "ci": list(boot_ci(hi, lo, rng, 1000)),
                          "p": perm_p(hi, lo, rng, 2000)})
    for t, q in zip(level, bh([t["p"] for t in level])):
        t["q"] = q
        t["clear"] = bool(abs(t["g"]) >= G_BAR and q < Q_BAR and (t["ci"][0] > 0 or t["ci"][1] < 0))

    # 2. across athletes, with bat speed
    across = []
    ys = {a: ath_mean(g, OUTCOME) for a, g in by_ath.items()}
    for f in feats:
        pairs = [(x, ys[a]) for a, g in by_ath.items() if (x := ath_mean(g, f)) is not None and ys[a] is not None]
        if len(pairs) < 20:
            continue
        x, y = map(np.array, zip(*pairs))
        rho = _spearman(x, y)
        if math.isfinite(rho):
            across.append({"feature": f, "n_athletes": len(pairs), "rho": rho, "p": _perm_corr_p(x, y, rng)})
    for t, q in zip(across, bh([t["p"] for t in across])):
        t["q"] = q

    # 3. within athlete: deviations from own mean
    within = []
    for f in feats:
        dx, dy = [], []
        n_ath = 0
        for g in by_ath.values():
            pts = [(s["poi"][f], s["poi"][OUTCOME]) for s in g
                   if s["poi"].get(f) is not None and s["poi"].get(OUTCOME) is not None]
            if len(pts) < MIN_SWINGS_WITHIN:
                continue
            x, y = map(np.array, zip(*pts))
            if x.std() == 0 or y.std() == 0:
                continue
            n_ath += 1
            dx += list((x - x.mean()) / x.std())
            dy += list((y - y.mean()) / y.std())
        if n_ath < 20:
            continue
        r = float(np.corrcoef(dx, dy)[0, 1])
        # athlete-level sign test: does the within-person slope point the same way for most people?
        within.append({"feature": f, "n_athletes": n_ath, "n_swings": len(dx), "r_within": r})
    within.sort(key=lambda t: -abs(t["r_within"]))
    level.sort(key=lambda t: -abs(t["g"]))
    across.sort(key=lambda t: -abs(t["rho"]))
    return {"discipline": swings[0].get("discipline", "hitting"), "outcome": OUTCOME, "n_swings": len(swings), "n_athletes": len(by_ath),
            "levels": {lv: sum(1 for g in by_ath.values() if g[0]["level"] == lv) for lv in LEVEL_SKILL},
            "level": level, "across": across, "within": within,
            "rules": {"level_low": "high_school", "level_high": "milb + independent",
                      "unit": "athlete means (1, 2); standardised own-swing deviations (3)"}}


def to_rows(swings: list[dict]) -> list[dict]:
    out = []
    for s in swings:
        cfg = DISCIPLINES[s.get("discipline", "hitting")]
        poi = s["poi"]
        outcome = ({"pitch_speed_mph": poi.get("pitch_speed_mph")} if cfg["family"] == "throw" else
                   {"bat_speed_mph_max": poi.get("bat_speed_mph_max_x"), "exit_velo_mph": poi.get("exit_velo_mph_x"), **s["ball"]})
        out.append(make_row(
            source=cfg["source"], sport="baseball", family=cfg["family"], stroke=cfg["stroke"],
            subject=s["athlete"], skill=LEVEL_SKILL[s["level"]], clip=s["swing"], fps=240.0,
            features={k: v for k, v in poi.items() if k not in OUTCOMES and k != cfg["outcome"]},
            quality={"usable": True, "ruler": "marker motion capture (not MediaPipe)", "level": s["level"],
                     "fps_note": "capture rate per OBP docs; not checked per swing"},
            outcome=outcome,
            ball="measured (HitTrax / Blast) where present" if cfg["family"] == "swing" else "measured pitch speed",
        ))
    return out


def write_report(res: dict, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    disc = res.get("discipline", "hitting")
    what = "swings" if disc == "hitting" else "fastballs"
    (out / f"obp_{disc}.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    L = [f"# Baseball {disc} (Driveline OpenBiomechanics)", "",
         f"Written by `python -m strokebank.obp --discipline {disc}`. Do not edit by hand.", "",
         "**RESEARCH USE ONLY.** Data CC BY-NC-SA 4.0 (Driveline Baseball R&D). Marker motion capture, "
         "not phone pose, so these numbers never mix with Ghost's MediaPipe features.", "",
         f"{res['n_swings']} {what}, {res['n_athletes']} athletes ({', '.join(f'{k} {v}' for k, v in res['levels'].items())}).",
         f"Outcome: `{res['outcome']}` (mph).", "",
         "## 1. High school vs pro (MiLB + independent), clear differences", "",
         "| Feature | High school | Pro | g [95%] | q |", "|---|---:|---:|---|---:|"]
    for t in [t for t in res["level"] if t["clear"]][:25]:
        L.append(f"| {t['feature']} | {t['mean_low']:.4g} (n={t['n_low']}) | {t['mean_high']:.4g} (n={t['n_high']}) | "
                 f"{t['g']:+.2f} [{t['ci'][0]:+.2f}, {t['ci'][1]:+.2f}] | {t['q']:.3f} |")
    if not any(t["clear"] for t in res["level"]):
        n = res["level"][0] if res["level"] else {"n_low": 0, "n_high": 0}
        L.append(f"| none clear | {n['n_low']} athletes | {n['n_high']} athletes | groups too small to separate | |")
    L += ["", "Forces, moments and energy flows (names with grf, moment, transfer, generation, absorption) "
          "are divided by body mass, so they are per kg. Angle signs follow OBP's own conventions (see its data dictionary)."]
    if disc == "hitting":
        L.append("Hand and arm speeds sit next to bat speed in the chain, so their link to it is partly built in.")
    L.append("")
    L += ["", "## 2. Across athletes: features that go with the outcome (top 15, Spearman)", "",
          "| Feature | rho | q | athletes |", "|---|---:|---:|---:|"]
    for t in res["across"][:15]:
        L.append(f"| {t['feature']} | {t['rho']:+.2f} | {t['q']:.3f} | {t['n_athletes']} |")
    L += ["", "## 3. Within an athlete: on their own faster ones (top 15)", "",
          "Correlation of each feature's deviation from the athlete's own mean with their outcome deviation. "
          "This is the closest to a coachable tweak, and still only a correlation.", "",
          "| Feature | r within | athletes | trials |", "|---|---:|---:|---:|"]
    for t in res["within"][:15]:
        L.append(f"| {t['feature']} | {t['r_within']:+.2f} | {t['n_athletes']} | {t['n_swings']} |")
    L.append("")
    p = out / f"OBP_{disc.upper()}.md"
    p.write_text("\n".join(L))
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.obp")
    ap.add_argument("--root", type=Path, required=True, help="openbiomechanics checkout")
    ap.add_argument("--discipline", choices=tuple(DISCIPLINES), default="hitting")
    ap.add_argument("--out", type=Path, default=DOCS)
    a = ap.parse_args(argv)
    swings = load(a.root, a.discipline)
    if not swings:
        print(f"No trials found under baseball_{a.discipline}/data")
        return 1
    write_rows(DISCIPLINES[a.discipline]["source"], to_rows(swings))
    p = write_report(analyse(swings), a.out)
    print(f"{len(swings)} swings -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
