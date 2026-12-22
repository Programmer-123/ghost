"""Readers against the truth, with the marks fixed in docs/frontier/BODY3D.md. numpy only."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .angles import I, in_plane, joint_angles, lean, separation, tilt

UP = np.array([0.0, -1.0, 0.0])
NUMBERS = ("knee", "elbow", "arm_away", "tilt", "lean", "separation")
READERS = ("A flat (live)", "B MediaPipe 3D", "C InstantHMR", "D C where B agrees", "E average of B and C")
LIMITS = (5, 8, 10, 12, 15, 20)
MARKS = {"median": 5.0, "p90": 12.0, "views": 10.0, "change": 14.0, "slope": (0.8, 1.2), "read": 0.6, "beats": 0.75}
WOBBLE = 12.0
#: The hand must go across the picture at least this much of its up-and-down movement for the flat lean.
ACROSS = 0.8


def forward(hand: np.ndarray) -> np.ndarray:
    f = hand * [1, 0, 1]
    return f / max(np.linalg.norm(f), 1e-9)


def front(p: np.ndarray, f: np.ndarray) -> str:
    return "l" if (p[I["l_ankle"]] - p[I["r_ankle"]]) @ f > 0 else "r"


def solid(p: np.ndarray, hand: np.ndarray, arm: str, up: np.ndarray = UP) -> dict[str, float]:
    f = forward(hand)
    arm_v, leg = joint_angles(p, arm), joint_angles(p, front(p, f))
    return {"knee": float(leg["knee"]), "elbow": float(arm_v["elbow"]), "arm_away": float(arm_v["arm_away"]),
            "tilt": float(tilt(p, up)), "lean": float(lean(p, f, up)), "separation": float(separation(p, up))}


def three(got: dict, reader: str, arm: str) -> dict[str, float]:
    """A 3D reader's numbers: the middle of the three pictures, with its own idea of where the hand is going."""
    if len(got) < 3:
        return {}
    p = {d: np.array(got[d][reader]["p"]) for d in ("-1", "0", "1")}
    # Hip-centred, so the hand's way is its way against the body; the picture's own shift is not known in depth.
    c = {d: q - (q[6] + q[7]) / 2 for d, q in p.items()}
    w = I[f"{arm}_wrist"]
    each = [solid(q, c["1"][w] - c["-1"][w], arm) for q in p.values()]
    return {k: float(np.median([e[k] for e in each])) for k in NUMBERS}


def flat(got: dict, arm: str) -> dict[str, float]:
    """What app/swing/measure.ts would read: in the picture, plane-gated, seen, steady."""
    if len(got) < 3:
        return {}
    uv = {d: np.concatenate([np.array(got[d]["mp"]["uv"]), np.zeros((12, 1))], -1) for d in ("-1", "0", "1")}
    w = I[f"{arm}_wrist"]
    go = uv["1"][w] - uv["-1"][w]
    torso = np.linalg.norm(uv["0"][:2].mean(0) - uv["0"][6:8].mean(0))
    across = abs(go[0]) >= ACROSS * abs(go[1]) and abs(go[0]) / torso / 40 * 100 >= 0.25
    f = np.array([np.sign(go[0]) if across else 0.0, 0, 0])
    leg = front(uv["0"], f) if across else ("l" if arm == "r" else "r")
    out: dict[str, float] = {}
    for name, side in (("knee", leg), ("elbow", arm), ("arm_away", arm)):
        need = {"knee": ("hip", "knee", "ankle"), "elbow": ("shoulder", "elbow", "wrist"), "arm_away": ("shoulder", "elbow", "hip")}[name]
        ok = all(in_plane(np.array(got[d]["mp"]["p"]), side)[name] and
                 all(got[d]["mp"]["seen"][I[f"{side}_{n}"]] >= (0.3 if n in ("elbow", "wrist") else 0.5) for n in need) for d in uv)
        v = [float(joint_angles(uv[d], side)[name]) for d in ("-1", "0", "1")]
        line = (v[0] + v[2]) / 2
        if ok and abs(v[1] - line) <= WOBBLE:
            out[name] = (v[1] + line) / 2
    if across:
        v = [float(lean(uv[d], f, UP)) for d in ("-1", "0", "1")]
        if abs(v[1] - (v[0] + v[2]) / 2) <= WOBBLE:
            out["lean"] = (v[1] + (v[0] + v[2]) / 2) / 2
    return out


def table(work: Path, held_out: tuple[str, ...], third: str = "ih") -> dict:
    """Arrays: value[reader][number] and truth[number], one row a picture, NaN where not read."""
    rows = []
    for f in sorted((work / "read").glob("*.json")):
        m = json.loads(f.read_text())
        t = solid(np.array(m["true"]), np.array(m["hand"]), m["arm"], np.array(m["up"]))
        rows.append((m["who"], f"{m['who']}-{m['clip']}-{m['frame']}", m["cam"], t, flat(m["got"], m["arm"]), three(m["got"], "mp", m["arm"]), three(m["got"], third, m["arm"]) if all(third in g for g in m["got"].values()) else {}))
    col = lambda i: {n: np.array([r[i].get(n, np.nan) for r in rows], float) for n in NUMBERS}
    return {"who": np.array([r[0] for r in rows]), "moment": np.array([r[1] for r in rows]), "cam": np.array([r[2] for r in rows]),
            "held": np.isin([r[0] for r in rows], held_out), "truth": col(3), "A": col(4), "B": col(5), "C": col(6)}


def q(x: np.ndarray, p: float) -> float:
    return float(np.percentile(np.abs(x), p)) if len(x) else float("nan")


def measure(v: np.ndarray, t: np.ndarray, who: np.ndarray, moment: np.ndarray, cam: np.ndarray, seed: int = 0) -> dict[str, float]:
    ok = np.isfinite(v)
    e = (v - t)[ok]
    out = {"read": float(ok.mean()), "median": q(e, 50), "p90": q(e, 90)}
    by = {}
    for i in np.flatnonzero(ok):
        by.setdefault(moment[i], {})[cam[i]] = v[i]
    out["views"] = q(np.array([a - b for d in by.values() for a, b in combinations(d.values(), 2)]), 90)
    rng, dv, dt = np.random.default_rng(seed), [], []
    for g in sorted({(w, c) for w, c in zip(who[ok], cam[ok])}):
        ix = np.flatnonzero(ok & (who == g[0]) & (cam == g[1]))
        if len(ix) < 2:
            continue
        a, b = rng.choice(ix, 400), rng.choice(ix, 400)
        keep = moment[a] != moment[b]
        dv.append((v[b] - v[a])[keep]), dt.append((t[b] - t[a])[keep])
    if dv:
        dv, dt = np.concatenate(dv), np.concatenate(dt)
        out["change"], out["slope"] = q(dv - dt, 90), float((dv * dt).sum() / max((dt * dt).sum(), 1e-9))
    else:
        out["change"] = out["slope"] = float("nan")
    return out


def judge(m: dict[str, float], live: dict[str, float]) -> dict[str, bool]:
    lo, hi = MARKS["slope"]
    return {"right": m["median"] <= MARKS["median"] and m["p90"] <= MARKS["p90"], "same from anywhere": m["views"] <= MARKS["views"],
            "sees change": m["change"] <= MARKS["change"] and lo <= m["slope"] <= hi, "reads enough": m["read"] >= MARKS["read"],
            "beats live": not np.isfinite(live["p90"]) or m["p90"] <= MARKS["beats"] * live["p90"]}


def evaluate(d: dict, held: bool, boots: int = 200) -> dict:
    """Offsets and D's limit from the development people only; results on the people asked for."""
    dev, use = ~d["held"], d["held"] if held else ~d["held"]
    out: dict = {"people": sorted(set(d["who"][use])), "pictures": int(use.sum()), "moments": len(set(d["moment"][use])), "numbers": {}}
    for n in NUMBERS:
        t = d["truth"][n]
        v = {}
        for r in "ABC":
            x = d[r][n]
            e = (x - t)[dev & np.isfinite(x)]
            v[r] = x - (np.median(e) if len(e) >= 20 else 0.0)
        gap = np.abs(v["B"] - v["C"])
        tried = []
        for lim in LIMITS:
            x = np.where(gap <= lim, v["C"], np.nan)[dev]
            if np.isfinite(x).mean() >= MARKS["read"]:
                tried.append((q((x - t[dev])[np.isfinite(x)], 90), lim))
        limit = min(tried)[1] if tried else LIMITS[-1]
        v["D"], v["E"] = np.where(gap <= limit, v["C"], np.nan), (v["B"] + v["C"]) / 2
        g = lambda x, ix: measure(x[ix], t[ix], d["who"][ix], d["moment"][ix], d["cam"][ix])
        ix = np.flatnonzero(use)
        live = g(v["A"], ix)
        rng = np.random.default_rng(1)
        people = {w: np.flatnonzero(use & (d["who"] == w)) for w in set(d["who"][use])}
        names = sorted(people)
        res: dict = {"limit": limit, "true spread (sd)": round(float(np.std(t[use])), 1)}
        for r, label in zip("ABCDE", READERS):
            m = g(v[r], ix)
            row = {k: round(x, 2) for k, x in m.items()}
            b = []
            for _ in range(boots):
                jx = np.concatenate([people[w] for w in rng.choice(names, len(names))])
                e = (v[r] - t)[jx]
                b.append(q(e[np.isfinite(e)], 90))
            row["p90 95%"] = [round(float(x), 1) for x in np.nanpercentile(b, [2.5, 97.5])]
            if r != "A":
                j = judge(m, live)
                row["fails"] = [k for k, ok in j.items() if not ok]
                row["PASS"] = not row["fails"]
            res[label] = row
        out["numbers"][n] = res
    return out


def run(work: Path, held: bool, out: Path | None, held_out: tuple[str, ...] = ("14ce", "5ff4", "b3c1", "c9f8", "fb7c")) -> dict:
    r = {"known lens": evaluate(table(work, held_out), held), "assumed lens": evaluate(table(work, held_out, "ih_lens"), held, boots=20)}
    if out:
        out.write_text(json.dumps(r, indent=1))
    for lens, e in r.items():
        print(f"\n== InstantHMR with the {lens}: {len(e['people'])} people, {e['moments']} moments, {e['pictures']} pictures")
        for n, res in e["numbers"].items():
            print(f"{n}  (true sd {res['true spread (sd)']}, D's limit {res['limit']})")
            for label in READERS:
                x = res[label]
                print(f"   {label:22s} read {x['read']:.2f}  middle {x['median']:5.1f}  p90 {x['p90']:5.1f} {x['p90 95%']}  views {x['views']:5.1f}  change {x['change']:5.1f}  slope {x['slope']:.2f}  {'' if label[0] == 'A' else 'PASS' if x['PASS'] else 'fails: ' + ', '.join(x['fails'])}")
    return r
