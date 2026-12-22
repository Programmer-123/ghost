"""How the two numbers the live page shows stand up on the same real video: front knee bend, and body lean (the trunk's
angle from upright as it looks in the picture, either way). Written after the main result, so a description, not a test.

    python -m body3d.live <work>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

from .angles import I
from .score import measure, table


def picture(work: Path) -> tuple[np.ndarray, np.ndarray]:
    """Body lean as the picture shows it (0 up), and whether the feet are half a torso apart across it, a row a picture."""
    lean, apart = [], []
    for f in sorted((work / "read").glob("*.json")):
        got = json.loads(f.read_text())["got"]
        if len(got) < 3:
            lean.append(np.nan), apart.append(False)
            continue
        each, feet = [], []
        for d in ("-1", "0", "1"):
            uv = np.array(got[d]["mp"]["uv"])
            t = uv[:2].mean(0) - uv[6:8].mean(0)
            each.append(np.degrees(np.arctan2(t[0], -t[1])))
            feet.append(abs(uv[I["l_ankle"]][0] - uv[I["r_ankle"]][0]) >= 0.5 * np.linalg.norm(t))
        lean.append(abs(np.median(each))), apart.append(all(feet))
    return np.array(lean), np.array(apart)


def called(v: np.ndarray, t: np.ndarray, d: dict, floor: float, moved: bool = False, n: int = 8, draws: int = 300) -> tuple[float, float, int]:
    """Two sets of n different moments of one person, on one camera or (`moved`) on two, whose true middles are within 3 degrees and whose true swings don't differ by the same
    shuffle test: how often the page's rule (floor and shuffle test) calls a change, and how often the floor alone does."""
    rng, hit, over, tries = np.random.default_rng(0), 0, 0, 0
    cams = sorted(set(d["cam"]))
    for w in sorted(set(d["who"])):
        for c, c2 in [(a, b) for a in cams for b in cams if (a != b) == moved]:
            at = {q: np.flatnonzero((d["who"] == w) & (d["cam"] == q) & np.isfinite(v)) for q in (c, c2)}
            for _ in range(draws if min(map(len, at.values())) >= 2 * n else 0):
                a = rng.choice(at[c], n, replace=False)
                rest = at[c2][~np.isin(d["moment"][at[c2]], d["moment"][a])]
                if len(rest) < n:
                    continue
                b = rng.choice(rest, n, replace=False)
                if abs(np.median(t[a]) - np.median(t[b])) >= 3:
                    continue
                tries += 1
                if abs(np.median(v[a]) - np.median(v[b])) >= floor:
                    over += 1
                    hit += mannwhitneyu(v[a], v[b]).pvalue < 0.025
    return hit / max(tries, 1), over / max(tries, 1), tries


def main(work: Path) -> None:
    d = table(work, ())
    lean, apart = picture(work)
    knee = np.where(apart, d["A"]["knee"], np.nan)
    t = d["truth"]
    for label, v, truth, floor in (
        ("front knee, live rule before #253", d["A"]["knee"], t["knee"], 10), ("front knee, feet apart as in #253", knee, t["knee"], 10),
        ("body lean in the picture against the true 3D lean", lean, t["tilt"], 7),
        ("MediaPipe 3D lean", d["B"]["tilt"], t["tilt"], 7), ("InstantHMR lean", d["C"]["tilt"], t["tilt"], 7)):
        off = np.nanmedian(v - truth)
        m = measure(v - off, truth, d["who"], d["moment"], d["cam"])
        print(f"{label:52s} offset {off:5.1f}  " + "  ".join(f"{k} {x:.2f}" if k in ("read", "slope") else f"{k} {x:.1f}" for k, x in m.items()))
        for moved in (False, True):
            hit, over, n = called(v, truth, d, floor, moved)
            print(f"      {'phone moved' if moved else 'phone still'}: a change called when the truth moved under 3 degrees {hit:.1%}; past the floor {over:.1%} ({n} tries)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
