"""What a coach sees is the middle of six or more swings in each video, not one swing. This asks how wrong the change
between two such middles is, against the 3D truth. Written after the main result was known, so it is a description,
not a test: it can loosen nothing in docs/frontier/BODY3D.md.

    python -m body3d.sets <work>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .score import table

SETS = (("knee", "A", "flat (live)"), ("lean", "A", "flat (live)"), ("tilt", "B", "MediaPipe 3D"), ("tilt", "C", "InstantHMR"))


def middles(d: dict, name: str, reader: str, n: int = 6, draws: int = 300, seed: int = 0) -> dict[str, np.ndarray]:
    """`same`: two sets on one camera. `moved`: the second set on another camera. `still`: one set seen by two cameras."""
    v, t, rng = d[reader][name], d["truth"][name], np.random.default_rng(seed)
    out: dict[str, list] = {"same": [], "moved": [], "still": []}
    for w in sorted(set(d["who"])):
        by = {c: np.flatnonzero((d["who"] == w) & (d["cam"] == c) & np.isfinite(v)) for c in sorted(set(d["cam"]))}
        for c, ix in by.items():
            for c2, jx in by.items():
                if min(len(ix), len(jx)) < 2 * n:
                    continue
                for _ in range(draws):
                    a = rng.choice(ix, n, replace=False)
                    rest = jx[~np.isin(d["moment"][jx], d["moment"][a])]
                    if len(rest) < n:
                        continue
                    b = rng.choice(rest, n, replace=False)
                    out["same" if c == c2 else "moved"].append((np.median(v[b]) - np.median(v[a]), np.median(t[b]) - np.median(t[a])))
                if c < c2:
                    both, i, j = np.intersect1d(d["moment"][ix], d["moment"][jx], return_indices=True)
                    for _ in range(draws if len(both) >= n else 0):
                        k = rng.choice(len(both), n, replace=False)
                        out["still"].append((np.median(v[jx[j[k]]]) - np.median(v[ix[i[k]]]), 0.0))
    return {k: np.array(x).reshape(-1, 2) for k, x in out.items()}


def main(work: Path) -> None:
    d = table(work, ())
    print("error in the change between two middles of six, degrees (all 15 people)")
    for name, reader, label in SETS:
        r = middles(d, name, reader)
        for k, x in r.items():
            e = np.abs(x[:, 0] - x[:, 1])
            small = np.abs(x[:, 1]) < 3
            wrong = (np.abs(x[small, 0]) >= 10).mean() if small.any() else np.nan
            print(f"{name:5s} {label:13s} {k:6s} middle {np.median(e):4.1f}  p90 {np.percentile(e, 90):5.1f}  p95 {np.percentile(e, 95):5.1f}  reads 10 or more when the truth moved under 3: {wrong:.1%}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
