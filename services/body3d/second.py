"""The second check (docs/frontier/BODY3D.md, section 4): is the tracker already on the phone good enough at how far the
trunk is over from upright, used the way the page uses it?

    python -m body3d.second <first check's work> <new people's work> <fresh moments' work>
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from .bench import HELD_OUT
from .live import picture
from .score import q, table
from .sets import middles

MARKS = {"middle": 5.0, "p90": 12.0, "same six": 7.0, "six against six": 10.0, "beats": 0.75}
BENT = 15.0


def load(work: Path) -> dict:
    d = table(work, HELD_OUT)
    d["A"]["tilt"] = picture(work)[0]
    return d


def gap(d: dict, reader: str) -> tuple[float, int]:
    """Nine in ten gap between two cameras on moments truly BENT or more."""
    v, by = d[reader]["tilt"], {}
    for i in np.flatnonzero(np.isfinite(d["A"]["tilt"]) & np.isfinite(d["B"]["tilt"]) & (d["truth"]["tilt"] >= BENT)):
        by.setdefault(d["moment"][i], []).append(v[i])
    g = np.array([a - b for x in by.values() for a, b in combinations(x, 2)])
    return q(g, 90), len(g)


def boot(d: dict, f, times: int = 40) -> list[float]:
    """95% interval of a figure over whole people."""
    rng, names = np.random.default_rng(2), sorted(set(d["who"]))
    out = []
    for _ in range(times):
        pick = [(k, np.flatnonzero(d["who"] == w)) for k, w in enumerate(rng.choice(names, len(names)))]
        ix = np.concatenate([x for _, x in pick])
        tag = np.concatenate([[f"{k}"] * len(x) for k, x in pick])
        e = {"who": tag, "moment": np.char.add(np.char.add(tag, "/"), d["moment"][ix]), "cam": d["cam"][ix], "truth": {n: x[ix] for n, x in d["truth"].items()}}
        e |= {r: {n: x[ix] for n, x in d[r].items()} for r in "ABC"}
        out.append(f(e))
    return [round(float(x), 1) for x in np.nanpercentile(out, [2.5, 97.5])]


def run(first: Path, people: Path, fresh: Path) -> dict:
    a, new, more = load(first), load(people), load(fresh)
    e = (a["B"]["tilt"] - a["truth"]["tilt"])[~a["held"]]
    off = float(np.nanmedian(e))
    wrong = new["B"]["tilt"] - off - new["truth"]["tilt"]
    wrong = wrong[np.isfinite(wrong)]
    six = lambda d, r, k: q(np.subtract(*middles(d, "tilt", r)[k].T), 90)
    few = lambda d, r, k: q(np.subtract(*middles(d, "tilt", r, draws=15)[k].T), 90)
    b, pic = gap(more, "B"), gap(more, "A")
    out = {"offset": round(off, 2),
           "new people": {"pictures": len(wrong), "middle": q(wrong, 50), "p90": q(wrong, 90)},
           "fresh moments": {"moments": len(set(more["moment"])), "pictures": len(more["who"]), "people": len(set(more["who"]))},
           "same six swings, two cameras": {"3D": six(more, "B", "still"), "3D 95%": boot(more, lambda d: few(d, "B", "still")), "picture": six(more, "A", "still")},
           "six against six, phone moved": {"3D": six(more, "B", "moved"), "3D 95%": boot(more, lambda d: few(d, "B", "moved")), "picture": six(more, "A", "moved")},
           f"truly {BENT:.0f} or more over, two cameras": {"3D": b[0], "3D 95%": boot(more, lambda d: gap(d, "B")[0]), "picture": pic[0], "pairs": b[1]}}
    out["marks"] = {"new people": out["new people"]["middle"] <= MARKS["middle"] and out["new people"]["p90"] <= MARKS["p90"],
                    "same six": out["same six swings, two cameras"]["3D"] <= MARKS["same six"],
                    "six against six": out["six against six, phone moved"]["3D"] <= MARKS["six against six"],
                    "beats the picture": b[0] <= MARKS["beats"] * pic[0]}
    out["PASS"] = all(out["marks"].values())
    return out


if __name__ == "__main__":
    print(json.dumps(run(*map(Path, sys.argv[1:4])), indent=1))
