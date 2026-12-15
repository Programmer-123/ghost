"""Expected value per pattern, pressure points, and what worked best for you, from the points' patterns. Owner: aryan.

Expected value here is the share of points won: for each pattern (features.FAMILIES), each category's points won
k of n with its Wilson 95% interval, and the category against the rest of its family (same source, same class:
MEASURED, PREDICTED, MOCK, PREDICTED (MOCK), IMPORTED or COUNT are never pooled). Pressure points (points.py) are
compared with all other points, for points won and for each pattern's share (did the player change direction,
depth or first-serve placement under pressure?).

Every comparison has Cohen's h, the shot gate's points per group (gate.py) and a two-sided Fisher exact p. The p of
every comparison the report could make (group against rest, pressure against other) are corrected together by
Benjamini-Hochberg. A comparison is called only when it passes the gate and its q is at most 5%. Below the gate a
group is described (its own k of n) and never compared.
"""

from __future__ import annotations

import math
import re
from typing import Any

from tactics import gate
from tactics.features import FAMILIES

PRESSURE_WORDS = {"break_point": "break points", "deuce": "deuce points", "set_point": "set points",
                  "thirty_all": "30-30 points"}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def share(k: int, n: int) -> dict[str, Any]:
    lo, hi = gate.wilson(k, n)
    return {"k": k, "n": n, "share": k / n if n else None, "lo": lo if n else None, "hi": hi if n else None}


def _won(points: list[dict[str, Any]]) -> tuple[int, int]:
    return sum(1 for p in points if p["won"]), len(points)


def ev_groups(src: str, points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every pattern category's points won, and its comparison with the rest of its family and class."""
    out = []
    for fam, (_, cats) in FAMILIES.items():
        have = [p for p in points if fam in p["features"]]
        for cls in sorted({p["features"][fam][1] for p in have}):
            uni = [p for p in have if p["features"][fam][1] == cls]
            for cat in cats:
                mine = [p for p in uni if p["features"][fam][0] == cat]
                if not mine:
                    continue
                rest = [p for p in uni if p["features"][fam][0] != cat]
                k, n = _won(mine)
                k2, n2 = _won(rest)
                g = {"id": f"{src}.{fam}.{slug(cls)}.{slug(cat)}", "kind": "ev", "source": src, "family": fam,
                     "cls": cls, "cat": cat, **share(k, n), "rest": share(k2, n2), "cmp": gate.compare(k, n, k2, n2)}
                out.append(g)
    return out


def pressure_won(src: str, points: list[dict[str, Any]], cls: str) -> dict[str, Any]:
    pr = [p for p in points if p["pressure"]]
    ot = [p for p in points if not p["pressure"]]
    k, n = _won(pr)
    k2, n2 = _won(ot)
    kinds = []
    for kind in PRESSURE_WORDS:
        sel = [p for p in pr if kind in p["pressure_kinds"]]
        if kind in ("break_point", "set_point"):
            for side in ("for", "against"):
                s = [p for p in sel if p.get(kind) == side]
                if s:
                    kinds.append({"kind": kind, "side": side, **share(*_won(s))})
        elif sel:
            kinds.append({"kind": kind, "side": "", **share(*_won(sel))})
    return {"id": f"{src}.pressure.won", "kind": "pressure_won", "source": src, "cls": cls, **share(k, n),
            "rest": share(k2, n2), "cmp": gate.compare(k, n, k2, n2), "kinds": kinds}


def pressure_patterns(src: str, points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each pattern category's share among pressure points against its share among other points."""
    out = []
    for fam, (_, cats) in FAMILIES.items():
        have = [p for p in points if fam in p["features"]]
        for cls in sorted({p["features"][fam][1] for p in have}):
            uni = [p for p in have if p["features"][fam][1] == cls]
            pr = [p for p in uni if p["pressure"]]
            ot = [p for p in uni if not p["pressure"]]
            if not pr or not ot:
                continue
            for cat in cats:
                k1 = sum(1 for p in pr if p["features"][fam][0] == cat)
                k2 = sum(1 for p in ot if p["features"][fam][0] == cat)
                if k1 + k2 == 0:
                    continue
                out.append({"id": f"{src}.pp.{fam}.{slug(cls)}.{slug(cat)}", "kind": "pressure_pattern",
                            "source": src, "family": fam, "cls": cls, "cat": cat, **share(k1, len(pr)),
                            "rest": share(k2, len(ot)), "cmp": gate.compare(k1, len(pr), k2, len(ot))})
    return out


def correct(tests: list[dict[str, Any]]) -> int:
    """Benjamini-Hochberg over every comparison with a p; sets q and called on each. Returns how many."""
    ps = [t["cmp"]["p"] if t["cmp"]["p"] is not None else float("nan") for t in tests]
    qs = gate.bh(ps)
    m = 0
    for t, q in zip(tests, qs):
        ok = math.isfinite(q)
        m += ok
        t["q"] = q if ok else None
        t["called"] = bool(ok and t["cmp"]["passes_gate"] and q <= gate.FDR)
    return m


def overall(points: list[dict[str, Any]]) -> dict[str, Any]:
    return {"all": share(*_won(points)), "serve": share(*_won([p for p in points if p["on_serve"]])),
            "return": share(*_won([p for p in points if not p["on_serve"]]))}


def _source(src: str, points: list[dict[str, Any]], cls: str) -> dict[str, Any]:
    return {"name": src, "overall": overall(points), "groups": ev_groups(src, points),
            "pressure": pressure_won(src, points, cls), "pp": pressure_patterns(src, points)}


def classes_used(s: dict[str, Any]) -> list[str]:
    return sorted({g["cls"] for g in s["groups"]})


def analyse(scored: list[dict[str, Any]], result: dict[str, Any], sheet: dict[str, Any], notes: dict[str, Any],
            rt_mock: bool, sv: dict[str, Any] | None = None) -> dict[str, Any]:
    """The whole analysis (module doc); text and numbers are made later, by the page's ledger."""
    mock = bool(sheet["mock"] or rt_mock or (sv and sv["mock"]))
    sources = [_source("rallytrack", scored, "COUNT")]
    if sv is not None:
        sources.append(_source("svimport", sv["points"], sv["label"]))
    tests = []
    for s in sources:
        tests += s["groups"] + [s["pressure"]] + s["pp"]
    m = correct(tests)
    best = sorted([g for s in sources for g in s["groups"] if g["called"] and (g["cmp"]["h"] or 0) > 0],
                  key=lambda g: (-g["share"], -g["n"]))
    described = sorted([g for s in sources for g in s["groups"] if g["n"] >= gate.MIN_PER_GROUP],
                       key=lambda g: (-g["share"], -g["n"]))
    pp = [g for s in sources for g in s["pp"]]
    pp_called = sorted([g for g in pp if g["called"]], key=lambda g: -abs(g["cmp"]["h"] or 0))
    pp_big = sorted([g for g in pp if min(g["n"], g["rest"]["n"]) >= gate.MIN_PER_GROUP and g["cmp"]["h"] is not None],
                    key=lambda g: -abs(g["cmp"]["h"]))
    return {"kind": "tactics_report", "report_only": True, "mock": mock, "format": sheet["format"],
            "result": result, "notes": notes, "sources": sources, "m_tests": m, "best": best[:3],
            "top_described": described[:1], "pp_called": pp_called[:1], "pp_big": pp_big[:1],
            "n_points": len(scored)}


__all__ = ["PRESSURE_WORDS", "analyse", "classes_used", "correct", "ev_groups", "overall", "pressure_patterns",
           "pressure_won", "share", "slug"]
