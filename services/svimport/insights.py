"""What Ghost adds on top of a SwingVision export: groups, comparisons and plain findings. Owner: aryan.

analyse() reads the player's own shots (hitter "player") and the points, and returns the groups (raw numbers)
and a Ledger holding every number a finding or the page shows. The findings are sentences built from the
ledger's shown texts only, and each is checked (report.check) to hold no numeral the ledger lacks.

- Per stroke: shots, the in-rate (in of in, out and net) with its Wilson 95% interval, the median and SD of the
  landing depth beyond the net and the SD across (serves: across from the centre line towards the sideline,
  serve's box coordinates), and the median speed. A stroke with fewer than gate.SMALL_N shots is described but
  said to be too small to compare.
- First against second serve: in-rate and median speed; the in-rate gap is called only when both groups pass the
  gate for its Cohen's h.
- What your in shots did differently: first serves, and groundstrokes (forehand and backhand together), in
  against not in (out or net): the mean speed gap (Cohen's d) and the share of the most common spin (h), each
  called only past the gate. A not-in shot's speed is kept; its landing is not used.
- Forehand against backhand: the median depth of shots that landed in, the gap called past the gate (d).
- Points (only when the export has the Points sheet, a Pro export): won on serve and on return, break points
  for (converted) and against (saved), deuce points, set points, and pressure points (break, deuce or set points)
  against all other points, called past the gate (h).

Nothing here is a cause: a finding says what went with what in this export, never why.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

from report import check

from svimport import gate
from svimport.numbers import Ledger

STROKES = ("serve", "forehand", "backhand", "volley", "overhead")


class FindingError(ValueError):
    """A finding with a numeral the ledger does not hold (never written)."""


def _vals(rows: list[dict[str, Any]], key: str) -> list[float]:
    return [float(r[key]) for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))]


def _judged(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r.get("in_out") in ("in", "out", "net")]


def _share_entry(L: Ledger, key: str, rows: list[dict[str, Any]], what: str, dl: str) -> dict[str, Any] | None:
    j = _judged(rows)
    k = sum(r["in_out"] == "in" for r in j)
    L.count(f"{key}.judged", len(j), f"{what}: shots with SwingVision's in, out or net call")
    L.count(f"{key}.in", k, f"{what}: shots called in", unit="n")
    if not j:
        return None
    lo, hi = gate.wilson(k, len(j))
    L.add(f"{key}.rate", 100 * k / len(j), "%", dl, f"{what}: share called in")
    L.add(f"{key}.rate_lo", 100 * lo, "%", dl, f"{what}: share in, Wilson 95% low end")
    L.add(f"{key}.rate_hi", 100 * hi, "%", dl, f"{what}: share in, Wilson 95% high end")
    return {"n": len(j), "k": k, "p": k / len(j), "lo": lo, "hi": hi}


def _stroke(L: Ledger, s: str, rows: list[dict[str, Any]], dl: str) -> dict[str, Any]:
    key = f"stroke.{s}"
    L.count(f"{key}.n", len(rows), f"your {s} shots")
    out: dict[str, Any] = {"stroke": s, "n": len(rows), "small": len(rows) < gate.SMALL_N}
    out["share"] = _share_entry(L, key, rows, f"your {s}s", dl)
    land = [r for r in rows if r.get("landing_depth_m") is not None]
    depth = _vals(land, "landing_depth_m")
    across = _vals(land, "landing_side_m" if s == "serve" else "landing_x_m")
    L.count(f"{key}.landed", len(depth), f"your {s}s with a bounce position")
    if len(depth) >= 2:
        L.add(f"{key}.depth_med", float(np.median(depth)), "m", dl, f"your {s}s: median landing depth beyond the net")
        L.add(f"{key}.depth_sd", float(np.std(depth, ddof=1)), "m", dl, f"your {s}s: SD of landing depth")
    if len(across) >= 2:
        L.add(f"{key}.side_sd", float(np.std(across, ddof=1)), "m", dl, f"your {s}s: SD of landing across")
    sp = _vals(rows, "speed_mps")
    if sp:
        L.add(f"{key}.speed_med", float(np.median(sp)), "m/s", dl, f"your {s}s: median speed")
    out.update(depth=depth, across=across, speed=sp)
    return out


def _cmp(L: Ledger, key: str, n1: int, n2: int, d: float, kind: str) -> dict[str, Any]:
    c = gate.compare(n1, n2, d)
    if math.isfinite(d):
        L.add(f"{key}.d", d, "d", L.data_label(), f"{kind} of the gap")
    L.count(f"{key}.need", c["need_per_group"], "shots per group the gate needs for this gap", unit="n")
    return c


def need_text(L: Ledger, key: str, c: dict[str, Any], tail: str = "") -> str:
    """'the gate needs N of each' or, for a gap too close to zero, that no number of shots here would call it."""
    if c["need_per_group"] >= gate.MAX_NEEDED:
        return "the two are too close for any number of shots to call"
    return f"the gate needs {L.shown(key + '.need')} of each{tail}"


def _spin_share(rows: list[dict[str, Any]], spin: str) -> tuple[int, int]:
    have = [r for r in rows if r.get("spin")]
    return sum(r["spin"] == spin for r in have), len(have)


def analyse(shots: list[dict[str, Any]], points: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    """The groups, the comparisons, the findings and the ledger (module doc)."""
    L = Ledger(mock=bool(meta.get("mock")))
    dl = L.data_label()
    mine = [s for s in shots if s.get("hitter") == "player"]
    L.count("all.shots", len(shots), "shots in the export, both players")
    L.count("mine.shots", len(mine), "your shots in the export")
    L.add("gate.k", gate.GATE_K, "k", "ASSUMED", "the gate's constant, 2 (z_0.975 + z_0.80)^2")
    L.add("ci", gate.CI_LEVEL * 100, "%", "ASSUMED", "the level of every interval shown")
    L.add("gate.power", 80, "%", "ASSUMED", "the gate's power")
    L.add("gate.alpha", 5, "%", "ASSUMED", "the gate's two-sided level")
    L.add("gate.min_d", gate.MIN_D, "sd", "ASSUMED", "the smallest difference worth calling")
    L.count("gate.small", gate.SMALL_N, "shots a group needs before it is compared at the smallest difference",
            unit="n")
    res: dict[str, Any] = {"strokes": [], "findings": []}
    F: list[dict[str, str]] = res["findings"]
    for s in STROKES:
        rows = [r for r in mine if r.get("stroke") == s]
        if rows:
            res["strokes"].append(_stroke(L, s, rows, dl))
    _serves(L, mine, res, F, dl)
    _in_vs_out(L, mine, res, F, dl)
    _fh_bh(L, mine, res, F, dl)
    _points(L, points, res, F, dl)
    for st in res["strokes"]:
        if st["small"]:
            F.append({"kind": "small", "text": f"Your {st['stroke']}s: {L.shown('stroke.' + st['stroke'] + '.n')}, "
                      f"under the {L.shown('gate.small')} a group needs before Ghost compares it at the smallest "
                      "difference worth calling, so it is described here but never called."})
    N = L.as_json()
    for f in F:
        bad = check.unsourced(f["text"], N, is_html=False)
        if bad:
            raise FindingError(f"a finding has numerals with no ledger entry ({', '.join(bad)}): {f['text']}")
    res["numbers"] = N
    res["ledger"] = L
    return res


def _serves(L: Ledger, mine: list[dict[str, Any]], res: dict[str, Any], F: list[dict[str, str]], dl: str) -> None:
    first = [r for r in mine if r.get("serve") == "first"]
    second = [r for r in mine if r.get("serve") == "second"]
    if not first and not second:
        return
    a = _share_entry(L, "serve1", first, "your first serves", dl)
    b = _share_entry(L, "serve2", second, "your second serves", dl)
    for key, rows in (("serve1", first), ("serve2", second)):
        sp = _vals(rows, "speed_mps")
        if sp:
            L.add(f"{key}.speed_med", float(np.median(sp)), "m/s", dl, f"{key}: median speed")
    res["serves"] = {"first": a, "second": b}
    if not (a and b):
        return
    h = gate.cohens_h(a["p"], b["p"])
    c = _cmp(L, "serve.cmp", a["n"], b["n"], h, "Cohen's h")
    L.add("serve.gap", abs(a["p"] - b["p"]) * 100, "percentage points", dl, "first less second serve in-rate, size")
    res["serves"]["cmp"] = c
    txt = (f"Your first serves went in {L.shown('serve1.rate')} of the time ({L.shown('serve1.in')} of "
           f"{L.shown('serve1.judged')}) and your second serves {L.shown('serve2.rate')} ({L.shown('serve2.in')} of "
           f"{L.shown('serve2.judged')}).")
    if c["called"]:
        txt += (f" The gap of {L.shown('serve.gap')} is big enough to call on these serves (h {L.shown('serve.cmp.d')};"
                f" the gate needs {L.shown('serve.cmp.need')} of each).")
        kind = "called"
    else:
        txt += (f" Too few serves to call the gap of {L.shown('serve.gap')} yet: at h {L.shown('serve.cmp.d')} "
                f"{need_text(L, 'serve.cmp', c)}.")
        kind = "not_yet"
    if L.has("serve1.speed_med") and L.has("serve2.speed_med"):
        txt += (f" Median speed: first {L.shown('serve1.speed_med')}, second {L.shown('serve2.speed_med')}, as "
                "SwingVision measured them.")
    F.append({"kind": kind, "text": txt + " SwingVision's first and second serve labels are its own and can be wrong."})


def _in_vs_out(L: Ledger, mine: list[dict[str, Any]], res: dict[str, Any], F: list[dict[str, str]], dl: str) -> None:
    res["in_vs_out"] = []
    groups = (("first serves", "ivo.serve1", [r for r in mine if r.get("serve") == "first"]),
              ("groundstrokes", "ivo.ground", [r for r in mine if r.get("stroke") in ("forehand", "backhand")]))
    for words, key, rows in groups:
        j = _judged(rows)
        ins = [r for r in j if r["in_out"] == "in"]
        outs = [r for r in j if r["in_out"] != "in"]
        if not ins or not outs:
            continue
        L.count(f"{key}.n_in", len(ins), f"{words} called in", unit="n")
        L.count(f"{key}.n_out", len(outs), f"{words} called out or net", unit="n")
        si, so = _vals(ins, "speed_mps"), _vals(outs, "speed_mps")
        g: dict[str, Any] = {"words": words, "key": key, "in": si, "out": so}
        res["in_vs_out"].append(g)
        if len(si) >= 2 and len(so) >= 2:
            L.add(f"{key}.speed_in", float(np.mean(si)), "m/s", dl, f"{words} in: mean speed")
            L.add(f"{key}.speed_out", float(np.mean(so)), "m/s", dl, f"{words} out or net: mean speed")
            L.add(f"{key}.speed_gap", abs(float(np.mean(so) - np.mean(si))), "m/s", dl, "speed gap, size")
            d = gate.cohens_d(so, si)
            c = _cmp(L, f"{key}.speed", len(so), len(si), d, "Cohen's d (out less in)")
            g["speed_cmp"] = c
            way = "faster" if np.mean(so) > np.mean(si) else "slower"
            base = (f"Your {words} that missed (out or net) averaged {L.shown(key + '.speed_out')} against "
                    f"{L.shown(key + '.speed_in')} for the ones that went in.")
            if c["called"]:
                F.append({"kind": "called", "text": base + f" The misses were {L.shown(key + '.speed_gap')} {way}, "
                          f"big enough to call (d {L.shown(key + '.speed.d')}; the gate needs "
                          f"{L.shown(key + '.speed.need')} of each, you have {L.shown(key + '.n_out')} misses and "
                          f"{L.shown(key + '.n_in')} in)."})
            else:
                F.append({"kind": "not_yet", "text": base + f" Not enough shots to call that gap yet: at d "
                          f"{L.shown(key + '.speed.d')} {need_text(L, key + '.speed', c)}, and you have "
                          f"{L.shown(key + '.n_out')} misses."})
        top = Counter(r["spin"] for r in j if r.get("spin")).most_common(1)
        if top and len({r["spin"] for r in j if r.get("spin")}) > 1:
            spin = top[0][0]
            ki, ni = _spin_share(ins, spin)
            ko, no = _spin_share(outs, spin)
            if ni and no:
                L.add(f"{key}.spin_in", 100 * ki / ni, "%", dl, f"{words} in: share hit {spin}")
                L.add(f"{key}.spin_out", 100 * ko / no, "%", dl, f"{words} out or net: share hit {spin}")
                h = gate.cohens_h(ko / no, ki / ni)
                c = _cmp(L, f"{key}.spin", no, ni, h, "Cohen's h (out less in)")
                g["spin"] = {"spin": spin, "cmp": c}
                base = (f"SwingVision called {L.shown(key + '.spin_in')} of your {words} that went in {spin}, and "
                        f"{L.shown(key + '.spin_out')} of the misses.")
                if c["called"]:
                    F.append({"kind": "called", "text": base + f" That gap is big enough to call (h "
                              f"{L.shown(key + '.spin.d')})."})
                else:
                    F.append({"kind": "not_yet", "text": base + f" Too few to call (h {L.shown(key + '.spin.d')}; "
                              f"{need_text(L, key + '.spin', c)})."})


def _fh_bh(L: Ledger, mine: list[dict[str, Any]], res: dict[str, Any], F: list[dict[str, str]], dl: str) -> None:
    fh = _vals([r for r in mine if r.get("stroke") == "forehand" and r.get("in_out") == "in"], "landing_depth_m")
    bh = _vals([r for r in mine if r.get("stroke") == "backhand" and r.get("in_out") == "in"], "landing_depth_m")
    if len(fh) < 2 or len(bh) < 2:
        return
    L.count("fhbh.n_fh", len(fh), "forehands in with a bounce position", unit="n")
    L.count("fhbh.n_bh", len(bh), "backhands in with a bounce position", unit="n")
    L.add("fhbh.fh", float(np.median(fh)), "m", dl, "forehands in: median depth beyond the net")
    L.add("fhbh.bh", float(np.median(bh)), "m", dl, "backhands in: median depth beyond the net")
    L.add("fhbh.gap", abs(float(np.median(fh) - np.median(bh))), "m", dl, "forehand less backhand depth, size")
    d = gate.cohens_d(fh, bh)
    c = _cmp(L, "fhbh", len(fh), len(bh), d, "Cohen's d (forehand less backhand)")
    res["fh_bh"] = {"fh": fh, "bh": bh, "cmp": c}
    deeper = "forehands" if np.median(fh) > np.median(bh) else "backhands"
    base = (f"Your forehands that went in landed a median {L.shown('fhbh.fh')} beyond the net, your backhands "
            f"{L.shown('fhbh.bh')}.")
    if c["called"]:
        F.append({"kind": "called", "text": base + f" Your {deeper} land deeper by {L.shown('fhbh.gap')}, big enough "
                  f"to call (d {L.shown('fhbh.d')})."})
    else:
        F.append({"kind": "not_yet", "text": base + f" Too few to call a gap of {L.shown('fhbh.gap')} (d "
                  f"{L.shown('fhbh.d')}; {need_text(L, 'fhbh', c)})."})


def _rate(L: Ledger, key: str, rows: list[dict[str, Any]], what: str, dl: str) -> tuple[int, int] | None:
    if not rows:
        return None
    k = sum(r["winner"] == "player" for r in rows)
    L.count(f"{key}.n", len(rows), what, unit="n")
    L.count(f"{key}.won", k, f"{what}: won by you", unit="n")
    L.add(f"{key}.rate", 100 * k / len(rows), "%", dl, f"{what}: share won by you")
    return k, len(rows)


def _points(L: Ledger, points: list[dict[str, Any]], res: dict[str, Any], F: list[dict[str, str]], dl: str) -> None:
    if not points:
        res["points"] = None
        F.append({"kind": "absent", "text": "The export has no point outcomes (its Points sheet is empty without "
                  "SwingVision Pro), so there are no points won or lost and no pressure points to read."})
        return
    P: dict[str, Any] = {}
    P["all"] = _rate(L, "pts.all", points, "points", dl)
    P["serve"] = _rate(L, "pts.serve", [p for p in points if p["server"] == "player"], "points on your serve", dl)
    P["return"] = _rate(L, "pts.return", [p for p in points if p["server"] == "opponent"], "points on return", dl)
    P["bp_for"] = _rate(L, "pts.bp_for", [p for p in points if p["break_point"] == "for"], "your break points", dl)
    P["bp_against"] = _rate(L, "pts.bp_against", [p for p in points if p["break_point"] == "against"],
                            "break points against you", dl)
    P["deuce"] = _rate(L, "pts.deuce", [p for p in points if p["deuce"]], "deuce points", dl)
    P["sp_for"] = _rate(L, "pts.sp_for", [p for p in points if p["set_point"] == "for"], "your set points", dl)
    P["sp_against"] = _rate(L, "pts.sp_against", [p for p in points if p["set_point"] == "against"],
                            "set points against you", dl)
    press = [p for p in points if p["break_point"] or p["deuce"] or p["set_point"]]
    calm = [p for p in points if not (p["break_point"] or p["deuce"] or p["set_point"])]
    P["pressure"] = _rate(L, "pts.pressure", press, "pressure points (break, deuce or set points)", dl)
    P["calm"] = _rate(L, "pts.calm", calm, "all other points", dl)
    res["points"] = P
    if P["serve"] and P["return"]:
        F.append({"kind": "described", "text": f"You won {L.shown('pts.all.rate')} of the "
                  f"{L.shown('pts.all.n')} points: {L.shown('pts.serve.rate')} on your serve and "
                  f"{L.shown('pts.return.rate')} on return."})
    bits = []
    if P["bp_for"]:
        bits.append(f"converted {L.shown('pts.bp_for.won')} of {L.shown('pts.bp_for.n')} break points")
    if P["bp_against"]:
        saved = P["bp_against"][1] - P["bp_against"][0]
        L.count("pts.bp_against.saved", saved, "break points against you that you saved", unit="n")
        bits.append(f"saved {L.shown('pts.bp_against.saved')} of {L.shown('pts.bp_against.n')} against you")
    if P["deuce"]:
        bits.append(f"won {L.shown('pts.deuce.won')} of {L.shown('pts.deuce.n')} points at deuce")
    if P["sp_for"]:
        bits.append(f"won {L.shown('pts.sp_for.won')} of {L.shown('pts.sp_for.n')} of your set points")
    if bits:
        F.append({"kind": "described", "text": "You " + ", ".join(bits) + "."})
    if P["pressure"] and P["calm"]:
        (kp, np_), (kc, nc) = P["pressure"], P["calm"]
        h = gate.cohens_h(kp / np_, kc / nc)
        c = _cmp(L, "pts.press_cmp", np_, nc, h, "Cohen's h (pressure less other points)")
        P["cmp"] = c
        way = "more" if kp / np_ > kc / nc else "less"
        base = (f"On pressure points you won {L.shown('pts.pressure.rate')} ({L.shown('pts.pressure.won')} of "
                f"{L.shown('pts.pressure.n')}), against {L.shown('pts.calm.rate')} of all other points.")
        if c["called"]:
            F.append({"kind": "called", "text": base + f" You win {way} under pressure, big enough to call (h "
                      f"{L.shown('pts.press_cmp.d')})."})
        else:
            F.append({"kind": "not_yet", "text": base + f" Too few pressure points to call that (h "
                      f"{L.shown('pts.press_cmp.d')}; {need_text(L, 'pts.press_cmp', c)})."})


__all__ = ["FindingError", "STROKES", "analyse"]
