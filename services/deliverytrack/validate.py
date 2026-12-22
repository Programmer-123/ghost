"""validate: the registered MOCK bars and REPORT rows (BARS.md 2 and 3) and the exit codes. Owner: aryan.

`python -m deliverytrack validate --synthetic [--seed-set K] [--json PATH]` builds the MOCK worlds on validate seed
set K (0 is the registered run), runs the estimator on `Inputs` only, scores the rows against `Truth`, and prints one
line per check: id, PASS / FAIL / REPORT / NOT RUN, [MOCK], what it checks, the value, its 95% interval and the bar.
A PASS whose 95% bootstrap interval (resampling deliveries, BOOT_N resamples, BOOT_SEED) crosses its bar says
MARGINAL (BARS.md 2). Every value is MOCK; every planted size is ASSUMED; times are TIMING.

`--real` prints NOT RUN for every bar and exits 3: no real recording or hand-clicked truth exists.

Pairing: a row pairs with a delivery one to one, nearest first, when its pitch instant on the video clock is within
MATCH_S (50 ms) of the truth's. A delivery that pitches in view and has no paired row is a miss (C1) and, where a
bar's population holds it, a failure (C6, C6s). The four settings share one set of candidates (run.analyse).

G2, as read here (BARS.md's title says the list world must not be kinder than pixels, its text that the detector
must not be better than the list world): on the pixel windows the list world's find rate and centroid SD must each
lie inside the detector's own 95% interval (resampling pitches). Both directions are checked and the line says which
one fails; this reading was written before any validate run.
"""

from __future__ import annotations

import math
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import core
from . import detect as dt
from . import events as evm
from . import fit as ft
from . import io as dio
from . import link as lk
from . import pitch as pt
from . import run
from . import synth as sy
from . import uncert as uc

# Sizes of the registered run (BARS.md 4: at least 300 validate deliveries, 6 per session; G2 at least 60 pitches).
SIZES = {"verdict": 50, "fps120": 50, "mismatch": 20, "windows": 60}
SKIPS = (
    "a real picture: colour, compression, shadows, a red ball, a ball over a crease; the list world's laws come from "
    "the package's own detector on its own rendered windows",
    "a waveform: echoes, wind, two sounds on top of each other, the onset finder itself",
    "a real arm: the planted whip is the knock shape the watch code was built for",
    "players are boxes; no bat, pads, arms or clothes make blobs, so the drop rule's cost is tested, not its benefit",
    "the camera is a perfect pinhole and never moves within a session",
    "the flight family holds the truth's except the swing law (a ramp the estimator does not assume) and the bounce "
    "law (the restitution falls with speed; the estimator's does not)",
)
NAN = float("nan")


# ---- lines --------------------------------------------------------------------------------------------------------

def _fmt(x: Any, nd: int = 2) -> str:
    if x is None:
        return "none"
    if isinstance(x, (float, np.floating)):
        return "nan" if not math.isfinite(float(x)) else f"{float(x):.{nd}f}"
    return str(x)


def line(cid: str, status: str, what: str, value: str, bar: str = "", label: str = core.MOCK,
         marginal: bool = False, num: float | None = None, ci: tuple[float, float] | None = None) -> dict[str, Any]:
    return {"id": cid, "status": status, "marginal": marginal, "label": label, "what": what, "value": value,
            "bar": bar, "number": num, "interval": list(ci) if ci is not None else None}


def report(cid: str, what: str, value: str, label: str = core.MOCK) -> dict[str, Any]:
    return line(cid, core.REPORT, what, value, "", label)


def print_line(ln: dict[str, Any]) -> None:
    st = ln["status"] + (" MARGINAL" if ln["marginal"] else "")
    bar = f"  (bar: {ln['bar']})" if ln["bar"] else ""
    print(f"{ln['id']:<6} {st:<14} [{ln['label']}] {ln['what']}: {ln['value']}{bar}", flush=True)


# ---- the bootstrap ------------------------------------------------------------------------------------------------

def boot(n: int, stat: Callable[[np.ndarray], float], seed: int = core.BOOT_SEED, reps: int = core.BOOT_N
         ) -> tuple[float, float, float]:
    """(value, low, high): stat on all n items and its 95% percentile interval over reps resamples of the items."""
    if n == 0:
        return NAN, NAN, NAN
    full = float(stat(np.arange(n)))
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(reps)], float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return full, NAN, NAN
    return full, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def bar_min(cid: str, what: str, flags: np.ndarray, bar: float, n_text: str = "") -> dict[str, Any]:
    """An 'at least' share: flags (bool per item)."""
    f = np.asarray(flags, float)
    v, lo, hi = boot(len(f), lambda i: float(np.mean(f[i])))
    ok = math.isfinite(v) and v >= bar
    txt = f"{100 * v:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]" + (f" ({n_text})" if n_text else "")
    return line(cid, core.PASS if ok else core.FAIL, what, txt, f"at least {100 * bar:.0f}%",
                marginal=ok and core.crosses_min(lo, bar), num=v, ci=(lo, hi))


def bar_max_share(cid: str, what: str, flags: np.ndarray, bar: float, n_text: str = "") -> dict[str, Any]:
    f = np.asarray(flags, float)
    v, lo, hi = boot(len(f), lambda i: float(np.mean(f[i])))
    ok = math.isfinite(v) and v <= bar
    txt = f"{100 * v:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]" + (f" ({n_text})" if n_text else "")
    return line(cid, core.PASS if ok else core.FAIL, what, txt, f"at most {100 * bar:.0f}%",
                marginal=ok and core.crosses_max(hi, bar), num=v, ci=(lo, hi))


def bar_max_pct(cid: str, what: str, vals: np.ndarray, q: float, bar: float, unit: str, n_text: str = ""
                ) -> dict[str, Any]:
    x = np.asarray(vals, float)
    v, lo, hi = boot(len(x), lambda i: float(np.percentile(x[i], q)))
    ok = math.isfinite(v) and v <= bar
    txt = f"{v:.2f} {unit} [{lo:.2f}, {hi:.2f}]" + (f" ({n_text})" if n_text else "")
    return line(cid, core.PASS if ok else core.FAIL, what, txt, f"at most {bar:g} {unit}",
                marginal=ok and core.crosses_max(hi, bar), num=v, ci=(lo, hi))


# ---- scoring ------------------------------------------------------------------------------------------------------

def match_rows(rows: list[dict[str, Any]], truth: Any) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """Rows with a pitching point paired with deliveries one to one, nearest first, within MATCH_S on the video
    clock. Returns {delivery index: row} and the rows with a pitching point."""
    rp = [r for r in rows if r.get("t_video_s") is not None]
    tv = [d.t_pitch - truth.d_clip for d in truth.deliveries]
    pairs = sorted((abs(float(r["t_video_s"]) - t), k, j) for k, r in enumerate(rp) for j, t in enumerate(tv))
    ur, ud, out = set(), set(), {}
    for gap, k, j in pairs:
        if gap > core.MATCH_S:
            break
        if k in ur or j in ud:
            continue
        ur.add(k)
        ud.add(j)
        out[j] = rp[k]
    return out, rp


def records(rows: list[dict[str, Any]], inputs: Any, truth: Any, si: int) -> tuple[list[dict[str, Any]],
                                                                                   list[dict[str, Any]]]:
    """Per delivery: truth flags and, when paired, the row's errors; and per reported pitching point: whether it is
    within C1F_NEAR_M of a true touch-down."""
    m, rp = match_rows(rows, truth)
    recs = []
    for j, (d, sf) in enumerate(zip(truth.deliveries, truth.seen)):
        r = m.get(j)
        rec: dict[str, Any] = {"s": si, "j": j, "kind": d.kind, "in_view": bool(sf["in_view"]),
                               "release_seen": bool(sf["release_seen"]), "x": float(d.p_pitch[0]),
                               "y": float(d.p_pitch[1]), "speed": float(d.speed_kph), "contact": d.contact,
                               "t_contact": d.t_contact, "nets": truth.nets, "marks": truth.marks,
                               "found": r is not None, "anchored": False, "batter": inputs.batter}
        if r is not None:
            ex, ey = float(r["pitch_x_m"]) - rec["x"], float(r["pitch_y_m"]) - rec["y"]
            C = np.asarray(r["pitch_cov"], float)
            e = np.array([ex, ey])
            rec.update(err=math.hypot(ex, ey), ex=ex, ey=ey, q=_q(e, C), sd_y=float(r["sd_y_m"]),
                       sd_x=float(r["sd_x_m"]), dt_ms=1000.0 * (float(r["t_s"]) - d.t_pitch),
                       call=r["zone_call"], method=r["pitch_method"], anchored=r["release_anchor"] == "watch",
                       dv=float(r["pace_kph"]) - rec["speed"], v_sd=float(r["pace_sd_kph"]),
                       dtr_ms=1000.0 * (float(r["t_release_s"]) - d.t_release), contact_row=r["contact"],
                       t_contact_row=r.get("t_contact_s"))
        recs.append(rec)
    pts = []
    for r in rp:
        near = any(math.hypot(float(r["pitch_x_m"]) - d.p_pitch[0], float(r["pitch_y_m"]) - d.p_pitch[1])
                   <= core.C1F_NEAR_M for d in truth.deliveries)
        pts.append({"s": si, "false": not near})
    return recs, pts


def _q(e: np.ndarray, C: np.ndarray) -> float:
    try:
        return float(e @ np.linalg.solve(C, e))
    except np.linalg.LinAlgError:
        return math.inf


def _speed_pop(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """C6's population: deliveries whose release the tracker saw, or whose row the watch anchored."""
    return [r for r in recs if r["release_seen"] or r.get("anchored")]


def bar_lines(recs: list[dict[str, Any]], pts: list[dict[str, Any]], tag: str = "") -> list[dict[str, Any]]:
    """C1 to C6s for one world and setting (C7, C7m and G2 need two settings or windows)."""
    iv = [r for r in recs if r["in_view"]]
    fd = [r for r in iv if r["found"]]
    out = [bar_min("C1" + tag, "found among deliveries that pitch in view", np.array([r["found"] for r in iv]),
                   core.C1_MIN, f"{len(fd)} of {len(iv)}"),
           bar_max_share("C1f" + tag, f"reported pitching points not within {core.C1F_NEAR_M} m of a true touch-down",
                         np.array([p["false"] for p in pts]), core.C1F_MAX,
                         f"{sum(p['false'] for p in pts)} of {len(pts)}")]
    err = np.array([100 * r["err"] for r in fd])
    out.append(bar_max_pct("C2a" + tag, "pitching point error, median", err, 50, core.C2A_MAX_CM, "cm",
                           f"{len(fd)} found"))
    out.append(bar_max_pct("C2b" + tag, "pitching point error, 90th percentile", err, 90, core.C2B_MAX_CM, "cm"))
    out.append(bar_min("C3" + tag, "truth inside the row's own 2 SD ellipse", np.array([r["q"] <= core.C3_CHI2
                                                                                        for r in fd]), core.C3_MIN))
    edge = [r for r in fd if min(abs(r["y"] - pt.GOOD_FROM_M), abs(r["y"] - pt.GOOD_TO_M)) <= core.C4_EDGE_M]
    called = [r for r in edge if r["call"] in ("in", "out")]
    wrong = np.array([(r["call"] == "in") != (pt.GOOD_FROM_M <= r["y"] <= pt.GOOD_TO_M) for r in called])
    out.append(bar_max_share("C4w" + tag, f"truth within {100 * core.C4_EDGE_M:.0f} cm of a good-length edge: wrong "
                             "among those called", wrong, core.C4_WRONG_MAX, f"{int(wrong.sum())} of {len(called)}"))
    out.append(bar_max_share("C4u" + tag, "... too close to call", np.array([r["call"] == "unsure" for r in edge]),
                             core.C4_UNSURE_MAX, f"{sum(r['call'] == 'unsure' for r in edge)} of {len(edge)}"))
    out.append(bar_min("C5" + tag, f"pitch instant within {core.C5_MS:g} ms", np.array([abs(r["dt_ms"]) <= core.C5_MS
                                                                                         for r in fd]), core.C5_MIN))
    sp = _speed_pop(recs)
    out.append(bar_min("C6" + tag, f"release speed within {core.C6_KPH:g} km/h (release seen or anchored; no row is "
                       "a miss)", np.array([r["found"] and abs(r["dv"]) <= core.C6_KPH for r in sp]), core.C6_MIN,
                       f"{len(sp)} deliveries"))
    out.append(bar_min("C6s" + tag, "truth inside the row's 2 SD speed interval",
                       np.array([r["found"] and abs(r["dv"]) <= core.C6S_K * r["v_sd"] for r in sp]), core.C6S_MIN))
    return out


def paired_speed(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """|speed error| in settings a and b for deliveries with a speed in both (same order)."""
    ea, eb = [], []
    for ra, rb in zip(a, b):
        if ra["found"] and rb["found"]:
            ea.append(abs(ra["dv"]))
            eb.append(abs(rb["dv"]))
    return np.array(ea), np.array(eb)


def p90_diff(on: np.ndarray, off: np.ndarray) -> tuple[float, float, float]:
    """P90(off) - P90(on), paired deliveries resampled together."""
    return boot(len(on), lambda i: float(np.percentile(off[i], core.C7_PCT) - np.percentile(on[i], core.C7_PCT)))


def g2_lines(wins: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """G2 by the reading in this module's docstring: the list world's find rate and centroid SD inside the
    detector's 95% intervals (resampling pitches)."""
    W = [w for w in wins if w["frames"]]
    n = len(W)
    rd: dict[str, Any] = {"n_pitches": n, "n_frames": int(sum(len(w["frames"]) for w in W))}
    if n == 0:
        return line("G2", core.FAIL, "the list world is not kinder than pixels (and the detector not better)",
                    "no windows"), rd

    def det_find(i: np.ndarray) -> float:
        F = [f for k in i for f in W[k]["frames"]]
        return float(np.mean([f["found"] for f in F])) if F else NAN

    def det_sd(i: np.ndarray) -> float:
        # the root mean square of the centroid errors about zero (bias included), both axes: the statistic the list
        # law's SD was fitted to (maximum likelihood, zero mean), and what the list world plants (zero-mean, SD sig)
        E = np.array([f["err"] for k in i for f in W[k]["frames"] if f["err"] is not None]).reshape(-1, 2)
        if len(E) < 3:
            return NAN
        return float(np.sqrt(np.mean(E ** 2)))

    allF = [f for w in W for f in w["frames"]]
    list_find = float(np.mean([f["list_found"] for f in allF]))
    list_p = float(np.mean([f["p"] for f in allF]))
    list_sd = float(np.sqrt(np.mean([f["sig"] ** 2 for f in allF])))
    fv, flo, fhi = boot(n, det_find)
    sv, slo, shi = boot(n, det_sd)
    find_ok = flo <= list_find <= fhi
    sd_ok = slo <= list_sd <= shi
    why = []
    if not find_ok:
        why.append("the list world finds " + ("more (kinder)" if list_find > fhi else "less (the detector better)"))
    if not sd_ok:
        why.append("the list world's SD is " + ("smaller (kinder)" if list_sd < slo else "larger (the detector "
                                                                                             "better)"))
    rd.update(det_find=fv, det_find_ci=(flo, fhi), list_find=list_find, list_p=list_p, det_sd_px=sv,
              det_sd_ci=(slo, shi), list_sd_px=list_sd)
    txt = (f"find: detector {100 * fv:.1f}% [{100 * flo:.1f}, {100 * fhi:.1f}], list world {100 * list_find:.1f}% "
           f"(planted p {100 * list_p:.1f}%); centroid SD: detector {sv:.3f} px [{slo:.3f}, {shi:.3f}], list world "
           f"{list_sd:.3f} px; {n} pitches, {rd['n_frames']} frames" + (f"; {', '.join(why)}" if why else ""))
    return line("G2", core.PASS if (find_ok and sd_ok) else core.FAIL,
                "pixel windows: the list world's find rate and centroid SD inside the detector's 95% intervals", txt,
                "both inside, both directions", num=None), rd


# ---- REPORT rows ---------------------------------------------------------------------------------------------------

def _med(x: list[float] | np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(np.median(x)) if len(x) else NAN


def _p90(x: list[float] | np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(np.percentile(x, 90)) if len(x) else NAN


def _pct(flags: list[bool]) -> str:
    return _fmt(100 * float(np.mean(flags)) if len(flags) else NAN, 1)


def report_lines(R: dict[str, list[dict[str, Any]]], R120: dict[str, list[dict[str, Any]]] | None,
                 emit: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    on, off = R["all on"], R["both off"]
    fd = [r for r in on if r["in_view"] and r["found"]]
    parts = []
    for name, lo, hi in pt.LENGTH_BANDS:
        b = [r for r in fd if lo <= r["y"] < hi]
        parts.append(f"{name} ({lo:g} to {hi:g} m) n {len(b)}: length {_fmt(100 * _med([abs(r['ey']) for r in b]), 1)}"
                     f" / {_fmt(100 * _p90([abs(r['ey']) for r in b]), 1)} cm, line "
                     f"{_fmt(100 * _med([abs(r['ex']) for r in b]), 1)} / "
                     f"{_fmt(100 * _p90([abs(r['ex']) for r in b]), 1)} cm")
    emit(report("R1", "length and line error by band, median / 90th percentile (all on)", "; ".join(parts)))
    good = [r for r in fd if pt.GOOD_FROM_M <= r["y"] <= pt.GOOD_TO_M]
    med_sd = _med([r["sd_y"] for r in good])
    mk = [r["sd_y"] for r in good if r["marks"]]
    nm = [r["sd_y"] for r in good if not r["marks"]]
    out["length_sd_good_m"] = med_sd
    emit(report("R2", "median one-SD length uncertainty at a good length (PREDICTED by the row's own covariance; "
                "bowltarget's hand-click PREDICTED 0.12 m)",
                f"{_fmt(med_sd, 3)} m (n {len(good)}); sessions with tape marks {_fmt(_med(mk), 3)} m (n {len(mk)}), "
                f"without {_fmt(_med(nm), 3)} m (n {len(nm)})"))
    fo = [r for r in off if r["in_view"] and r["found"]]
    emit(report("R4", "pitching point error with sound and watch off (median / 90th percentile)",
                f"{_fmt(100 * _med([r['err'] for r in fo]), 1)} / {_fmt(100 * _p90([r['err'] for r in fo]), 1)} cm "
                f"(n {len(fo)}); all on {_fmt(100 * _med([r['err'] for r in fd]), 1)} / "
                f"{_fmt(100 * _p90([r['err'] for r in fd]), 1)} cm"))
    parts = []
    for nm_ in ("all on", "sound off", "watch off", "both off"):
        rr = [r for r in R[nm_] if r["found"]]
        parts.append(f"{nm_}: median |error| {_fmt(_med([abs(r['dtr_ms']) for r in rr]), 1)} ms, 90th "
                     f"{_fmt(_p90([abs(r['dtr_ms']) for r in rr]), 1)} ms, anchored by the watch "
                     f"{sum(r['anchored'] for r in rr)} of {len(rr)}")
    emit(report("R5", "release instant error, with and without the watch", "; ".join(parts)))
    parts = []
    for nm_ in ("all on", "sound off", "watch off", "both off"):
        rr = [r for r in R[nm_] if r["found"] and r["in_view"]]
        parts.append(f"{nm_}: within 4 ms {_fmt(100 * float(np.mean([abs(r['dt_ms']) <= 4 for r in rr])), 1)}%, "
                     f"median |error| {_fmt(_med([abs(r['dt_ms']) for r in rr]), 2)} ms")
    emit(report("R6", "pitch instant error with and without sound (audio clock)", "; ".join(parts)))
    parts = []
    for nm_ in ("all on", "sound off"):
        rr = [r for r in R[nm_] if r["found"]]
        bat = [r for r in rr if r["contact"] == "bat"]
        got = [r for r in bat if r["contact_row"] == "bat" and r["t_contact_row"] is not None and
               abs(r["t_contact_row"] - r["t_contact"]) <= core.CONTACT_MATCH_S]
        false = [r for r in rr if r["contact"] == "none" and r["contact_row"] == "bat"]
        unk = [r for r in rr if r["contact_row"] == "unknown"]
        parts.append(f"{nm_}: bat contacts found within 10 ms {len(got)} of {len(bat)}, false bat calls "
                     f"{len(false)} of {sum(r['contact'] == 'none' for r in rr)}, unknown {len(unk)} of {len(rr)}")
    emit(report("R7", "bat contact (truth bat or none; a row's contact bat, none or unknown)", "; ".join(parts)))
    for kind in ("seam", "spin"):
        rk = [r for r in on if r["kind"] == kind]
        iv = [r for r in rk if r["in_view"]]
        f = [r for r in iv if r["found"]]
        sp = _speed_pop(rk)
        emit(report(f"R8{kind[:2]}", f"{kind} alone (all on)",
                    f"deliveries {len(rk)}, in view {len(iv)}, found {_fmt(100 * len(f) / max(len(iv), 1), 1)}%, "
                    f"error median {_fmt(100 * _med([r['err'] for r in f]), 1)} cm, 90th "
                    f"{_fmt(100 * _p90([r['err'] for r in f]), 1)} cm, ellipse {_pct([r['q'] <= 4 for r in f])}%, "
                    f"instant within 4 ms {_pct([abs(r['dt_ms']) <= 4 for r in f])}%, "
                    f"speed within 2 km/h {_pct([r['found'] and abs(r['dv']) <= 2 for r in sp])}% "
                    f"(90th percentile {_fmt(_p90([abs(r['dv']) for r in sp if r['found']]), 2)} km/h)"))
    parts = []
    for mk in (True, False):
        g = [r for r in fd if r["marks"] == mk]
        parts.append(f"{'with' if mk else 'without'} tape marks clicked: n {len(g)}, error median "
                     f"{_fmt(100 * _med([r['err'] for r in g]), 1)} cm, 90th "
                     f"{_fmt(100 * _p90([r['err'] for r in g]), 1)} cm, ellipse {_pct([r['q'] <= 4 for r in g])}%")
    emit(report("R10", "pitching point by the pitch map (all on)", "; ".join(parts)))
    parts = []
    for nm_ in ("all on", "sound off", "watch off", "both off"):
        sp = [r for r in _speed_pop(R[nm_]) if r["found"]]
        parts.append(f"{nm_} {_fmt(_p90([abs(r['dv']) for r in sp]), 2)} "
                     f"(median {_fmt(_med([abs(r['dv']) for r in sp]), 2)})")
    emit(report("R9", "release speed |error|, 90th percentile by setting, km/h", "; ".join(parts)))
    if R120 is not None:
        emit(report("R3", "every bar again at 120 fps (the same truth, sound and watch; the tracker sees every 2nd "
                    "frame): the lines R3.* below", ""))
    return out


# ---- the synthetic run ---------------------------------------------------------------------------------------------

def _seeds(base: int, set_k: int, world: str, n: int) -> list[np.random.SeedSequence]:
    return [core.session_seed(base, set_k, world, i) for i in range(n)]


def frozen_constants() -> dict[str, Any]:
    return {"list_law": dict(sy.LIST_LAW), "detector_sd_law": dict(dt.SD_LAW), "detector_sd_floor_px": dt.SD_FLOOR_PX,
            "COVER_K": uc.COVER_K, "EXTRAP_K": uc.EXTRAP_K, "SPEED_K": uc.SPEED_K, "link_gates": dict(lk.GATES),
            "pitch_rules": {k: getattr(run, k) for k in ("ACCEPT_X_M", "ACCEPT_Y_M", "PITCH_X_M", "PITCH_Y_M", "POST_S",
                                                          "VZ_IN_MAX", "VZ_OUT_MIN", "VY_IN_MAX", "KEEP_MAX",
                                                          "KEEP_MIN", "E_RANGE", "TURN_MAX_DEG", "START_RMS_PX",
                                                          "ONE_SIDE_N", "ONE_SIDE_ARC_S", "EXT_S", "SOUND_GATE_K",
                                                          "CONTACT_T_SD_S")},
            "events": {k: getattr(evm, k) for k in ("PITCH_DELAY_S", "PITCH_DELAY_SD_S", "WHIP_OFFSET_S",
                                                     "WHIP_OFFSET_SD_S", "WHIP_GATE_S", "RELEASE_PIC_SD_S", "BAT_Y_M",
                                                     "VOTE_HALF_S", "VOTE_MIN_EVENTS")},
            "fit": {"release_y": ft.RELEASE_Y, "release_z": ft.RELEASE_Z, "huber": ft.HUBER, "drop_sd": ft.DROP_SD,
                    "h_solve_s": ft.H_SOLVE}}


def _commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(Path(__file__).resolve().parent),
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=str(Path(__file__).resolve().parent),
                               capture_output=True, text=True, timeout=10)
        return out.stdout.strip() + (" (with uncommitted changes in services/deliverytrack)" if dirty.stdout.strip()
                                     else "") if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _world_records(world: sy.World, seeds: list[np.random.SeedSequence], settings: tuple[evm.Switches, ...],
                   T: dict[str, float], key: str, keep: list | None = None) -> tuple[dict[str, list], dict[str, list]]:
    R = {s.name: [] for s in settings}
    P = {s.name: [] for s in settings}
    t_syn = t_est = 0.0
    for i, sd in enumerate(seeds):
        t = time.perf_counter()
        inputs, truth = sy.make_session(world, sd, f"{world.name}-{i}", i)
        t_syn += time.perf_counter() - t
        t = time.perf_counter()
        res = run.analyse(inputs, settings)
        t_est += time.perf_counter() - t
        for s in settings:
            rec, pts = records(res["settings"][s.name]["rows"], inputs, truth, i)
            R[s.name] += rec
            P[s.name] += pts
        if keep is not None:
            keep.append((inputs, truth))
    T[f"{key}: the MOCK world (truth, list world, sound, watch), {len(seeds)} sessions"] = t_syn
    T[f"{key}: the estimator, {len(settings)} settings"] = t_est
    return R, P


def synthetic(set_k: int = 0, json_path: str | None = None, sizes: dict[str, int] | None = None,
              quiet: bool = False, family: str = "validate") -> tuple[int, dict[str, Any]]:
    """The MOCK run. Returns (exit code, payload). family: validate (the command line), dev or test (tuning and the
    package's tests, on their own seeds)."""
    if set_k < 0:
        raise core.InputError("--seed-set must be 0 (the registered run) or more (a hold-out)")
    if json_path is not None:
        dio.check_new(json_path)
    base = core.family_base(family)
    Z = dict(SIZES)
    Z.update(sizes or {})
    lines: list[dict[str, Any]] = []
    T: dict[str, float] = {}
    t_all = time.perf_counter()

    def emit(ln: dict[str, Any]) -> None:
        lines.append(ln)
        if not quiet:
            print_line(ln)

    commit = _commit()
    if not quiet:
        print("deliverytrack validate --synthetic: every value below is MOCK (planted world, no footage); report only. "
              f"{family.capitalize()} seed set {set_k}" +
              (" (the registered run)." if family == "validate" and set_k == 0 else ".") + f" Commit {commit}.")
        print("Planted sizes (all ASSUMED), verdict world | mismatch world:")
        for k, v in asdict(sy.VERDICT).items():
            m = asdict(sy.MISMATCH)[k]
            print(f"  {k}: {v}" + (f" | {m}" if m != v else " | same"))
        print("Frozen tuned constants (development seeds only):")
        for k, v in frozen_constants().items():
            print(f"  {k}: {v}")
        print("What the MOCK skips:")
        for s in SKIPS:
            print(f"  - {s}")
        print(f"Sizes: {Z} (sessions of 6 deliveries; windows in pitches)")
        print()

    names = tuple(s.name for s in evm.SETTINGS)
    keep: list = []
    R, P = _world_records(sy.VERDICT, _seeds(base, set_k, "verdict", Z["verdict"]), evm.SETTINGS, T, "verdict",
                          keep)
    on, off = R["all on"], R["both off"]
    n_del = len(on)
    n_seam = sum(r["kind"] == "seam" for r in on)
    if not quiet:
        print(f"Verdict world: {n_del} deliveries ({n_seam} seam, {n_del - n_seam} spin), "
              f"{sum(r['in_view'] for r in on)} pitch in view, {sum(r['nets'] for r in on)} in the nets, "
              f"{sum(r['batter'] == 'left' for r in on)} to left-hand batters. Settings all on unless named.")
    for ln in bar_lines(on, P["all on"]):
        emit(ln)
    ea, eb = paired_speed(on, off)
    v, lo, hi = p90_diff(ea, eb)
    ok = math.isfinite(lo) and lo > 0
    emit(line("C7", core.PASS if ok else core.FAIL, "sound and watch off (same candidates): 90th percentile speed "
              "error worse (off minus on)", f"{_fmt(v)} km/h [{_fmt(lo)}, {_fmt(hi)}] (on {_fmt(_p90(ea))}, off "
              f"{_fmt(_p90(eb))} km/h, {len(ea)} paired deliveries)" +
              ("" if ok else "; the watch and sound give no speed edge here, Ghost's whole case against Fulltrack"),
              "the 95% interval excludes 0 (above it)", num=v, ci=(lo, hi)))
    t = time.perf_counter()
    RM, _ = _world_records(sy.MISMATCH, _seeds(base, set_k, "mismatch", Z["mismatch"]),
                           (evm.SETTINGS[0], evm.SETTINGS[3]), T, "mismatch")
    ma, mb = paired_speed(RM["all on"], RM["both off"])
    v, lo, hi = boot(len(ma), lambda i: float(np.percentile(ma[i], core.C7_PCT) - np.percentile(mb[i], core.C7_PCT)))
    ok = math.isfinite(v) and v <= core.C7M_MAX_KPH
    emit(line("C7m", core.PASS if ok else core.FAIL, "mismatch world (whip offset and pitch delay 2 SD off the "
              "priors): 90th percentile speed error all on minus both off", f"{_fmt(v)} km/h [{_fmt(lo)}, {_fmt(hi)}] "
              f"(all on {_fmt(_p90(ma))}, both off {_fmt(_p90(mb))} km/h, {len(ma)} paired deliveries)",
              f"at most {core.C7M_MAX_KPH} km/h", marginal=ok and core.crosses_max(hi, core.C7M_MAX_KPH), num=v,
              ci=(lo, hi)))
    # G2: pixel windows round the first in-view pitches of the verdict sessions
    t = time.perf_counter()
    wins = []
    picks = sy.window_pitches(keep, Z["windows"])
    for si, di in picks:
        inputs, truth = keep[si]
        rng = np.random.default_rng(core.session_seed(base, set_k, "windows", 1000 * si + di))
        wins.append(sy.render_window(inputs, truth, di, rng))
    T[f"G2: {len(picks)} pixel windows rendered and detected"] = time.perf_counter() - t
    g2, g2rd = g2_lines(wins)
    emit(g2)
    del keep
    # REPORT rows
    R120 = None
    if Z["fps120"] > 0:
        R120, P120 = _world_records(sy.FPS120, _seeds(base, set_k, "verdict", Z["fps120"]), evm.SETTINGS, T,
                                    "120 fps")
    rep = report_lines(R, R120, emit)
    if R120 is not None:
        for ln in bar_lines(R120["all on"], P120["all on"], tag="@120"):
            ln = dict(ln, id="R3." + ln["id"].replace("@120", ""), status=core.REPORT, marginal=False,
                      what=ln["what"] + f" (bar {ln['bar']}: {ln['status']} at 120 fps)", bar="")
            emit(ln)
        a, b = paired_speed(R120["all on"], R120["both off"])
        v, lo, hi = p90_diff(a, b)
        emit(report("R3.C7", "120 fps: 90th percentile speed error, both off minus all on",
                    f"{_fmt(v)} km/h [{_fmt(lo)}, {_fmt(hi)}] (on {_fmt(_p90(a))}, off {_fmt(_p90(b))})"))
    T["the whole run"] = time.perf_counter() - t_all
    for k, v in T.items():
        emit(line("T", core.REPORT, k, f"{v:.1f} s", label=core.TIMING))
    over = T["the whole run"] > 600.0
    if over and not quiet:
        print("NOTE: the run took longer than 10 minutes; sizes were not cut below BARS.md 4.")
    bars = [ln for ln in lines if ln["status"] in (core.PASS, core.FAIL)]
    code = core.EXIT_PASS if all(ln["status"] == core.PASS for ln in bars) else core.EXIT_FAIL
    payload = {"kind": "validate --synthetic", "label": core.MOCK, "family": family, "seed_set": set_k,
               "commit": commit, "sizes": Z, "deliveries": n_del, "lines": lines, "frozen": frozen_constants(),
               "planted": {"verdict": asdict(sy.VERDICT), "mismatch": asdict(sy.MISMATCH)}, "g2": g2rd,
               "report": rep, "timing_s": T, "exit_code": code, "skips": list(SKIPS)}
    if family == "validate" and json_path is None:
        p = dio.write_json(payload, None, stem=f"validate-set{set_k}")
        payload["written"] = str(p)
        if not quiet:
            print(f"wrote {p}")
    elif json_path is not None:
        p = dio.write_json(payload, json_path)
        payload["written"] = str(p)
    if not quiet:
        n_pass = sum(ln["status"] == core.PASS for ln in bars)
        print(f"{n_pass} of {len(bars)} bars PASS; exit {code}.")
    return code, payload


def real(quiet: bool = False) -> tuple[int, dict[str, Any]]:
    """Every bar on real footage: NOT RUN (no real recording, no hand-clicked truth). Exit 3."""
    lines = [line(c, core.NOT_RUN, "on real footage", "no real cricket recording or hand-clicked truth exists",
                  label="REAL") for c in ("C1", "C1f", "C2a", "C2b", "C3", "C4", "C5", "C6", "C6s", "C7", "C7m", "G2")]
    if not quiet:
        print("deliverytrack validate --real: no real cricket recording or hand-clicked truth exists; every bar is "
              "NOT RUN.")
        for ln in lines:
            print_line(ln)
    return core.EXIT_NOT_RUN, {"kind": "validate --real", "lines": lines, "exit_code": core.EXIT_NOT_RUN}
