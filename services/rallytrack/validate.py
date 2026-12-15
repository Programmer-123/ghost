"""validate: the registered MOCK bars and REPORT rows (SPEC 8.1), the real bars (8.2) and the exit codes. Owner: aryan.

`python -m rallytrack validate --synthetic [--seed-set K] [--json PATH]` builds the MOCK worlds on validate seed set
K (0 is the registered run), runs the estimator on `Inputs` only, scores the rows against `Truth`, and prints one line
per check: id, PASS / FAIL / REPORT / NOT RUN, [MOCK], what it checks, the value and the bar. A PASS close to its
bar says MARGINAL by balltrack's rule. Every value is MOCK; every planted size is ASSUMED; times are TIMING.

`--real` reads hand clicks (rally_marks.yaml, SPEC 8.3) through io.py. Until they exist every real bar is NOT RUN and
the exit code is 3. Exit codes: BARS.md 7 (core.EXIT_*).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from typing import Any

import numpy as np

from . import camera as cm
from . import core
from . import court as ct
from . import detect as dt
from . import events as evm
from . import io as rio
from . import link as lk
from . import run
from . import synth as sy
from . import uncert as uc
from .sport import TENNIS

# Sizes of the registered run (BARS.md 3: verdict at least 60 sessions, mismatch at least 20, windows at least 60
# bounces). The REPORT worlds shrink first when time is short, never these.
SIZES = {"verdict": 60, "subset": 20, "mismatch": 20, "report": 4, "p3_sessions": 4}
HIT_MATCH_S = 0.050  # a reported hit pairs with a true hit within this (REPORT rows H and G1)
H_MS = 5.0
P2_BINS = ((0.0, 4.0), (4.0, 6.0), (6.0, 9.0), (9.0, 99.0))
SKIPS = (
    "a real picture: colour, compression, shadows, glare, a ball part-hidden or over a line in real pixels; the list "
    "world's laws come from the package's own detector on its own rendered windows",
    "a waveform: echoes, wind noise, two sounds on top of each other, the onset finder itself",
    "a real impact on the wrist: the planted knock has the shape the watch code was built for",
    "players are boxes and play on after an out ball; rackets, a second ball and other people are not there",
    "the verdict world's camera is a perfect pinhole and never moves within a session",
    "the estimator's flight family holds the truth's except for spin decay and wind; its bounce law does not",
)
NAN = float("nan")


# ---- lines ------------------------------------------------------------------------------------------------------

def _fmt(x: Any, nd: int = 3) -> str:
    if x is None:
        return "none"
    if isinstance(x, (float, np.floating)):
        return "nan" if not math.isfinite(float(x)) else f"{float(x):.{nd}f}"
    return str(x)


def line(cid: str, status: str, what: str, value: str, bar: str = "", label: str = core.MOCK,
         marginal: bool = False) -> dict[str, Any]:
    return {"id": cid, "status": status, "marginal": marginal, "label": label, "what": what, "value": value,
            "bar": bar}


def bar_min(cid: str, what: str, value: float, bar: float, n_text: str = "", pct: bool = True) -> dict[str, Any]:
    ok = math.isfinite(value) and value >= bar
    v = f"{100 * value:.1f}%" if pct else _fmt(value)
    b = f"at least {100 * bar:.0f}%" if pct else f"at least {bar}"
    return line(cid, core.PASS if ok else core.FAIL, what, v + (f" ({n_text})" if n_text else ""), b,
                marginal=ok and core.near_min(value, bar))


def bar_max(cid: str, what: str, value: float, bar: float, unit: str = "%", n_text: str = "") -> dict[str, Any]:
    ok = math.isfinite(value) and value <= bar
    if unit == "%":
        v, b = f"{100 * value:.1f}%", f"at most {100 * bar:.0f}%"
    else:
        v, b = f"{value:.2f} {unit}", f"at most {bar:.1f} {unit}"
    return line(cid, core.PASS if ok else core.FAIL, what, v + (f" ({n_text})" if n_text else ""), b,
                marginal=ok and core.near_max(value, bar))


def report(cid: str, what: str, value: str, label: str = core.MOCK) -> dict[str, Any]:
    return line(cid, core.REPORT, what, value, "", label)


def print_line(ln: dict[str, Any]) -> None:
    st = ln["status"] + (" MARGINAL" if ln["marginal"] else "")
    bar = f"  (bar: {ln['bar']})" if ln["bar"] else ""
    print(f"{ln['id']:<5} {st:<14} [{ln['label']}] {ln['what']}: {ln['value']}{bar}", flush=True)


# ---- scoring ----------------------------------------------------------------------------------------------------

def match_bounces(rows: list[dict[str, Any]], bounces: list[dict[str, Any]]) -> tuple[dict[int, dict[str, Any]], int,
                                                                                       int]:
    """Reported and true first bounces paired one to one, nearest in time first, within MATCH_S on the video clock.
    Returns {true index: row}, the number reported and the number false (no match among all true first bounces)."""
    rb = [r for r in rows if r.get("t_bounce_video_s") is not None]
    pairs = sorted((abs(float(r["t_bounce_video_s"]) - float(b["t_video"])), k, j)
                   for k, r in enumerate(rb) for j, b in enumerate(bounces))
    used_r: set[int] = set()
    used_b: set[int] = set()
    out = {}
    for d, k, j in pairs:
        if d > core.MATCH_S:
            break
        if k in used_r or j in used_b:
            continue
        used_r.add(k)
        used_b.add(j)
        out[j] = rb[k]
    return out, len(rb), len(rb) - len(used_r)


def bounce_records(rows: list[dict[str, Any]], truth: Any, si: int) -> tuple[list[dict[str, Any]], int, int]:
    m, n_rep, n_false = match_bounces(rows, truth.bounces)
    recs = []
    for j, b in enumerate(truth.bounces):
        r = m.get(j)
        rec = {"s": si, "j": j, "in_view": bool(b["in_view"]), "seen": bool(b["seen"]),
               "near_line": bool(b["near_line"]), "line_group": b["line_group"], "zone": b["zone"], "half": b["half"],
               "in_true": bool(b["in_true"]), "found": r is not None}
        if r is not None:
            ex, ey = float(r["landing_x_m"]) - b["x"], float(r["landing_y_m"]) - b["y"]
            C = np.asarray(r["landing_cov"], float)
            e = np.array([ex, ey])
            try:
                q = float(e @ np.linalg.solve(C, e))
            except np.linalg.LinAlgError:
                q = float("inf")
            rec.update(err=math.hypot(ex, ey), ex=ex, ey=ey, q=q,
                       qx=ex * ex / max(C[0, 0], 1e-12), qy=ey * ey / max(C[1, 1], 1e-12),
                       dt_ms=1000.0 * (float(r["t_bounce_video_s"]) - b["t_video"]), call=r["in_out"],
                       method=r["bounce_method"])
        err = rec.get("err")
        rec["e"] = min(err, core.MISS_CAP_M) if err is not None else core.MISS_CAP_M
        recs.append(rec)
    return recs, n_rep, n_false


def hit_records(rows: list[dict[str, Any]], truth: Any, has_watch: bool) -> list[dict[str, Any]]:
    rh = [r for r in rows if r.get("t_hit_s") is not None]
    pairs = sorted((abs(float(r["t_hit_s"]) - float(h["t"])), k, j) for k, r in enumerate(rh)
                   for j, h in enumerate(truth.hits))
    ur: set[int] = set()
    ub: set[int] = set()
    out = []
    for d, k, j in pairs:
        if d > HIT_MATCH_S:
            break
        if k in ur or j in ub:
            continue
        ur.add(k)
        ub.add(j)
        h = truth.hits[j]
        out.append({"dt_ms": 1000.0 * (float(rh[k]["t_hit_s"]) - float(h["t"])), "hitter": rh[k]["hitter"],
                    "wearer": bool(h["wearer"]), "in_window": bool(h["in_window"]), "has_watch": has_watch})
    return out


def readings(recs: list[dict[str, Any]], n_rep: int, n_false: int) -> dict[str, Any]:
    iv = [r for r in recs if r["in_view"]]
    fd = [r for r in iv if r["found"]]
    nl = [r for r in fd if r["near_line"]]
    called = [r for r in nl if r["call"] in ("in", "out")]
    wrong = [r for r in called if (r["call"] == "in") != r["in_true"]]
    unsure = [r for r in nl if r["call"] == "unsure"]
    err = np.array([r["err"] for r in fd])
    return {"n_in_view": len(iv), "n_found": len(fd), "n_reported": n_rep, "n_false": n_false,
            "n_near_line_found": len(nl), "n_called": len(called), "n_wrong": len(wrong), "n_unsure": len(unsure),
            "B1": len(fd) / len(iv) if iv else NAN, "B1f": n_false / n_rep if n_rep else NAN,
            "B2a": 100 * float(np.percentile(err, 50)) if len(err) else NAN,
            "B2b": 100 * float(np.percentile(err, 90)) if len(err) else NAN,
            "B3": float(np.mean([r["q"] <= core.B3_CHI2 for r in fd])) if fd else NAN,
            "B4a": len(wrong) / len(called) if called else NAN, "B4b": len(unsure) / len(nl) if nl else NAN,
            "B5": float(np.mean([abs(r["dt_ms"]) <= core.B5_MS for r in fd])) if fd else NAN,
            "mean_e_cm": 100 * float(np.mean([r["e"] for r in iv])) if iv else NAN}


def _short(rd: dict[str, Any]) -> str:
    return (f"B1 {_fmt(100 * rd['B1'], 1)}%, B2a {_fmt(rd['B2a'], 2)} cm, B2b {_fmt(rd['B2b'], 2)} cm, B3 "
            f"{_fmt(100 * rd['B3'], 1)}%, B5 {_fmt(100 * rd['B5'], 1)}% (in view {rd['n_in_view']}, found "
            f"{rd['n_found']})")


def boot_intervals(per_session: list[tuple[np.ndarray, np.ndarray]], seed: int = core.BOOT_SEED,
                   n: int = core.BOOT_N) -> dict[str, tuple[float, float, float]]:
    """D50 and D90 (both in cm, setting b minus setting a) with their session-bootstrap 95% intervals."""
    def stat(idx: np.ndarray) -> tuple[float, float]:
        a = np.concatenate([per_session[i][0] for i in idx])
        b = np.concatenate([per_session[i][1] for i in idx])
        return (100 * (float(np.percentile(b, 50)) - float(np.percentile(a, 50))),
                100 * (float(np.percentile(b, 90)) - float(np.percentile(a, 90))))

    k = len(per_session)
    full = stat(np.arange(k))
    rng = np.random.default_rng(seed)
    bs = np.array([stat(rng.integers(0, k, k)) for _ in range(n)])
    lo = np.percentile(bs, 2.5, axis=0)
    hi = np.percentile(bs, 97.5, axis=0)
    return {"D50": (full[0], float(lo[0]), float(hi[0])), "D90": (full[1], float(lo[1]), float(hi[1]))}


def b6_holds(iv: dict[str, tuple[float, float, float]]) -> bool:
    d50, d90 = iv["D50"], iv["D90"]
    above = d50[1] > 0 or d90[1] > 0
    below = d50[2] < 0 or d90[2] < 0
    return above and not below


def g2_readings(windows: list[dict[str, Any]]) -> dict[str, Any]:
    frames = [fr for w in windows for fr in w["frames"]]
    out: dict[str, Any] = {"n_bounces": len(windows), "n_frames": len(frames)}
    if not frames:
        return out
    out["planted_p"] = float(np.mean([fr["p"] for fr in frames]))
    out["det_find"] = float(np.mean([fr["found"] for fr in frames]))
    out["list_found"] = float(np.mean([fr["list_found"] for fr in frames]))
    groups = {}
    for g in ("near", "middle", "far"):
        ws = [w for w in windows if w["group"] == g]
        F = [fr for w in ws for fr in w["frames"]]
        E = np.array([fr["err"] for fr in F if fr["err"] is not None]).reshape(-1, 2)
        sig = np.array([fr["sig"] for fr in F if fr["err"] is not None])
        det = 1.4826 * np.median(np.abs(E - np.median(E, axis=0)), axis=0) if len(E) else np.array([NAN, NAN])
        planted = float(np.sqrt(np.mean(sig ** 2))) if len(sig) else NAN
        groups[g] = {"n_bounces": len(ws), "n_frames": len(F), "n_found": int(len(E)),
                     "det_find": float(np.mean([fr["found"] for fr in F])) if F else NAN,
                     "planted_p": float(np.mean([fr["p"] for fr in F])) if F else NAN,
                     "list_found": float(np.mean([fr["list_found"] for fr in F])) if F else NAN,
                     "det_sd_u": float(det[0]), "det_sd_v": float(det[1]), "planted_sd": planted}
    out["groups"] = groups
    return out


def _true_map(truth: Any, clicks: cm.Clicks) -> cm.CourtMap:
    """The X rows' map: the true camera, with no map covariance."""
    return cm.CourtMap(cam=truth.cam, cov=np.zeros((7, 7)), click_sd_px=0.0, click_sd_basis="the true camera (X rows)",
                       resid_px=np.zeros((0, 2)), line_resid_px=np.zeros(0), n_points=clicks.n_points,
                       n_line_clicks=clicks.n_line_clicks)


def _pixel_inputs(inputs: Any, truth: Any, windows: list[dict[str, Any]]) -> Any:
    """P3: the same session with the ball's list candidates on the windows' scored frames replaced by what the pixel
    detector found there (removed where it found nothing)."""
    from dataclasses import replace

    c = {k: np.asarray(v).copy() for k, v in inputs.cand.items()}
    bf = truth.ball_frames
    drop = []
    add = {k: [] for k in c}
    for w in windows:
        for fr in w["frames"]:
            f = fr["f"]
            ci = int(bf["cand"][f])
            if ci >= 0:
                drop.append(ci)
            if fr["cand"] is not None:
                u, v, area, length = fr["cand"]
                add["f"].append(f)
                add["u"].append(u)
                add["v"].append(v)
                add["area"].append(area)
                add["length"].append(length)
                for k in c:
                    if k not in ("f", "u", "v", "area", "length"):
                        add[k].append(float(np.median(c[k])) if len(c[k]) else 0.0)
    keep = np.ones(len(c["f"]), bool)
    keep[np.asarray(drop, int)] = False
    new = {k: np.concatenate([c[k][keep], np.asarray(add[k], c[k].dtype)]) for k in c}
    order = np.argsort(new["f"], kind="stable")
    new = {k: v[order] for k, v in new.items()}
    return replace(inputs, cand=new)


# ---- the synthetic run ----------------------------------------------------------------------------------------------

def _seeds(base: int, set_k: int, world: str, n: int) -> list[np.random.SeedSequence]:
    return [core.session_seed(base, set_k, world, i) for i in range(n)]


def frozen_constants() -> dict[str, Any]:
    return {"list_law": dict(sy.LIST_LAW), "detector_sd_law": dict(dt.SD_LAW), "detector_sd_floor_px": dt.SD_FLOOR_PX,
            "COVER_K": uc.COVER_K, "EXTRAP_K": uc.EXTRAP_K, "link_gates": dict(lk.GATES),
            "foreign_piece": {"y_m": run.FOREIGN_Y_M, "x_m": run.FOREIGN_X_M, "min_s": run.FOREIGN_MIN_S,
                              "max_rms_sd": run.FOREIGN_MAX_RMS},
            "junctions": {k: getattr(evm, k) for k in ("SAME_SPAN_S", "SAME_MAX_SD", "ONE_SIDE_ARC_S", "ONE_SIDE_N",
                                                        "MIN_EVENT_GAP_S", "MIN_HIT_GAP_S", "BOUNCE_K_MAX",
                                                        "BOUNCE_VZ_MIN", "BOUNCE_TURN_MAX_DEG", "BOUNCE_V_MAX")}}


def synthetic(set_k: int = 0, json_path: str | None = None, sizes: dict[str, int] | None = None,
              quiet: bool = False, family: str = "validate") -> tuple[int, dict[str, Any]]:
    """The MOCK run. Returns (exit code, payload). family: validate (the command line), or dev and test (tuning and
    the package's tests, on their own seeds)."""
    if set_k < 0:
        raise core.InputError("--seed-set must be 0 (the registered run) or more (a hold-out)")
    if json_path is not None:
        rio.check_write(json_path)
    base = core.family_base(family)
    Z = dict(SIZES)
    Z.update(sizes or {})
    sp = TENNIS
    su = sp.surface("hard")
    out_lines: list[dict[str, Any]] = []
    T: dict[str, float] = {}
    t_all = time.perf_counter()

    def emit(ln: dict[str, Any]) -> None:
        out_lines.append(ln)
        if not quiet:
            print_line(ln)

    if not quiet:
        print(f"rallytrack validate --synthetic: every value below is MOCK (planted world, no footage); report only. "
              f"{family.capitalize()} seed set {set_k}" +
              (" (the registered run)." if family == "validate" and set_k == 0 else "."))
        print("Planted sizes (all ASSUMED), verdict world | mismatch world:")
        for k, v in asdict(sy.VERDICT).items():
            m = asdict(sy.MISMATCH)[k]
            print(f"  {k}: {v}" + (f" | {m}" if m != v else " | same"))
        print("REPORT worlds: native 60 fps, 3840 x 2160, all 240 fps frames seen (verdict world otherwise).")
        print("Frozen tuned constants (development seeds only):")
        for k, v in frozen_constants().items():
            print(f"  {k}: {v}")
        print("What the MOCK skips:")
        for s in SKIPS:
            print(f"  - {s}")
        print(f"Sizes: {Z}")
        print()

    # ---- the worlds (truth and list world) ---------------------------------------------------------------------
    t = time.perf_counter()
    V = sy.make_sessions(sy.VERDICT, _seeds(base, set_k, "verdict", Z["verdict"]))
    M = sy.make_sessions(sy.MISMATCH, _seeds(base, set_k, "mismatch", Z["mismatch"]))
    W = {w.name: sy.make_sessions(w, _seeds(base, set_k, w.name, Z["report"]))
         for w in (sy.NATIVE60, sy.UHD, sy.ALL240) if Z["report"] > 0}
    T["truth and list world, every world"] = time.perf_counter() - t

    # ---- the verdict world -----------------------------------------------------------------------------------
    names = [s.name for s in evm.SETTINGS]
    rec_v: dict[str, list] = {n: [] for n in names}
    rep_v = {n: [0, 0] for n in names}
    hits_v: dict[str, list] = {n: [] for n in names}
    clock_v: dict[str, list] = {n: [] for n in names}
    per_sess: dict[str, list] = {n: [] for n in names}
    t_main = t_sub = 0.0
    for si, (inp, tr) in enumerate(V):
        sets = evm.SETTINGS if si < Z["subset"] else (evm.SETTINGS[0], evm.SETTINGS[3])
        t = time.perf_counter()
        res = run.analyse(inp, sp, su, settings=sets)
        dtm = time.perf_counter() - t
        if si < Z["subset"]:
            t_sub += sum(res["settings"][n]["seconds"] for n in ("sound off", "watch off"))
            t_main += dtm - sum(res["settings"][n]["seconds"] for n in ("sound off", "watch off"))
        else:
            t_main += dtm
        for sw in sets:
            rows = res["settings"][sw.name]["rows"]
            recs, nr, nf = bounce_records(rows, tr, si)
            rec_v[sw.name] += recs
            rep_v[sw.name][0] += nr
            rep_v[sw.name][1] += nf
            hits_v[sw.name] += hit_records(rows, tr, inp.watch is not None)
            ck = res["settings"][sw.name]["clock"]
            fitted = res["settings"][sw.name]["diag"]["clock"]["fitted"]
            clock_v[sw.name].append((ck["d_clip"] - tr.scene.d_clip, ck["t_ro"] - tr.scene.t_ro,
                                     ck["invc"] * tr.c_sound - 1.0, fitted))
            per_sess[sw.name].append(np.array([r["e"] for r in recs if r["in_view"]]))
    T["verdict world, all on and both off"] = t_main
    # X rows: the subset again with the true camera
    t = time.perf_counter()
    rec_x, rep_x = [], [0, 0]
    rec_xc = [r for r in rec_v["all on"] if r["s"] < Z["subset"]]
    for si, (inp, tr) in enumerate(V[:Z["subset"]]):
        res = run.analyse(inp, sp, su, settings=(evm.SETTINGS[0],), cmap=_true_map(tr, inp.clicks))
        recs, nr, nf = bounce_records(res["settings"]["all on"]["rows"], tr, si)
        rec_x += recs
        rep_x[0] += nr
        rep_x[1] += nf
    T["subset again: sound off, watch off, the true camera"] = t_sub + time.perf_counter() - t

    # ---- the mismatch world ----------------------------------------------------------------------------------
    t = time.perf_counter()
    rec_m: dict[str, list] = {"all on": [], "both off": []}
    rep_m = {"all on": [0, 0], "both off": [0, 0]}
    for si, (inp, tr) in enumerate(M):
        res = run.analyse(inp, sp, su, settings=(evm.SETTINGS[0], evm.SETTINGS[3]))
        for n in ("all on", "both off"):
            recs, nr, nf = bounce_records(res["settings"][n]["rows"], tr, si)
            rec_m[n] += recs
            rep_m[n][0] += nr
            rep_m[n][1] += nf
    T["mismatch world, two settings"] = time.perf_counter() - t

    # ---- the REPORT worlds ----------------------------------------------------------------------------------
    t = time.perf_counter()
    rd_w = {}
    for wn, sess in W.items():
        recs_w, nr_w, nf_w = [], 0, 0
        for si, (inp, tr) in enumerate(sess):
            res = run.analyse(inp, sp, su, settings=(evm.SETTINGS[0],))
            recs, nr, nf = bounce_records(res["settings"]["all on"]["rows"], tr, si)
            recs_w += recs
            nr_w += nr
            nf_w += nf
        rd_w[wn] = readings(recs_w, nr_w, nf_w)
    T["three REPORT worlds"] = time.perf_counter() - t

    # ---- pixel windows ---------------------------------------------------------------------------------------
    t = time.perf_counter()
    rng_w = np.random.default_rng(core.session_seed(base, set_k, "windows", 0))
    wins = []
    for si, b, g in sy.window_bounces(V, core.G2_PER_GROUP):
        w = sy.render_window(V[si][0], V[si][1], b, rng_w)
        w["group"], w["s"] = g, si
        wins.append(w)
    g2 = g2_readings(wins)
    # P3: the first sessions with windows, solved again with pixel candidates on the windows' frames
    p3 = []
    by_s: dict[int, list] = {}
    for w in wins:
        by_s.setdefault(w["s"], []).append(w)
    for si in sorted(by_s)[:Z["p3_sessions"]]:
        inp, tr = V[si]
        res = run.analyse(_pixel_inputs(inp, tr, by_s[si]), sp, su, settings=(evm.SETTINGS[0],))
        recs_p, _, _ = bounce_records(res["settings"]["all on"]["rows"], tr, si)
        recs_l = {r["j"]: r for r in rec_v["all on"] if r["s"] == si}
        want = {int(next(j for j, bb in enumerate(tr.bounces) if bb is w["bounce"])) for w in by_s[si]}
        for r in recs_p:
            if r["j"] in want:
                p3.append((recs_l[r["j"]].get("err"), r.get("err")))
    T["pixel windows (render, detect, P3)"] = time.perf_counter() - t

    # ---- the bars ----------------------------------------------------------------------------------------------
    t = time.perf_counter()
    rd = readings(rec_v["all on"], *rep_v["all on"])
    few_view = rd["n_in_view"] < core.MIN_IN_VIEW
    few_nl = rd["n_near_line_found"] < core.MIN_NEAR_LINE_FOUND
    few = f"too few: {rd['n_in_view']} in-view first bounces (need {core.MIN_IN_VIEW})"
    few_nl_txt = f"too few: {rd['n_near_line_found']} near-line found (need {core.MIN_NEAR_LINE_FOUND})"

    def gate(ln: dict[str, Any], short: bool, why: str) -> dict[str, Any]:
        if short:
            ln.update(status=core.FAIL, marginal=False, value=ln["value"] + f"; {why}")
        return ln

    nv = f"{rd['n_found']} of {rd['n_in_view']} in view"
    emit(gate(bar_min("B1", "found / in view (first bounces)", rd["B1"], core.B1_MIN, nv), few_view, few))
    emit(gate(bar_max("B1f", "false bounces / reported first bounces", rd["B1f"], core.B1F_MAX,
                      n_text=f"{rd['n_false']} of {rd['n_reported']}"), few_view, few))
    emit(gate(bar_max("B2a", "median landing error, found in-view", rd["B2a"], core.B2A_MAX_CM, "cm"), few_view, few))
    emit(gate(bar_max("B2b", "90th percentile of the landing error", rd["B2b"], core.B2B_MAX_CM, "cm"), few_view, few))
    emit(gate(bar_min("B3", "true point inside the row's own 2 SD ellipse", rd["B3"], core.B3_MIN), few_view, few))
    if rd["n_called"] < core.B4A_MIN_CALLED:
        emit(line("B4a", core.NOT_RUN, "near-line: wrong / called",
                  f"{rd['n_called']} called near-line bounces (needs {core.B4A_MIN_CALLED}); the run is not a pass",
                  f"at most {100 * core.B4A_MAX:.0f}%"))
    else:
        emit(gate(bar_max("B4a", "near-line: wrong / called", rd["B4a"], core.B4A_MAX,
                          n_text=f"{rd['n_wrong']} of {rd['n_called']}"), few_nl, few_nl_txt))
    emit(gate(bar_max("B4b", "near-line: unsure / near-line found", rd["B4b"], core.B4B_MAX,
                      n_text=f"{rd['n_unsure']} of {rd['n_near_line_found']}"), few_nl, few_nl_txt))
    emit(gate(bar_min("B5", f"touch-down instant within {core.B5_MS:.1f} ms, video clock", rd["B5"], core.B5_MIN),
              few_view, few))
    # B6: both off against all on, the session bootstrap
    pairs = list(zip(per_sess["all on"], per_sess["both off"]))
    iv6 = boot_intervals(pairs)
    holds = b6_holds(iv6)
    v6 = (f"D50 {iv6['D50'][0]:+.2f} cm [{iv6['D50'][1]:+.2f}, {iv6['D50'][2]:+.2f}], D90 {iv6['D90'][0]:+.2f} cm "
          f"[{iv6['D90'][1]:+.2f}, {iv6['D90'][2]:+.2f}] (95% session bootstrap, {core.BOOT_N} resamples)")
    emit(gate(line("B6", core.PASS if holds else core.FAIL, "with sound and watch off, B2 is worse", v6,
                   "one interval wholly above 0 and neither wholly below"), few_view, few))
    # B6m: the mismatch world
    ea = {(r["s"], r["j"]): r["e"] for r in rec_m["all on"] if r["in_view"]}
    eb = {(r["s"], r["j"]): r["e"] for r in rec_m["both off"] if r["in_view"]}
    d6m = 100 * float(np.mean([ea[k] - eb[k] for k in ea])) if ea else NAN
    emit(bar_max("B6m", "mismatch world: mean(e all on - e both off), in-view", d6m, core.B6M_MAX_CM, "cm",
                 n_text=f"{len(ea)} in view"))
    # G1
    hw = [h for h in hits_v["all on"] if h["has_watch"] and h["in_window"]]
    named = [h for h in hw if h["hitter"] in ("wearer", "other")]
    right = [h for h in named if (h["hitter"] == "wearer") == h["wearer"]]
    unknown = [h for h in hw if h["hitter"] == "unknown"]
    g1 = len(right) / len(named) if named else NAN
    unk = len(unknown) / len(hw) if hw else NAN
    g1ok = math.isfinite(g1) and g1 >= core.G1_MIN and math.isfinite(unk) and unk <= core.G1_UNKNOWN_MAX
    emit(line("G1", core.PASS if g1ok else core.FAIL, "hitter right / hits named wearer or other (watch window)",
              f"{_fmt(100 * g1, 1)}% ({len(right)} of {len(named)}); unknown {_fmt(100 * unk, 1)}% of {len(hw)}",
              f"at least {100 * core.G1_MIN:.0f}%, unknown at most {100 * core.G1_UNKNOWN_MAX:.0f}%",
              marginal=g1ok and (core.near_min(g1, core.G1_MIN) or core.near_max(unk, core.G1_UNKNOWN_MAX))))
    # G2
    gr = g2.get("groups", {})
    enough = all(gr.get(g, {}).get("n_bounces", 0) >= core.G2_PER_GROUP for g in ("near", "middle", "far"))
    a_ok = enough and g2.get("planted_p", NAN) <= g2.get("det_find", NAN) + core.G2A_POINTS
    b_ok = enough and all(gr[g]["planted_sd"] >= core.G2B_RATIO * max(gr[g]["det_sd_u"], gr[g]["det_sd_v"])
                          for g in ("near", "middle", "far"))
    gtxt = (f"(a) planted find {_fmt(100 * g2.get('planted_p', NAN), 1)}% vs detector "
            f"{_fmt(100 * g2.get('det_find', NAN), 1)}% + {100 * core.G2A_POINTS:.0f}: {'holds' if a_ok else 'fails'}; "
            "(b) planted SD / detector SD (u, v): " +
            ", ".join(f"{g} {_fmt(gr[g]['planted_sd'])}/({_fmt(gr[g]['det_sd_u'])}, {_fmt(gr[g]['det_sd_v'])})"
                      for g in ("near", "middle", "far") if g in gr) + f": {'holds' if b_ok else 'fails'}; "
            f"{g2['n_bounces']} bounces, {g2['n_frames']} frames")
    emit(line("G2", core.PASS if (a_ok and b_ok) else core.FAIL, "the list world is not kinder than pixels", gtxt,
              f"(a) at most +{100 * core.G2A_POINTS:.0f} points; (b) at least {core.G2B_RATIO} x, each group and axis"))
    T["scoring and bars"] = time.perf_counter() - t

    # ---- REPORT rows ------------------------------------------------------------------------------------------
    t = time.perf_counter()
    for row in cm.map_table(cm.design_map()):
        emit(report("D", f"section 2, {row['place']}",
                    f"{row['depth_m']:.1f} m from lens, ball {row['ball_px']:.1f} px, 1 px = "
                    f"{row['along_cm_per_px']:.1f} cm along / {row['across_cm_per_px']:.1f} cm across, 1 cm of height "
                    f"reads {row['cm_height_reads_cm']:.1f} cm, map SD along {row['map_sd_along_cm']:.1f} cm",
                    core.PREDICTED))
    allon = rec_v["all on"]
    for nm, sel in (("seen", lambda r: r["seen"]), ("not seen", lambda r: not r["seen"])):
        sub = [r for r in allon if sel(r)]
        emit(report("S", f"bars on in-view bounces {nm}", _short(readings(sub, 0, 0))))
    fd = [r for r in allon if r["in_view"] and r["found"]]
    for zn in ("near half", "far service boxes", "far back court"):
        z = [r for r in fd if r["zone"] == zn]
        if z:
            e = np.array([r["err"] for r in z])
            emit(report("Z", f"zone {zn}", f"B2a {100 * np.median(e):.2f} cm, B2b {100 * np.percentile(e, 90):.2f} cm, "
                                           f"B3 {100 * np.mean([r['q'] <= 4 for r in z]):.1f}% (n {len(z)})"))
    if fd:
        for ax, k, kq in (("along", "ey", "qy"), ("across", "ex", "qx")):
            e = np.abs(np.array([r[k] for r in fd]))
            emit(report("Z", f"axis {ax}", f"median {100 * np.median(e):.2f} cm, 90th {100 * np.percentile(e, 90):.2f} "
                                          f"cm, within 2 SD {100 * np.mean([r[kq] <= 4 for r in fd]):.1f}%"))
    for half in ("near", "far"):
        h = [r for r in allon if r["half"] == half]
        rh = readings(h, 0, 0)
        emit(report("HALF", f"{half} half (BARS.md 8)", f"B2a {_fmt(rh['B2a'], 2)} cm, B2b {_fmt(rh['B2b'], 2)} cm, "
                                                        f"B4b {_fmt(100 * rh['B4b'], 1)}% ({rh['n_unsure']} of "
                                                        f"{rh['n_near_line_found']}), found {rh['n_found']}"))
    for lg in ("sidelines", "near depth lines", "far depth lines"):
        g = [r for r in allon if r["line_group"] == lg]
        rg = readings(g, 0, 0)
        emit(report("L", lg, f"B4a {_fmt(100 * rg['B4a'], 1)}% ({rg['n_wrong']} of {rg['n_called']} called), B4b "
                             f"{_fmt(100 * rg['B4b'], 1)}% ({rg['n_unsure']} of {rg['n_near_line_found']})"))
    for n in names:
        sub = [r for r in rec_v[n] if r["s"] < Z["subset"]]
        rr = readings(sub, 0, 0)
        emit(report("A", f"{n}, first {Z['subset']} sessions", _short(rr) + f", mean e {_fmt(rr['mean_e_cm'], 2)} cm"))
    for meth in ("cusp", "one_side+sound", "one_side", "sound+arc", "arc"):
        k_ = [r for r in fd if r["method"] == meth]
        if k_:
            e = np.array([r["err"] for r in k_])
            emit(report("K", meth, f"n {len(k_)}, median {100 * np.median(e):.2f} cm, within 2 SD "
                                   f"{100 * np.mean([r['q'] <= 4 for r in k_]):.1f}%"))
    emit(report("X", f"clicked camera, first {Z['subset']} sessions", _short(readings(rec_xc, 0, 0))))
    emit(report("X", f"true camera, first {Z['subset']} sessions", _short(readings(rec_x, *rep_x))))
    rm = readings(rec_m["all on"], *rep_m["all on"])
    for cid, key, txt in (("M1", "B1", "found / in view"), ("M1", "B1f", "false / reported"),
                          ("M2", "B2a", "median landing error (cm)"), ("M2", "B2b", "90th percentile (cm)"),
                          ("M3", "B3", "inside 2 SD"), ("M4", "B4a", "near-line wrong / called"),
                          ("M4", "B4b", "near-line unsure"), ("M5", "B5", "touch-down within 4 ms")):
        v = rm[key]
        vs = f"{_fmt(v, 2)} cm" if key.startswith("B2") else f"{_fmt(100 * v, 1)}%"
        emit(report(cid, f"mismatch world, all on: {txt}", vs + f" (in view {rm['n_in_view']})"))
    for wn, rw in rd_w.items():
        emit(report("W", f"{wn} world ({Z['report']} sessions)", _short(rw) + f", B1f {_fmt(100 * rw['B1f'], 1)}%"))
    for n in names:
        hs = hits_v[n]
        sub = " (first {} sessions)".format(Z["subset"]) if n in ("sound off", "watch off") else ""
        if hs:
            emit(report("H", f"hit instants within {H_MS:.0f} ms, {n}{sub}",
                        f"{100 * np.mean([abs(h['dt_ms']) <= H_MS for h in hs]):.1f}% of {len(hs)} matched hits"))
    for n in names:
        cl = np.array([c[:3] for c in clock_v[n]], float)
        if len(cl):
            fitted = sum(1 for c in clock_v[n] if c[3])
            emit(report("C", f"clock numbers, {n}",
                        f"d_clip error median {1000 * np.median(np.abs(cl[:, 0])):.2f} ms (90th "
                        f"{1000 * np.percentile(np.abs(cl[:, 0]), 90):.2f}); T_ro error median "
                        f"{1000 * np.median(np.abs(cl[:, 1])):.2f} ms; 1/c error median "
                        f"{100 * np.median(np.abs(cl[:, 2])):.2f}%; {fitted} of {len(cl)} clips fitted"))
    for g in ("near", "middle", "far"):
        q = gr.get(g)
        if q:
            emit(report("P1", f"pixel windows, {g}", f"detector found {100 * q['det_find']:.1f}% of {q['n_frames']} "
                                                     f"frames; planted chance {100 * q['planted_p']:.1f}%; list world "
                                                     f"found {100 * q['list_found']:.1f}%"))
    F = [fr for w in wins for fr in w["frames"] if fr["err"] is not None]
    for lo, hi in P2_BINS:
        sel = [fr for fr in F if lo <= fr["d"] < hi]
        if len(sel) >= 5:
            E = np.array([fr["err"] for fr in sel])
            det = 1.4826 * np.median(np.abs(E - np.median(E, axis=0)), axis=0)
            pl = float(np.sqrt(np.mean([fr["sig"] ** 2 for fr in sel])))
            emit(report("P2", f"centroid error, ball {lo:.0f} to {hi:.0f} px",
                        f"detector SD u {det[0]:.3f} px, v {det[1]:.3f} px; planted {pl:.3f} px (n {len(sel)})"))
    if p3:
        both = [(a, b) for a, b in p3 if a is not None and b is not None]
        lost = sum(1 for a, b in p3 if a is not None and b is None)
        if both:
            A_ = np.array(both)
            emit(report("P3", "landing error, list candidates against pixel candidates, same bounces",
                        f"median {100 * np.median(A_[:, 0]):.2f} cm (list) vs {100 * np.median(A_[:, 1]):.2f} cm "
                        f"(pixels); median change {100 * np.median(A_[:, 1] - A_[:, 0]):+.2f} cm; {len(both)} "
                        f"bounces, {lost} lost with pixels"))
    # B6 beside-rows
    for n in ("sound off", "watch off"):
        pr = [(a, b) for a, b, s in zip(per_sess["all on"], per_sess[n], range(len(per_sess[n])))]
        if pr:
            ivn = boot_intervals(pr)
            emit(report("B6", f"{n} alone against all on, first {Z['subset']} sessions",
                        f"D50 {ivn['D50'][0]:+.2f} cm [{ivn['D50'][1]:+.2f}, {ivn['D50'][2]:+.2f}], D90 "
                        f"{ivn['D90'][0]:+.2f} cm [{ivn['D90'][1]:+.2f}, {ivn['D90'][2]:+.2f}]"))
    ea_v = np.concatenate(per_sess["all on"]) if per_sess["all on"] else np.zeros(0)
    eb_v = np.concatenate(per_sess["both off"]) if per_sess["both off"] else np.zeros(0)
    if len(ea_v):
        rb_ = readings(rec_v["both off"], *rep_v["both off"])
        emit(report("B6", "paired mean of (e both off - e all on); found share all on, both off",
                    f"{100 * float(np.mean(eb_v - ea_v)):+.2f} cm; {100 * rd['B1']:.1f}%, {100 * rb_['B1']:.1f}%"))
    T["REPORT rows and bootstrap"] = time.perf_counter() - t
    T["total"] = time.perf_counter() - t_all
    for k, v in T.items():
        emit(report("T", k, f"{v:.1f} s", core.TIMING))

    bars = [ln for ln in out_lines if ln["status"] in (core.PASS, core.FAIL, core.NOT_RUN)]
    code = core.EXIT_FAIL if any(ln["status"] != core.PASS for ln in bars) else core.EXIT_PASS
    payload = {"label": core.MOCK, "command": "validate --synthetic", "seed_family": family, "seed_set": set_k,
               "sizes": Z,
               "frozen_constants": frozen_constants(), "lines": out_lines, "exit_code": code,
               "readings": {"all_on": rd, "g2": g2}}
    if not quiet:
        n_pass = sum(1 for ln in bars if ln["status"] == core.PASS)
        print(f"\n{n_pass} of {len(bars)} bars PASS. Exit code {code}. MOCK: a pass shows the mechanism works on the "
              "planted world, not on a court.")
    if json_path is not None:
        p = rio.write_json(payload, json_path)
        if not quiet:
            print(f"wrote {p}")
    return code, payload


# ---- the real run: NOT RUN until hand clicks exist ------------------------------------------------------------------

REAL_IDS = ("R1", "R1f", "R2a", "R2b", "R3", "R4a", "R4b", "R5", "R6")


def real(session: str | None = None, versus: str | None = None, json_path: str | None = None,
         quiet: bool = False) -> tuple[int, dict[str, Any]]:
    """The real bars. With no session, or a session with no rally_marks.yaml, or too few marks: NOT RUN, exit 3."""
    if json_path is not None:
        rio.check_write(json_path)
    out_lines = []
    why = "no session given; hand clicks (rally_marks.yaml, SPEC 8.3) do not exist yet"
    counts = {"marked seen": 0, "found": 0, "called near-line": 0, "near-line found": 0, "near-line with marks": 0}
    if session is not None:
        folder = rio.session_folder(session)
        mp = rio.find_file(folder, rio.MARKS_FILE)
        if mp is None:
            why = f"session {session!r} has no {rio.MARKS_FILE}: hand clicks do not exist yet"
        else:
            marks = rio.read_marks(mp)
            counts["marked seen"] = sum(1 for b in marks["bounces"] if b["seen"])
            counts["near-line with marks"] = sum(1 for b in marks["bounces"] if b["mark_call"] is not None)
            why = (f"{counts['marked seen']} bounces marked seen; the real scorer runs only from "
                   f"{core.REAL_NEEDS['R1'][1]} marked seen, and has never run on real clicks")
            if counts["marked seen"] >= core.REAL_NEEDS["R1"][1]:
                why = ("enough marks, but the real scorer (truth from clicks, BARS.md 6) is not built yet; nothing "
                       "is read as a verdict")
    for rid in REAL_IDS:
        kind, need = core.REAL_NEEDS[rid]
        out_lines.append(line(rid, core.NOT_RUN, f"real bar (needs {need} {kind})",
                              f"{why} (have {counts.get(kind, 0)})", "", "no data"))
    if versus is not None:
        out_lines.append(line("B7", core.NOT_RUN, "head to head with SwingVision",
                              "needs a session filmed by both phones with court marks; none exists", "",
                              "no data"))
    if not quiet:
        print("rallytrack validate --real: report only. Hand-clicked truth is needed; until it exists nothing below "
              "is a verdict.")
        for ln in out_lines:
            print_line(ln)
    ran = [ln for ln in out_lines if ln["status"] in (core.PASS, core.FAIL)]
    if any(ln["status"] == core.FAIL for ln in ran):
        code = core.EXIT_FAIL
    elif any(ln["status"] == core.NOT_RUN for ln in out_lines if ln["id"] in REAL_IDS or versus is not None):
        code = core.EXIT_NOT_RUN
    else:
        code = core.EXIT_PASS
    payload = {"label": "no data (NOT RUN)", "command": "validate --real", "session": session, "lines": out_lines,
               "exit_code": code}
    if json_path is not None:
        rio.write_json(payload, json_path)
    return code, payload
