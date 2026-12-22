"""The real scorer: `validate --real` reads a person's 240 fps clicks and scores the tracker against them (BARS.md 6).
Owner: aryan.

Truth (BARS.md 6): for each bounce marked seen in rally_marks.yaml (SPEC 8.3), the clicked ball centres are split
into the incoming and the outgoing side (the split whose two quadratics in time fit best), a quadratic in time is
fitted to each side's clicks within 0.06 s (u and v), tx is the instant at which the two curves are closest in the
picture, and the touch-down is e tc / (1 + e) before tx (the sport table: 1.93 ms for tennis on a hard court). The
truth pixel is the incoming curve there; the session's own court map (court_clicks.yaml) puts it on the court at
ball-centre height. The truth's own covariance comes from the scatter of the clicks about their quadratics (a
parametric bootstrap through the same steps). A seen bounce whose clicks give fewer than 6 each side within 0.06 s
of tx makes no truth and is counted apart, with the reason.

The tracker runs on frames 0, 4, 8 and so on of each marked clip (run.real_inputs, the registered real path), with
all on and both off (R6). The other three phases are REPORT rows. Reported and marked first bounces pair one to one,
nearest in time first, within 0.050 s on the video clock (validate.match_bounces). Each R row is NOT RUN below its
count (core.REAL_NEEDS). B7 (with --versus) reads svimport's bounces.csv as a file (svimport is not imported).

Truth shares the court map and the contact model with the estimate: a real pass says the tracker agrees with a
person's 240 fps clicks, and nothing about the map or the contact model. A session whose clicks or marks say MOCK, or
whose clip's name starts with MOCK, is scored the same way, every line is labelled MOCK, and it is never a verdict:
the exit code is 3.
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from . import camera as cm
from . import core
from . import court as ct
from . import detect as dt
from . import events as evm
from . import io as rio
from . import run
from . import validate as vd
from .core import InputError
from .sport import TENNIS, Sport, Surface

WINDOW_S = core.REAL_MARKS_WINDOW_S  # clicks within this of tx count (BARS.md 6)
EACH_SIDE = core.REAL_MARKS_EACH_SIDE
SPLIT_MIN = 3  # a quadratic needs at least 3 clicks on a side
SCATTER_MIN_PX = 0.3  # the truth's click scatter is never taken below this (ASSUMED: SPEC 8.3's "good to 0.3 px")
TRUTH_DRAWS = 200  # parametric bootstrap draws for the truth's own covariance
GAP_WARN_PX = 3.0  # the two sides' curves passing further apart than this at their closest is flagged (REPORT)
SV_MATCH_S = 0.10  # a SwingVision shot pairs with a rallytrack hit within this, after the fitted offset (ASSUMED)
SV_MIN_MATCHED = 5  # fewer matched shots: the offset is not fitted and B7 is NOT RUN
SV_COLUMNS = ("bounce_id", "shot_id", "t_shot_s", "landing_x_m", "landing_y_m", "sv_call")
MARKS_GLOB = "rally_marks*.yaml"
REAL_LABEL = "REAL"  # agreement with a person's clicks: neither MEASURED nor PREDICTED, a comparison

# BARS.md 6's bars, numerically the B bars' (a test pins them to the appendix): (kind, value).
REAL_BARS = {"R1": ("min", core.B1_MIN), "R1f": ("max", core.B1F_MAX), "R2a": ("max_cm", core.B2A_MAX_CM),
             "R2b": ("max_cm", core.B2B_MAX_CM), "R3": ("min", core.B3_MIN), "R4a": ("max", core.B4A_MAX),
             "R4b": ("max", core.B4B_MAX), "R5": ("min", core.B5_MIN)}
WHAT = {"R1": "found / marked seen", "R1f": "false bounces / reported, inside the fully marked spans",
        "R2a": "median landing error against truth", "R2b": "90th percentile of the landing error",
        "R3": "truth inside the 2 SD ellipse (landing_cov_track plus the truth's own)",
        "R4a": "near-line: wrong / called", "R4b": "near-line: unsure / near-line found",
        "R5": f"touch-down instant within {core.B5_MS:.1f} ms of truth, video clock",
        "R6": "B6's reading on the same clips: with sound and watch off, R2 is worse (bootstrap over clips)",
        "B7": "head to head with SwingVision on near-line balls with court marks"}


def touchdown_lead_s(surf: Surface) -> float:
    """e tc / (1 + e): how long before tx (the turn in the picture) the touch-down is (BARS.md 6, SPEC 4.5)."""
    return surf.e * surf.tc_s / (1.0 + surf.e)


# ---- the marks files ------------------------------------------------------------------------------------------------

def is_mock(text: str) -> bool:
    return str(text).strip().upper().startswith(core.MOCK)


def _parse_marks(d: dict[str, Any], path: Path) -> dict[str, Any]:
    """rally_marks.yaml as io.read_marks reads it, plus each bounce's optional `frame` (where the person marked it;
    the only instant an unseen bounce has). Used as the whole check only for a MOCK file, which io.read_marks refuses
    because it names a machine; every other file also goes through io.read_marks itself."""
    for key in ("source", "clicked_by", "clip", "fps", "bounces"):
        if key not in d:
            raise InputError(f"{path}: the key {key!r} is missing (SPEC 8.3 shows the file)")
    spans = []
    for s in d.get("spans") or []:
        try:
            a, b = float(s[0]), float(s[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise InputError(f"{path}: a span is [start, end] in seconds") from exc
        if not b > a:
            raise InputError(f"{path}: a span must end after it starts")
        spans.append((a, b))
    if not isinstance(d["bounces"], list):
        raise InputError(f"{path}: bounces is a list")
    out = []
    for i, b in enumerate(d["bounces"]):
        where = f"{path}: bounce {i + 1}"
        if not isinstance(b, dict) or "id" not in b or "seen" not in b:
            raise InputError(f"{where}: each bounce has an id and seen: true or false")
        ball = []
        for q in b.get("ball") or []:
            try:
                ball.append((int(q[0]), float(q[1]), float(q[2])))
            except (TypeError, ValueError, IndexError) as exc:
                raise InputError(f"{where}: a ball click is [frame, u, v]") from exc
        if bool(b["seen"]) and len(ball) < 2 * EACH_SIDE:
            raise InputError(f"{where}: a seen bounce needs at least {EACH_SIDE} clicks each side")
        call = b.get("mark_call")
        if call is not None and call not in rio.MARK_CALLS:
            raise InputError(f"{where}: mark_call is in or out")
        frame = b.get("frame")
        try:
            frame = int(frame) if frame is not None else None
        except (TypeError, ValueError) as exc:
            raise InputError(f"{where}: frame is a frame number") from exc
        out.append({"id": str(b["id"]), "seen": bool(b["seen"]), "ball": ball, "mark_call": call, "frame": frame})
    ids = [b["id"] for b in out]
    if len(set(ids)) != len(ids):
        raise InputError(f"{path}: two bounces share an id")
    try:
        fps = float(d["fps"])
    except (TypeError, ValueError) as exc:
        raise InputError(f"{path}: fps is a number") from exc
    return {"source": str(d["source"]), "clicked_by": str(d["clicked_by"]), "clip": str(d["clip"]), "fps": fps,
            "spans": spans, "bounces": out}


def read_marks_file(path: str | Path) -> dict[str, Any]:
    """One marks file: a person's (through io.read_marks, which refuses a machine's), or a MOCK one (labelled)."""
    p = rio.check_read(path)
    d = rio.read_yaml(p)
    mock = is_mock(d.get("source", "")) or is_mock(d.get("clicked_by", ""))
    if not mock:
        rio.read_marks(p)  # the registered reader: refuses machine words, too few clicks, bad calls
    m = _parse_marks(d, p)
    m.update(mock=mock, path=p)
    return m


def marks_files(folder: Path) -> list[Path]:
    """rally_marks.yaml and rally_marks-<clip>.yaml in the session folder and its phone/ folder (backups, which end
    in .bak-<time>, are not read)."""
    out = []
    for d in (folder, folder / "phone"):
        d = rio.check_read(d)
        if d.is_dir():
            out += sorted(rio.check_read(p) for p in d.glob(MARKS_GLOB) if p.is_file())
    return out


# ---- truth from one bounce's clicks ---------------------------------------------------------------------------------

def _design(t: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones_like(t), t, t * t])


def _sse(t: np.ndarray, uv: np.ndarray) -> float:
    X = _design(t)
    coef, *_ = np.linalg.lstsq(X, uv, rcond=None)
    return float(((uv - X @ coef) ** 2).sum())


def _closest(ci: np.ndarray, co: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    """(tau, distance): where on [lo, hi] the quadratics ci and co (rows: constant, linear, square; columns u, v) are
    closest. The squared distance is a quartic; its turning points are the cubic's real roots."""
    d = ci - co  # (3, 2): a0, a1, a2 of the difference, per axis
    # D(t) = sum_axes (a0 + a1 t + a2 t^2)^2; D'(t) / 2 = sum (a0 + a1 t + a2 t^2)(a1 + 2 a2 t)
    a0, a1, a2 = d[0], d[1], d[2]
    c3 = float((2 * a2 * a2).sum())
    c2 = float((3 * a1 * a2).sum())
    c1 = float((a1 * a1 + 2 * a0 * a2).sum())
    c0 = float((a0 * a1).sum())
    cand = [lo, hi]
    coeffs = np.array([c3, c2, c1, c0])
    nz = np.flatnonzero(np.abs(coeffs) > 1e-18)
    if len(nz):
        for r in np.roots(coeffs[nz[0]:]):
            if abs(r.imag) < 1e-9 and lo <= r.real <= hi:
                cand.append(float(r.real))

    def dist(t: float) -> float:
        x = np.array([1.0, t, t * t])
        return float(np.hypot(*(x @ d)))
    best = min(cand, key=dist)
    return best, dist(best)


def truth_of(ball: list[tuple[int, float, float]], times: np.ndarray, cam: cm.Camera | None, surf: Surface,
             sport: Sport = TENNIS, draws: int = TRUTH_DRAWS, seed: int = 0) -> dict[str, Any]:
    """One bounce's truth from its clicks (module docstring). Returns ok and why; and when the clicks allow it, the
    split, the counts each side within WINDOW_S of tx, tx, the touch-down instant t_video, its pixel, its court point
    and covariance (when cam is given), the click scatter and the closest gap between the two curves."""
    out: dict[str, Any] = {"ok": False, "why": "", "n_clicks": len(ball)}
    times = np.asarray(times, float)
    pts = sorted({int(f): (float(u), float(v)) for f, u, v in ball}.items())
    if len(pts) < len(ball):
        out["why"] = "two clicks on one frame"
        return out
    fr = np.array([p[0] for p in pts], int)
    if len(fr) and (fr.min() < 0 or fr.max() >= len(times)):
        out["why"] = f"a click on frame {int(fr.max())}, past the clip's last frame {len(times) - 1}"
        return out
    if len(fr) < 2 * SPLIT_MIN:
        out["why"] = f"{len(fr)} clicks; the two sides need at least {SPLIT_MIN} each to be split"
        return out
    t_all = times[fr]
    uv_all = np.array([p[1] for p in pts], float)
    t0 = float(np.median(t_all))
    tau = t_all - t0
    k = min(range(SPLIT_MIN, len(fr) - SPLIT_MIN + 1), key=lambda j: _sse(tau[:j], uv_all[:j]) +
            _sse(tau[j:], uv_all[j:]))
    t_split = 0.5 * (tau[k - 1] + tau[k])
    inn = (np.arange(len(fr)) < k) & (t_split - tau <= WINDOW_S)
    outn = (np.arange(len(fr)) >= k) & (tau - t_split <= WINDOW_S)
    out.update(split_frame=int(fr[k]), n_in_window_before=int(inn.sum()), n_in_window_after=int(outn.sum()))
    if inn.sum() < SPLIT_MIN or outn.sum() < SPLIT_MIN:
        out["why"] = f"{int(inn.sum())} clicks before and {int(outn.sum())} after the turn within {WINDOW_S} s"
        return out
    dt_f = float(np.median(np.diff(t_all))) if len(t_all) > 1 else 1.0 / 240.0
    ti, to_ = tau[inn], tau[outn]
    Xi, Xo = _design(ti), _design(to_)
    Pi, Po = np.linalg.pinv(Xi), np.linalg.pinv(Xo)
    lo, hi = float(ti.max() - 2 * dt_f), float(to_.min() + 2 * dt_f)
    lead = touchdown_lead_s(surf)

    def solve(uvi: np.ndarray, uvo: np.ndarray) -> tuple[float, float, np.ndarray]:
        ci, co = Pi @ uvi, Po @ uvo
        tx, gap = _closest(ci, co, lo, hi)
        td = tx - lead
        return tx, gap, np.array([1.0, td, td * td]) @ ci

    uvi0, uvo0 = uv_all[inn], uv_all[outn]
    tx, gap, uv_td = solve(uvi0, uvo0)
    res = np.concatenate([(uvi0 - Xi @ (Pi @ uvi0)).ravel(), (uvo0 - Xo @ (Po @ uvo0)).ravel()])
    dof = max(1, 2 * (len(ti) - 3) + 2 * (len(to_) - 3))
    scatter = float(math.sqrt(float((res ** 2).sum()) / dof)) if dof > 0 else math.nan
    n_before = int(((ti <= tx) & (tx - ti <= WINDOW_S)).sum())
    n_after = int(((to_ >= tx) & (to_ - tx <= WINDOW_S)).sum())
    out.update(tx_video_s=t0 + tx, t_video=t0 + tx - lead, uv=uv_td, gap_px=gap, scatter_px=scatter,
               n_before=n_before, n_after=n_after, lead_ms=1000 * lead)
    if n_before < EACH_SIDE or n_after < EACH_SIDE:
        out["why"] = (f"{n_before} clicks before and {n_after} after the turn within {WINDOW_S} s; truth needs "
                      f"{EACH_SIDE} each side (BARS.md 6)")
        return out
    out["ok"] = True
    if cam is None:
        return out
    r = sport.radius_m
    xy = cam.on_plane(uv_td[None, :], r)[0, :2]
    if not np.all(np.isfinite(xy)):
        out.update(ok=False, why="the court map does not bring the truth pixel down onto the court")
        return out
    s = max(SCATTER_MIN_PX, scatter)
    rng = np.random.default_rng(np.random.SeedSequence([core.BOOT_SEED, int(seed)]))
    got_xy, got_t = [], []
    for _ in range(int(draws)):
        a, _, b = solve(uvi0 + rng.normal(0, s, uvi0.shape), uvo0 + rng.normal(0, s, uvo0.shape))
        got_t.append(a - lead)
        got_xy.append(b)
    XY = cam.on_plane(np.array(got_xy), r)[:, :2]
    XY = XY[np.all(np.isfinite(XY), axis=1)]
    cov = np.cov(XY.T) if len(XY) > 2 else np.full((2, 2), np.nan)
    out.update(x=float(xy[0]), y=float(xy[1]), cov=cov, t_sd_s=float(np.std(got_t)), scatter_used_px=s)
    return out


# ---- the tracker on another phase -----------------------------------------------------------------------------------

def phase_candidates(clip: Any, cam: cm.Camera, seen_fps: float, every: int, phase: int
                     ) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """run.real_candidates on frames phase, phase + every, ... (run's own function reads phase 0 only). The same
    streaming, background and detector; a test checks that phase 0 gives run's own candidates."""
    from collections import deque

    rates = dt.rates(seen_fps)
    half = max(1, rates.frames(dt.BACKGROUND_S / 2.0))
    ball_px = dt.court_ball_px(cam)
    ppm = dt.px_per_m(cam)
    cand: dict[str, list] = {k: [] for k in ("f", "u", "v", "strength", "area", "length", "angle")}
    boxes: dict[str, list] = {k: [] for k in ("f", "u0", "v0", "u1", "v1")}
    nums: list[int] = []
    buf: deque = deque()
    state = {"bg": None, "since": run.BG_EVERY, "next": 0}

    def process(k: int) -> None:
        if state["since"] >= run.BG_EVERY or state["bg"] is None:
            stack = np.stack([b[1] for b in list(buf)[::run.BG_SUB]]).astype(np.float32) / 2.0
            state["bg"] = dt.background(stack)
            state["since"] = 0
        state["since"] += 1
        ch = next(b[1] for b in buf if b[0] == k).astype(np.float32) / 2.0
        diff = ch - state["bg"]
        found = dt.detect(diff, dt.row_noise(diff), ball_px, rates.dt, ppm)
        for name in ("u", "v", "strength", "area", "length", "angle"):
            cand[name] += list(getattr(found, name))
        cand["f"] += [k] * len(found.u)
        for bx in found.boxes:
            boxes["f"].append(k)
            for name, val in zip(("u0", "v0", "u1", "v1"), bx):
                boxes[name].append(float(val))

    k = 0
    for fnos, frames in rio.iter_frames(clip, every=every, phase=phase):
        for fno, img in zip(fnos, frames):
            nums.append(int(fno))
            buf.append((k, np.rint(2.0 * dt.yellowness(img)).astype(np.int16)))
            k += 1
            while len(buf) > 2 * half + 1:
                buf.popleft()
            while state["next"] <= k - 1 - half:
                process(state["next"])
                state["next"] += 1
    while state["next"] < k:
        process(state["next"])
        state["next"] += 1
    as_arr = {name: np.asarray(v, int if name == "f" else float) for name, v in cand.items()}
    bx_arr = {name: np.asarray(v, int if name == "f" else float) for name, v in boxes.items()}
    return np.asarray(nums, int), as_arr, bx_arr


def phase_inputs(inputs0: Any, clip: Path, clock: Any, cam: cm.Camera, phase: int) -> Any:
    """Phase 0's Inputs with another phase's frames and candidates (the same sound, watch and clock fit)."""
    every = max(1, int(round(clock.fps / 60.0)))
    nums, cand, boxes = phase_candidates(clip, cam, clock.fps / every, every, phase)
    if len(nums) < 2:
        raise InputError(f"{clip.name}: fewer than 2 frames at phase {phase}")
    out = replace(inputs0, stamps=clock.t[nums], frame_no=nums, cand=cand, boxes=boxes)
    out.camera_moved = getattr(inputs0, "camera_moved", False)
    out.clicks_other_file = getattr(inputs0, "clicks_other_file", False)
    return out


# ---- scoring one clip -----------------------------------------------------------------------------------------------

def _row_area(row: dict[str, Any] | None, xy: np.ndarray) -> tuple[ct.Area, str]:
    """The true target area: the matched row's shot (a serve's box, else the singles half beyond the net from its
    hitter), or with no row the singles half the truth point is in (a rally shot from the other end)."""
    if row is not None and row.get("is_serve") and row.get("box") in ct.BOXES:
        return ct.AREAS[row["box"]], "the row's serve box"
    if row is not None and row.get("hit_end") in ("near", "far"):
        return ct.target_area(False, row["hit_end"], 0.0), "the row's hitter end"
    half = "far_half" if float(xy[1]) >= ct.NET_Y_M else "near_half"
    return ct.AREAS[half], "no row: the half the truth point is in"


def bounce_records(rows: list[dict[str, Any]], marks: dict[str, Any], truths: list[dict[str, Any]],
                   times: np.ndarray, clip_i: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Every marked bounce with its truth and its matched row (if any), and the R1f counts of the clip."""
    targets = []
    for b, tr in zip(marks["bounces"], truths):
        t = tr.get("t_video")
        if t is None and b.get("frame") is not None and 0 <= b["frame"] < len(times):
            t = float(times[b["frame"]])
        if t is None and b["ball"]:
            fr = [f for f, _, _ in b["ball"] if 0 <= f < len(times)]
            t = float(np.median(times[fr])) if fr else None
        targets.append({"t_video": t if t is not None else math.inf})
    m, n_rep, n_false = vd.match_bounces(rows, targets)
    matched_rows = {id(r) for r in m.values()}
    rb = [r for r in rows if r.get("t_bounce_video_s") is not None]
    in_span = [r for r in rb if any(a <= float(r["t_bounce_video_s"]) <= b for a, b in marks["spans"])]
    span_false = sum(1 for r in in_span if id(r) not in matched_rows)
    recs = []
    for j, (b, tr) in enumerate(zip(marks["bounces"], truths)):
        r = m.get(j)
        rec: dict[str, Any] = {"clip": clip_i, "id": b["id"], "seen": b["seen"], "truth_ok": bool(tr.get("ok")),
                               "why": tr.get("why", ""), "found": r is not None, "mark_call": b["mark_call"],
                               "row": r, "t_truth": tr.get("t_video")}
        if b["seen"] and tr.get("ok"):
            xy = np.array([tr["x"], tr["y"]])
            area, basis = _row_area(r, xy)
            d, edge = ct.painted_edge_distance(xy, area)
            point_in = bool(ct.is_in(xy, area)[0])
            rec.update(x=tr["x"], y=tr["y"], cov_truth=tr["cov"], area=area.name, area_basis=basis,
                       near_line=bool(d[0] <= core.NEAR_LINE_M), line_group=ct.line_group(str(edge[0]), area),
                       in_true=(b["mark_call"] == "in") if b["mark_call"] is not None else point_in,
                       true_call_from="court mark" if b["mark_call"] is not None else "truth point",
                       half="near" if tr["y"] < ct.NET_Y_M else "far")
            if r is not None and r.get("landing_x_m") is not None:
                ex, ey = float(r["landing_x_m"]) - tr["x"], float(r["landing_y_m"]) - tr["y"]
                C = np.asarray(r["landing_cov_track"], float) + np.nan_to_num(np.asarray(tr["cov"], float))
                e = np.array([ex, ey])
                try:
                    q = float(e @ np.linalg.solve(C, e))
                except np.linalg.LinAlgError:
                    q = math.inf
                rec.update(err=math.hypot(ex, ey), ex=ex, ey=ey, q=q, call=r.get("in_out"),
                           call_point=r.get("in_out_point"), method=r.get("bounce_method"),
                           dt_ms=1000.0 * (float(r["t_bounce_video_s"]) - tr["t_video"]))
        recs.append(rec)
    return recs, {"n_reported": n_rep, "n_false_all": n_false, "n_reported_in_spans": len(in_span),
                  "n_false_in_spans": span_false, "has_spans": bool(marks["spans"])}


def readings(recs: list[dict[str, Any]], span_counts: list[dict[str, Any]]) -> dict[str, Any]:
    """The R numbers and the counts each row needs (core.REAL_NEEDS)."""
    seen = [r for r in recs if r["seen"] and r["truth_ok"]]
    fd = [r for r in seen if r["found"] and r.get("err") is not None]
    nl = [r for r in fd if r["near_line"]]
    called = [r for r in nl if r["call"] in ("in", "out")]
    wrong = [r for r in called if (r["call"] == "in") != r["in_true"]]
    unsure = [r for r in nl if r["call"] == "unsure"]
    err = np.array([r["err"] for r in fd])
    n_rep_span = sum(s["n_reported_in_spans"] for s in span_counts)
    n_false_span = sum(s["n_false_in_spans"] for s in span_counts)
    return {"n_marked": len(recs), "n_marked_seen": sum(1 for r in recs if r["seen"]),
            "n_seen_truth": len(seen), "n_seen_no_truth": sum(1 for r in recs if r["seen"] and not r["truth_ok"]),
            "n_found": len(fd), "n_near_line_found": len(nl), "n_called": len(called), "n_wrong": len(wrong),
            "n_unsure": len(unsure), "n_reported_in_spans": n_rep_span, "n_false_in_spans": n_false_span,
            "has_spans": any(s["has_spans"] for s in span_counts),
            "n_near_line_marks": sum(1 for r in seen if r["near_line"] and r["mark_call"] is not None),
            "R1": len(fd) / len(seen) if seen else math.nan,
            "R1f": n_false_span / n_rep_span if n_rep_span else math.nan,
            "R2a": 100 * float(np.percentile(err, 50)) if len(err) else math.nan,
            "R2b": 100 * float(np.percentile(err, 90)) if len(err) else math.nan,
            "R3": float(np.mean([r["q"] <= core.B3_CHI2 for r in fd])) if fd else math.nan,
            "R4a": len(wrong) / len(called) if called else math.nan,
            "R4b": len(unsure) / len(nl) if nl else math.nan,
            "R5": float(np.mean([abs(r["dt_ms"]) <= core.B5_MS for r in fd])) if fd else math.nan}


def miss_inclusive(recs: list[dict[str, Any]]) -> np.ndarray:
    """e for every bounce marked seen with a truth: its landing error, at most 1.00 m; 1.00 m when not found."""
    return np.array([min(r["err"], core.MISS_CAP_M) if r.get("err") is not None else core.MISS_CAP_M
                     for r in recs if r["seen"] and r["truth_ok"]])


# ---- B7: head to head with SwingVision ------------------------------------------------------------------------------

def read_sv_bounces(path: str | Path) -> list[dict[str, Any]]:
    """svimport's bounces.csv (docs/frontier/SVIMPORT.md 5), read as a file: t_shot_s (SwingVision's Video Time),
    the landing in serve/court.py's hitter frame and sv_call. Rows with no t_shot_s are left out."""
    p = rio.check_read(path)
    if not p.is_file():
        raise InputError(f"--versus {path}: no such file (give the bounces.csv that `python -m svimport read` wrote)")
    try:
        with open(p, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            cols = reader.fieldnames or []
            rows = list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise InputError(f"--versus {path}: not a readable CSV ({exc})") from exc
    missing = [c for c in SV_COLUMNS if c not in cols]
    if missing:
        raise InputError(f"--versus {path}: the columns {', '.join(missing)} are missing; give svimport's "
                         "bounces.csv")
    out = []
    for k, r in enumerate(rows):
        t = (r.get("t_shot_s") or "").strip()
        if not t:
            continue
        try:
            ts = float(t)
        except ValueError as exc:
            raise InputError(f"--versus {path}: row {k + 2}: t_shot_s {t!r} is not a number") from exc
        call = (r.get("sv_call") or "").strip().lower()
        out.append({"bounce_id": r.get("bounce_id"), "shot_id": r.get("shot_id"), "t_shot_s": ts,
                    "sv_call": call if call in ("in", "out") else None, "label": r.get("label", ""),
                    "landing_x_m": r.get("landing_x_m"), "landing_y_m": r.get("landing_y_m")})
    return out


def fit_offset(t_ghost: np.ndarray, t_sv: np.ndarray, tol: float = SV_MATCH_S) -> tuple[float | None, int]:
    """The one offset (ghost minus SwingVision) that lines up the most shots within tol: the densest window of all
    pairwise differences, then their median. (None, 0) when there is nothing to fit."""
    if not len(t_ghost) or not len(t_sv):
        return None, 0
    d = np.sort((np.asarray(t_ghost, float)[:, None] - np.asarray(t_sv, float)[None, :]).ravel())
    j = np.searchsorted(d, d + 2 * tol, side="right")
    i = int(np.argmax(j - np.arange(len(d))))
    sel = d[i:j[i]]
    return float(np.median(sel)), int(len(sel))


def pair_shots(t_ghost: np.ndarray, t_sv: np.ndarray, off: float, tol: float = SV_MATCH_S) -> dict[int, int]:
    """Ghost hit index to SwingVision shot index, one to one, nearest first, within tol after the offset."""
    pairs = sorted((abs(float(a) - float(b) - off), i, k) for i, a in enumerate(t_ghost) for k, b in enumerate(t_sv))
    gi: set[int] = set()
    sk: set[int] = set()
    out = {}
    for dd, i, k in pairs:
        if dd > tol:
            break
        if i in gi or k in sk:
            continue
        gi.add(i)
        sk.add(k)
        out[i] = k
    return out


def sign_test_p(b: int, c: int) -> float:
    """Two-sided exact sign test on b against c discordant pairs (p of 0.5 each)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def b7_reading(clip_recs: list[list[dict[str, Any]]], clip_rows: list[list[dict[str, Any]]],
               sv: list[dict[str, Any]]) -> dict[str, Any]:
    """Each clip aligned to SwingVision with its own one offset; then every near-line ball with a court mark is
    called by both: Ghost by in_out_point, SwingVision by sv_call. No call (not found, not matched, or SwingVision's
    unknown) counts as wrong for that system."""
    t_sv = np.array([s["t_shot_s"] for s in sv])
    offsets, balls = [], []
    for ci, (recs, rows) in enumerate(zip(clip_recs, clip_rows)):
        hits = sorted((r for r in rows if r.get("t_hit_s") is not None), key=lambda r: float(r["t_hit_s"]))
        t_g = np.array([float(r["t_hit_s"]) for r in hits])
        off, n_win = fit_offset(t_g, t_sv)
        pairs = pair_shots(t_g, t_sv, off) if off is not None and n_win >= SV_MIN_MATCHED else {}
        offsets.append({"clip": ci, "offset_s": off, "matched": len(pairs), "ghost_hits": len(t_g),
                        "sv_shots": len(t_sv), "fitted": bool(pairs)})
        if not pairs:
            continue
        row_k = {id(r): k for k, r in enumerate(hits)}
        for rec in recs:
            if not (rec["seen"] and rec["truth_ok"] and rec["near_line"] and rec["mark_call"] is not None):
                continue
            g = rec["call_point"] if rec.get("err") is not None else None
            row = rec["row"]
            if row is None or id(row) not in row_k:
                before = [r for r in hits if float(r["t_hit_s"]) < float(rec["t_truth"])]
                row = before[-1] if before else None
            k = pairs.get(row_k[id(row)]) if row is not None else None
            s = sv[k]["sv_call"] if k is not None else None
            balls.append({"id": rec["id"], "truth": rec["mark_call"], "ghost": g, "sv": s,
                          "ghost_wrong": g != rec["mark_call"], "sv_wrong": s != rec["mark_call"]})
    n = len(balls)
    gw = sum(b["ghost_wrong"] for b in balls)
    sw = sum(b["sv_wrong"] for b in balls)
    only_g = sum(b["ghost_wrong"] and not b["sv_wrong"] for b in balls)
    only_s = sum(b["sv_wrong"] and not b["ghost_wrong"] for b in balls)
    p = sign_test_p(only_g, only_s)
    return {"offsets": offsets, "n": n, "ghost_wrong": gw, "sv_wrong": sw, "only_ghost_wrong": only_g,
            "only_sv_wrong": only_s, "p": p, "ghost_no_call": sum(b["ghost"] is None for b in balls),
            "sv_no_call": sum(b["sv"] is None for b in balls),
            "holds": bool(n and gw / n < sw / n and p < 0.05), "balls": balls}


# ---- the lines ------------------------------------------------------------------------------------------------------

def _need(rid: str) -> tuple[str, int]:
    return core.REAL_NEEDS[rid]


def _have(rd: dict[str, Any], kind: str) -> int:
    return {"marked seen": rd["n_seen_truth"], "found": rd["n_found"], "called near-line": rd["n_called"],
            "near-line found": rd["n_near_line_found"], "near-line with marks": rd["n_near_line_marks"]}[kind]


def bar_lines(rd: dict[str, Any], label: str, r6: dict[str, Any] | None) -> list[dict[str, Any]]:
    """R1 to R6, each NOT RUN below its count (BARS.md 6)."""
    out = []
    n_text = {"R1": f"{rd['n_found']} of {rd['n_seen_truth']} marked seen",
              "R1f": f"{rd['n_false_in_spans']} of {rd['n_reported_in_spans']} reported in the spans",
              "R2a": f"{rd['n_found']} found", "R2b": f"{rd['n_found']} found", "R3": f"{rd['n_found']} found",
              "R4a": f"{rd['n_wrong']} of {rd['n_called']} called", "R4b": f"{rd['n_unsure']} of "
              f"{rd['n_near_line_found']} near-line found", "R5": f"{rd['n_found']} found"}
    for rid in vd.REAL_IDS:
        kind, need = _need(rid)
        have = _have(rd, kind)
        if rid == "R6":
            bar = "one interval wholly above 0 and neither wholly below"
            if have < need or r6 is None:
                ln = vd.line(rid, core.NOT_RUN, WHAT[rid], f"below its count: {have} {kind}, needs {need}", bar,
                             label)
            else:
                iv = r6["intervals"]
                val = (f"D50 {iv['D50'][0]:+.2f} cm [{iv['D50'][1]:+.2f}, {iv['D50'][2]:+.2f}], D90 "
                       f"{iv['D90'][0]:+.2f} cm [{iv['D90'][1]:+.2f}, {iv['D90'][2]:+.2f}] ({r6['n_clips']} clips)")
                ln = vd.line(rid, core.PASS if vd.b6_holds(iv) else core.FAIL, WHAT[rid], val, bar, label)
            out.append(ln)
            continue
        kind_bar, bar = REAL_BARS[rid]
        if rid == "R1f" and not rd["has_spans"]:
            out.append(vd.line(rid, core.NOT_RUN, WHAT[rid], "no fully marked spans in the marks file", "", label))
            continue
        if have < need:
            text = ("at least" if kind_bar == "min" else "at most") + (f" {100 * bar:.0f}%" if kind_bar != "max_cm"
                                                                        else f" {bar:.1f} cm")
            out.append(vd.line(rid, core.NOT_RUN, WHAT[rid], f"below its count: {have} {kind}, needs {need}", text,
                               label))
            continue
        v = rd[rid]
        if kind_bar == "min":
            ln = vd.bar_min(rid, WHAT[rid], v, bar, n_text[rid])
        elif kind_bar == "max":
            ln = vd.bar_max(rid, WHAT[rid], v, bar, "%", n_text[rid])
        else:
            ln = vd.bar_max(rid, WHAT[rid], v, bar, "cm", n_text[rid])
        ln["label"] = label
        out.append(ln)
    return out


def b7_line(b7: dict[str, Any] | None, rd: dict[str, Any], label: str, why: str = "") -> dict[str, Any]:
    kind, need = _need("B7")
    bar = "Ghost's wrong share lower and a two-sided sign test p below 0.05"
    if b7 is None:
        return vd.line("B7", core.NOT_RUN, WHAT["B7"], why, bar, label)
    if not any(o["fitted"] for o in b7["offsets"]):
        return vd.line("B7", core.NOT_RUN, WHAT["B7"], f"no clip lined up with SwingVision's shots (fewer than "
                       f"{SV_MIN_MATCHED} within {SV_MATCH_S} s at the best offset)", bar, label)
    if b7["n"] < need:
        return vd.line("B7", core.NOT_RUN, WHAT["B7"], f"below its count: {b7['n']} {kind}, needs {need}", bar,
                       label)
    n = b7["n"]
    val = (f"Ghost wrong {100 * b7['ghost_wrong'] / n:.1f}% ({b7['ghost_wrong']} of {n}, {b7['ghost_no_call']} no "
           f"call), SwingVision wrong {100 * b7['sv_wrong'] / n:.1f}% ({b7['sv_wrong']} of {n}, {b7['sv_no_call']} "
           f"no call); only Ghost wrong {b7['only_ghost_wrong']}, only SwingVision wrong {b7['only_sv_wrong']}, sign "
           f"test p {b7['p']:.3f}; Ghost's own B4 on this session: R4a and R4b above")
    return vd.line("B7", core.PASS if b7["holds"] else core.FAIL, WHAT["B7"], val, bar, label)


def exit_code(lines: list[dict[str, Any]], versus: bool) -> int:
    """BARS.md 7 for --real: 1 when a bar that ran FAILs; else 3 when any of R1 to R6 (or B7 with --versus) is NOT
    RUN; else 0."""
    if any(ln["status"] == core.FAIL for ln in lines):
        return core.EXIT_FAIL
    ids = set(vd.REAL_IDS) | ({"B7"} if versus else set())
    if any(ln["status"] == core.NOT_RUN for ln in lines if ln["id"] in ids):
        return core.EXIT_NOT_RUN
    if not ids <= {ln["id"] for ln in lines}:  # a row that was asked for and never made is NOT RUN too
        return core.EXIT_NOT_RUN
    return core.EXIT_PASS


def _report(cid: str, what: str, value: str, label: str) -> dict[str, Any]:
    return vd.report(cid, what, value, label)


def _part(recs: list[dict[str, Any]]) -> str:
    fd = [r for r in recs if r["seen"] and r["truth_ok"] and r.get("err") is not None]
    nl = [r for r in fd if r["near_line"]]
    err = np.array([r["err"] for r in fd])
    if not len(err):
        return "none found"
    uns = sum(1 for r in nl if r["call"] == "unsure")
    return (f"median {100 * np.percentile(err, 50):.2f} cm, 90th {100 * np.percentile(err, 90):.2f} cm, near-line "
            f"unsure {uns} of {len(nl)} (n {len(fd)})")


def report_lines(recs: list[dict[str, Any]], label: str, truth_sd: dict[str, float]) -> list[dict[str, Any]]:
    """REPORT rows (no bar): the counts, truth's own SD, by half and by bounce_method."""
    out = []
    seen = [r for r in recs if r["seen"]]
    no_truth = [r for r in seen if not r["truth_ok"]]
    reasons: dict[str, int] = {}
    for r in no_truth:
        reasons[r["why"]] = reasons.get(r["why"], 0) + 1
    out.append(_report("RC", "marked bounces", f"{len(recs)} marked, {len(seen)} seen, {len(seen) - len(no_truth)} "
                       f"with a truth; no truth: {len(no_truth)}" + (" (" + "; ".join(f"{v} x {k}" for k, v in
                                                                         reasons.items()) + ")" if reasons else ""),
                       label))
    if truth_sd:
        out.append(_report("RT", "the truth's own SD (median over truths, from the click scatter)",
                           f"along {truth_sd['along_cm']:.2f} cm, across {truth_sd['across_cm']:.2f} cm, instant "
                           f"{truth_sd['t_ms']:.2f} ms; click scatter {truth_sd['scatter_px']:.2f} px", label))
    for half in ("near", "far"):
        part = [r for r in recs if r.get("half") == half]
        out.append(_report("RH", f"by half: {half} half", _part(part), label))
    methods = sorted({r["method"] for r in recs if r.get("method")})
    for mth in methods:
        out.append(_report("RK", f"by bounce_method: {mth}", _part([r for r in recs if r.get("method") == mth]),
                           label))
    return out


# ---- the run --------------------------------------------------------------------------------------------------------

def real(session: str | None = None, versus: str | None = None, json_path: str | None = None, quiet: bool = False,
         phases: tuple[int, ...] = (0, 1, 2, 3), hfov_deg: float = cm.HFOV_DEG, surface: str = "hard",
         air_temp_c: float | None = None) -> tuple[int, dict[str, Any]]:
    """`validate --real`. With no session or no marks file: validate.real's NOT RUN (exit 3), as registered. With
    marks: the R rows, each NOT RUN below its count, and the exit code of BARS.md 7."""
    if json_path is not None:
        rio.check_write(json_path)
    if session is None:
        return vd.real(None, versus, json_path, quiet)
    folder = rio.session_folder(session)
    files = marks_files(folder)
    if not files:
        return vd.real(session, versus, json_path, quiet)
    if any(p not in (0, 1, 2, 3) for p in phases) or 0 not in phases:
        raise InputError("--phases: a list of 0 to 3 that includes 0 (the bars are read on phase 0)")
    t_start = time.perf_counter()
    sport = TENNIS
    surf = sport.surface(surface)
    marks = [read_marks_file(p) for p in files]
    clips = [m["clip"] for m in marks]
    if len(set(clips)) != len(clips):
        raise InputError("two marks files name the same clip: keep one per clip")
    cp = rio.find_file(folder, rio.CLICKS_FILE)
    if cp is None:
        raise InputError(f"session {session!r}: no {rio.CLICKS_FILE}; the truth needs the court clicked first")
    clicks = rio.read_clicks(cp)
    cmap = cm.solve(clicks, hfov_deg)
    # MOCK when any file says so, or a clip's own name does (mockreal's clips are MOCK_*.mov): a MOCK clip clicked
    # by a person on the pages is still a MOCK session, never a real one.
    mock = (any(m["mock"] or is_mock(m["clip"]) for m in marks) or is_mock(clicks.source)
            or is_mock(clicks.clicked_by) or is_mock(clicks.clip))
    label = core.MOCK if mock else REAL_LABEL
    tks, note = rio.takes(folder)
    by_name = {t.clip.name: t for t in tks}
    sv = read_sv_bounces(versus) if versus is not None else None
    on, off = evm.SETTINGS[0], evm.SETTINGS[3]
    all_recs, clip_recs, clip_rows, spans, per_clip, e_pairs, phase_rows, provs = [], [], [], [], [], [], [], []
    truth_sds: list[tuple[float, float, float, float]] = []
    for ci, m in enumerate(marks):
        take = by_name.get(m["clip"])
        if take is None:
            raise InputError(f"{m['path'].name} names clip {m['clip']!r}, which is not in session {session!r}")
        clock = rio.frame_clock(take.clip, take.sidecar)
        if abs(clock.fps - m["fps"]) > 0.05 * m["fps"]:
            raise InputError(f"{m['path'].name} says {m['fps']:g} fps but {take.clip.name} plays at "
                             f"{clock.fps:.1f} fps")
        truths = [truth_of(b["ball"], clock.t, cmap.cam, surf, sport, seed=1000 * ci + j) if b["seen"] else
                  {"ok": False, "why": "marked not seen"} for j, b in enumerate(m["bounces"])]
        for tr in truths:
            if tr.get("ok") and tr.get("cov") is not None and np.all(np.isfinite(tr["cov"])):
                truth_sds.append((math.sqrt(tr["cov"][1, 1]), math.sqrt(tr["cov"][0, 0]), tr["t_sd_s"],
                                  tr["scatter_px"]))
        inputs, prov = run.real_inputs(folder, take, clicks, cmap, hfov_deg, air_temp_c, on, session)
        res = run.analyse(inputs, sport, surf, settings=(on, off), cmap=cmap)
        rows_on = res["settings"][on.name]["rows"]
        rows_off = res["settings"][off.name]["rows"]
        recs, sc = bounce_records(rows_on, m, truths, clock.t, ci)
        recs_off, _ = bounce_records(rows_off, m, truths, clock.t, ci)
        all_recs += recs
        clip_recs.append(recs)
        clip_rows.append(rows_on)
        spans.append(sc)
        e_pairs.append((miss_inclusive(recs), miss_inclusive(recs_off)))
        provs.append({**prov, "marks_file": m["path"].name, "marks_source": m["source"],
                      "marks_clicked_by": m["clicked_by"], "counts": res["shared"].counts,
                      "setting_notes": {k: v["diag"].get("watch_reason") for k, v in res["settings"].items()}})
        per_clip.append({"clip": take.clip.name, "rows": rows_on, "rows_both_off": rows_off,
                         "bounces": [{k: v for k, v in r.items() if k != "row"} for r in recs]})
        for ph in phases:
            if ph == 0:
                continue
            inp = phase_inputs(inputs, take.clip, clock, cmap.cam, ph)
            rp = run.analyse(inp, sport, surf, settings=(on,), cmap=cmap)["settings"][on.name]["rows"]
            pr, _ = bounce_records(rp, m, truths, clock.t, ci)
            phase_rows.append((ph, pr))
    rd = readings(all_recs, spans)
    r6 = None
    if all(len(a) for a, _ in e_pairs):
        iv = vd.boot_intervals(e_pairs)
        r6 = {"intervals": iv, "n_clips": len(e_pairs),
              "paired_mean_cm": 100 * float(np.mean(np.concatenate([b - a for a, b in e_pairs])))}
    lines = bar_lines(rd, label, r6)
    b7 = None
    if versus is not None:
        b7 = b7_reading(clip_recs, clip_rows, sv or [])
        lines.append(b7_line(b7, rd, label))
    code = exit_code(lines, versus is not None)
    truth_sd = {}
    if truth_sds:
        a = np.array(truth_sds)
        truth_sd = {"along_cm": 100 * float(np.median(a[:, 0])), "across_cm": 100 * float(np.median(a[:, 1])),
                    "t_ms": 1000 * float(np.median(a[:, 2])), "scatter_px": float(np.median(a[:, 3]))}
    rep = report_lines(all_recs, label, truth_sd)
    if r6 is not None:
        rep.append(_report("R6r", "R6 beside: paired mean of (e both off - e all on)",
                           f"{r6['paired_mean_cm']:+.2f} cm over {len(np.concatenate([a for a, _ in e_pairs]))} "
                           f"marked seen" + (" (one clip: the bootstrap over clips shows no resampling noise)"
                                             if r6["n_clips"] == 1 else ""), label))
    for ph in sorted({p for p, _ in phase_rows}):
        pr = [r for p, rr in phase_rows if p == ph for r in rr]
        rdp = readings(pr, [{"n_reported_in_spans": 0, "n_false_in_spans": 0, "has_spans": False}])
        rep.append(_report(f"RP{ph}", f"phase {ph} (frames {ph}, {ph + 4}, ...)",
                           f"found {rdp['n_found']} of {rdp['n_seen_truth']}, median {rdp['R2a']:.2f} cm, 90th "
                           f"{rdp['R2b']:.2f} cm, within {core.B5_MS:.0f} ms {100 * rdp['R5']:.1f}%", label))
    if b7 is not None:
        for o in b7["offsets"]:
            off_t = "none" if o["offset_s"] is None else f"{o['offset_s']:+.3f} s"
            rep.append(_report("B7o", f"SwingVision offset, clip {per_clip[o['clip']]['clip']}",
                               f"{off_t} (rallytrack hit minus Video Time); {o['matched']} of {o['ghost_hits']} hits "
                               f"matched to {o['sv_shots']} SwingVision shots within {SV_MATCH_S} s"
                               + ("" if o["fitted"] else f" (offset not used: fewer than {SV_MIN_MATCHED} line up)"),
                               label))
    far = next(r for r in cm.map_table(cmap) if r["place"] == "far baseline")
    rep.append(_report("RD", "the clicked court map (truth shares it)",
                       f"{cmap.n_points} named points, {cmap.n_line_clicks} line clicks, rms {cmap.rms_px:.2f} px; "
                       f"far baseline map SD along {far['map_sd_along_cm']:.1f} cm (PREDICTED); warnings: "
                       f"{'; '.join(cmap.warnings) or 'none'}", label))
    if mock:
        verdict_code = code
        code = core.EXIT_NOT_RUN
    else:
        verdict_code = code
    payload = {"label": label, "command": "validate --real", "session": session, "mock": mock,
               "lines": lines + rep, "exit_code": code, "exit_code_by_bars_md_7": verdict_code,
               "readings": rd, "b7": {k: v for k, v in (b7 or {}).items() if k != "balls"} if b7 else None,
               "b7_balls": b7["balls"] if b7 else None, "r6": r6, "clips": per_clip,
               "provenance": {"clicks": {"file": cp.name, "source": clicks.source, "clicked_by": clicks.clicked_by,
                                         "clip": clicks.clip, "frame": clicks.frame}, "clips": provs, "note": note,
                              "phases": list(phases), "hfov_deg": hfov_deg, "surface": surface,
                              "touchdown_lead_ms": 1000 * touchdown_lead_s(surf),
                              "truth": {"window_s": WINDOW_S, "each_side": EACH_SIDE, "scatter_min_px": SCATTER_MIN_PX,
                                        "draws": TRUTH_DRAWS}},
               "map_table": cm.map_table(cmap), "map_warnings": cmap.warnings,
               "seconds": time.perf_counter() - t_start}
    if not quiet:
        head = ("rallytrack validate --real: report only. Truth is a person's 240 fps clicks (rally_marks.yaml), put "
                "on the court by the session's own clicked map, so a pass says the tracker agrees with the clicks and "
                "nothing about the map or the contact model.")
        print(head)
        if mock:
            print("MOCK session: the clip, the clicks or the marks say MOCK (made by code from a planted truth). Every "
                  "line is MOCK and none is a verdict; exit code 3 (by BARS.md 7 it would be "
                  f"{verdict_code}).")
        for ln in lines + rep:
            vd.print_line(ln)
        print(f"Exit code {code}.")
    if json_path is not None:
        p = rio.write_json(payload, json_path)
        if not quiet:
            print(f"wrote {p}")
    return code, payload
