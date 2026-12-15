"""Can fusion give the full-rate hand speed from a 60 fps camera track? A test only, report only. Owner: aryan.

    python -m fusion.check_speed60 ../data/processed/sessions/<session> [--raw DIR] [--per-hit]
    python -m fusion.check_speed60 --swing-files PATH [PATH ...]        swing files with no session (no watch)
    python -m fusion.check_speed60 --synthetic N [--noise brief|low]    fusion.synth swings (MOCK)

measure.check_speed60 showed that a straight line fitted to a 60 fps wrist track is far from the 240 fps hand
speed (a median 23.3% and 21.7% off on aryan's two 240 fps sessions, MEASURED), so measure.build leaves hand
speed out below about 81 fps. This asks whether fusion.core.fuse() does better on the same 60 fps frames: it
fits every frame at once with bone lengths that never change, smooth motion and, when the hit has one, the
watch's gyro on the racket forearm, and reads the wrist's speed at contact off the result with a standard
deviation. For each hit of a session (its swings/<hit_id>.json, as measure.check_speed60 reads them):

- v_ref, the reference: measure.check_speed60.hit_speeds' v_full, measure.body's own full-rate fit (contact
  +-12.5 ms), checked against hits.parquet's hand_speed_mps when the table is there;
- the 60 fps cuts: the frames of the full-rate stretch (metadata.full_rate_frames) at each phase, every 4th
  frame at 240 fps (2nd at 120), the same frames measure.check_speed60 cuts; fusion fuses those frames alone;
- fused+watch: the cut fused with the hit's gyro window, read the way `fusion.validate --real --session`
  reads it (fusion.io.watch_window_or_reason, needing the raw session folder and the clip's clock fit);
- fused camera-only: the same cut fused with no watch, so the gyro's own share shows;
- the plain 60 fps fit: hit_speeds' v60 at the same phase (+-1.75 frames), as measure.check_speed60 prints it;
- baselines: each hit fused at full rate (every frame of the file), and a whole-span 60 fps cut (the phase the
  file's slow frames sit on, over the whole file) when those frames are 60 fps apart.

It prints, for each way, rel = (v - v_ref) / v_ref over every (hit, phase) pair: median |rel|, 90th
percentile, mean, and for the fused speeds how often the 95% interval (+-1.96 sd) holds v_ref, against the
bars registered before any run (docs/frontier/FUSION.md section 6: 5%, 10%, +-3%, 90%). A verdict on
fused+watch needs at least MIN_WATCH_HITS hits with a watch window; with fewer it says NO VERDICT.

Same quantity: fusion's wrist_speed_mps is the racket wrist's speed in the swing file's frame, which is
hip-centred frame by frame (measure/hit_files.py), and fuse() ties the hip centre to the origin; measure.body's
hand_speed_mps is the hitting wrist's speed relative to the hips. The two differ in how they read it: fusion's
is the speed at the moment of contact, measure's a straight line through the frames within 12.5 ms of it (an
average over 25 ms). --synthetic prints the size of that gap on the noise-free truth.

Labels: the inputs (swing files, watch) are MEASURED, and so are v_ref and the plain fit (measuring code on
them); the fused speeds are the estimator's output, PREDICTED (fusion's rule). A MOCK session, swing or watch
makes everything MOCK. REPORT ONLY: nothing in measure, the coach, the model or the report reads this.

data/processed/trials/ is held out: a path with a "trials" folder anywhere in it, as given or with its links
followed, is refused before anything is opened or listed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from fusion.config import ARM, MEASURED, MOCK, SLOT, FusionConfig, FusionError, WatchWindow, fused_label
from fusion.core import fuse
from fusion.io import SwingArrays, load_swing_json
from measure.check_speed60 import RATE_TOL_FPS, CheckError, hit_speeds, refuse_held_out

TARGET_FPS = 60.0
# Registered before any run (docs/frontier/FUSION.md section 6). The first three are measure.check_speed60's.
BARS = {"median_abs": 0.05, "p90_abs": 0.10, "mean": 0.03, "coverage": 0.90}
MIN_WATCH_HITS = 10  # fewer hits with a watch window than this: NO VERDICT on fused+watch
Z95 = 1.959964  # the 95% interval is the fused speed +- this many standard deviations
SPAN_GAP_TOL = 0.05  # a whole-span cut needs every gap within 5% of one 60 fps frame
METHODS = ("watch", "camera", "plain")
NAMES = {"watch": "fused+watch", "camera": "fused camera-only", "plain": "plain 60 fps fit"}
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
NOISE = {"brief": {}, "low": {"sd_plane": 0.005, "sd_depth": 0.02, "markov_depth": True}}  # --synthetic's noise
ORDINAL = {2: "2nd", 3: "3rd"}
BAR_WORDS = "bars: median |rel| <= 5%, 90th percentile <= 10%, |mean| <= 3%, 95% interval covers >= 90%"


# ---- one hit ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Cut:
    """The 60 fps cuts of one swing file, as frame indices into it."""

    step: int  # 60 fps is every step-th frame
    phases: dict[int, np.ndarray]  # phase -> the full-rate stretch's frames at that phase
    span: tuple[int, np.ndarray] | None  # (phase, every frame of the file at it) when those are 60 fps apart


def cut60(swing: dict[str, Any]) -> Cut:
    """The 60 fps cuts of a swing file: phase p keeps the full-rate stretch's frames whose clip frame number less
    the stretch's first is p modulo step (measure.check_speed60's frames). The whole-span cut keeps every frame of
    the file at the phase the frames outside the stretch sit on, when they are all one 60 fps frame apart."""
    frames = swing["frames"]
    fps = float(swing["fps"])
    step = int(round(fps / TARGET_FPS))
    if step < 2 or abs(fps / step - TARGET_FPS) > 2.0:
        raise CheckError(f"the file is at {fps:g} fps: 60 fps is every n-th frame only of 120 or 240 fps")
    n = len(frames)
    t = np.asarray([float(f["t"]) for f in frames])
    clip = np.asarray([int(f.get("clipFrame", i)) for i, f in enumerate(frames)])
    lo, hi = (swing.get("metadata") or {}).get("full_rate_frames") or [0, n - 1]
    lo, hi = int(lo), int(hi)
    run = np.arange(lo, hi + 1)
    phases = {p: run[(clip[run] - clip[lo]) % step == p] for p in range(step)}
    span = None
    if lo > 0 or hi < n - 1:
        outside = clip[lo - 1] if lo > 0 else clip[hi + 1]
        ps = int((outside - clip[lo]) % step)
        idx = np.flatnonzero((clip - clip[lo]) % step == ps)
        gaps = np.diff(t[idx]) * fps / step
        if len(idx) > len(phases[ps]) and np.all(np.abs(gaps - 1.0) <= SPAN_GAP_TOL):
            span = (ps, idx)
    return Cut(step=step, phases=phases, span=span)


def _fused_speed(arr: SwingArrays, idx: np.ndarray, watch: WatchWindow | None, hand: str, tc: float,
                 config: FusionConfig, label: str) -> tuple[float, float, float]:
    """(wrist speed at contact, its sd, seconds for the fuse and read-off) from the frames idx of one swing."""
    t = arr.times[idx]
    if not t[0] <= tc <= t[-1]:
        raise FusionError(f"contact ({tc:.4f} s) is outside these frames ({t[0]:.4f} to {t[-1]:.4f} s)")
    vis = None if arr.visibility is None else arr.visibility[idx]
    started = time.perf_counter()
    result = fuse(t, arr.joints[idx], vis, watch, hand, config, label=label)
    value, sd, _ = result.read_off(tc)["wrist_speed_mps"]
    return float(value), float(sd), time.perf_counter() - started


def hit_numbers(swing: dict[str, Any], watch: WatchWindow | None = None, config: FusionConfig = FusionConfig(),
                label: str = MEASURED) -> dict[str, Any]:
    """Every speed this check compares, for one swing file (a dict holding metadata.t_hit_s).

    Returns hit_id, fps, step, v_full (the reference), plain {phase: v or None}, fused {"watch"/"camera":
    {phase: (v, sd) or None}}, full and span {"watch"/"camera": (v, sd) or None}, span_phase, span_frames,
    frames60 (frames in each phase's cut), watch (bool), seconds [(kind, way, s)], problems and label."""
    meta = swing.get("metadata") or {}
    ref = hit_speeds(swing)  # raises CheckError when there is no metadata.t_hit_s
    tc = float(meta["t_hit_s"])
    hand = meta.get("hand") or "R"  # hit_speeds' own reading of the hand
    if hand not in ARM:
        raise CheckError(f"metadata.hand must be R or L, not {hand!r}")
    arr = load_swing_json(swing)
    label = MOCK if MOCK in (label, arr.label) or (watch is not None and watch.mock) else MEASURED
    cut = cut60(swing)
    out: dict[str, Any] = {
        "hit_id": ref["hit_id"], "fps": ref["fps"], "step": cut.step, "v_full": ref["v_full"],
        "plain": dict(ref["v60"]), "fused": {"watch": {}, "camera": {}}, "full": {}, "span": {},
        "span_phase": None if cut.span is None else cut.span[0],
        "span_frames": 0 if cut.span is None else int(len(cut.span[1])),
        "frames60": [int(len(i)) for i in cut.phases.values()], "watch": watch is not None, "seconds": [],
        "problems": [], "label": label}

    def run(kind: str, way: str, idx: np.ndarray, w: WatchWindow | None) -> tuple[float, float] | None:
        try:
            value, sd, seconds = _fused_speed(arr, idx, w, hand, tc, config, label)
        except FusionError as exc:
            out["problems"].append(f"{kind}, {NAMES[way]}: {exc}")
            return None
        out["seconds"].append((kind, way, seconds))
        return value, sd

    every = np.arange(len(arr.times))
    for way, w in (("camera", None), ("watch", watch)):
        if way == "watch" and w is None:
            continue
        out["full"][way] = run("full rate", way, every, w)
        for p, idx in cut.phases.items():
            out["fused"][way][p] = run("60 fps", way, idx, w)
        if cut.span is not None:
            out["span"][way] = run("whole span", way, cut.span[1], w)
    return out


# ---- the numbers over many hits -----------------------------------------------------------------------------------

def _values(h: dict[str, Any], what: str, way: str) -> dict[int, tuple[float, float | None] | None]:
    """{phase: (value, sd or None)} of one way of reading a hit's speed. what: "60", "full" or "span"."""
    if what == "60":
        if way == "plain":
            return {p: (None if v is None else (float(v), None)) for p, v in h["plain"].items()}
        return dict(h["fused"].get(way, {}))
    return {0: h[what].get(way)}


def collect(hits: Sequence[dict[str, Any]], ref_of: Callable[[dict[str, Any]], float | None], what: str, way: str
            ) -> tuple[list[float], list[bool], dict[int, list[float]], int]:
    """(rel, covered (fused only), rel by phase, hits with a pair) of one way against a reference."""
    rel, covered, by_phase, used = [], [], {}, 0
    for h in hits:
        ref = ref_of(h)
        if ref is None or not ref > 0:
            continue
        got = False
        for p, v in _values(h, what, way).items():
            if v is None:
                continue
            value, sd = v
            r = (value - ref) / ref
            rel.append(r)
            by_phase.setdefault(p, []).append(r)
            if sd is not None:
                covered.append(abs(value - ref) <= Z95 * sd)
            got = True
        used += got
    return rel, covered, by_phase, used


def stats(rel: Sequence[float], covered: Sequence[bool] = ()) -> dict[str, float] | None:
    """n, median |rel|, 90th percentile |rel|, mean rel, largest |rel| and (when given) coverage."""
    if not len(rel):
        return None
    r = np.asarray(rel, float)
    out = {"n": int(r.size), "median_abs": float(np.median(np.abs(r))), "p90_abs": float(np.percentile(np.abs(r), 90)),
           "mean": float(np.mean(r)), "max_abs": float(np.max(np.abs(r)))}
    if len(covered):
        out["coverage"] = float(np.mean(covered))
    return out


def verdict(s: dict[str, float]) -> str:
    """PASS when every registered bar holds (coverage only for a speed with an interval), else FAIL."""
    ok = s["median_abs"] <= BARS["median_abs"] and s["p90_abs"] <= BARS["p90_abs"] and abs(s["mean"]) <= BARS["mean"]
    if "coverage" in s:
        ok = ok and s["coverage"] >= BARS["coverage"]
    return "PASS" if ok else "FAIL"


def _numbers(s: dict[str, float]) -> str:
    text = (f"median |rel| {100 * s['median_abs']:.2f}%, 90th percentile {100 * s['p90_abs']:.2f}%, mean "
            f"{100 * s['mean']:+.2f}%, largest {100 * s['max_abs']:.2f}%")
    if "coverage" in s:
        text += f", 95% interval covers {100 * s['coverage']:.1f}%"
    return text


def block(hits: Sequence[dict[str, Any]], ref_of: Callable[[dict[str, Any]], float | None], ref_name: str,
          inputs_label: str, counted: str) -> list[str]:
    """The three ways against one reference, with verdicts, then the split by phase."""
    est = fused_label(inputs_label)
    lines = [f"against {ref_name} ({BAR_WORDS}):"]
    phase_lines = []
    for way in METHODS:
        rel, covered, by_phase, used = collect(hits, ref_of, "60", way)
        tag = inputs_label if way == "plain" else est
        s = stats(rel, covered)
        if s is None:
            why = " (no hit has a watch window)" if way == "watch" and not any(h["watch"] for h in hits) else ""
            lines.append(f"  {NAMES[way]}: no pairs{why}")
            continue
        if way == "watch" and used < MIN_WATCH_HITS:
            v = f"NO VERDICT, numbers REPORT only: {used} hits with a watch window, a verdict needs {MIN_WATCH_HITS}"
        else:
            v = verdict(s) + ("" if way == "watch" else " (for comparison)")
            v += "; no interval" if way == "plain" else ""
            if way == "watch":
                v += f" ({counted})"
        lines.append(f"  {NAMES[way]}, {s['n']} pairs from {used} hits: {_numbers(s)}: {v}  [{tag}]")
        phase_lines.append(f"  {NAMES[way]}: " + "; ".join(
            f"{p}: median |rel| {100 * float(np.median(np.abs(v))):.2f}%, mean {100 * float(np.mean(v)):+.2f}% "
            f"({len(v)})" for p, v in sorted(by_phase.items())) + f"  [{tag}]")
    return lines + ["  by phase:"] + ["  " + line for line in phase_lines]


def baselines(hits: Sequence[dict[str, Any]], inputs_label: str) -> list[str]:
    """The REPORT lines registered with no bar: full rate, fusion against itself, the whole-span cut, the sds."""
    est = fused_label(inputs_label)
    lines = ["baselines, REPORT (no bar):"]

    def line(words: str, rel: list[float], covered: list[bool] | None = None, used: int = 0) -> None:
        s = stats(rel, covered or ())
        lines.append(f"  {words}: " + ("no pairs" if s is None else f"{s['n']} pairs from {used} hits: {_numbers(s)}")
                     + f"  [{est}]")

    v_ref = lambda h: h["v_full"]  # noqa: E731
    for way in ("watch", "camera"):
        rel, cov, _, used = collect(hits, v_ref, "full", way)
        line(f"fused at full rate ({NAMES[way]}) against v_ref", rel, cov, used)
    for way in ("watch", "camera"):
        own = lambda h, w=way: (h["full"].get(w) or (None,))[0]  # noqa: E731
        rel, _, _, used = collect(hits, own, "60", way)
        line(f"{NAMES[way]} at 60 fps against itself at full rate", rel, None, used)
    spans = [h for h in hits if h["span_phase"] is not None]
    if spans:
        frames = int(np.median([h["span_frames"] for h in spans]))
        phases = sorted({h["span_phase"] for h in spans})
        for way in ("watch", "camera"):
            rel, cov, _, used = collect(spans, v_ref, "span", way)
            line(f"whole-span 60 fps cut (phase {', '.join(map(str, phases))}, median {frames} frames), "
                 f"{NAMES[way]}, against v_ref", rel, cov, used)
    else:
        lines.append("  whole-span 60 fps cut: not run (no file has 60 fps frames outside its full-rate stretch)")
    sds = []
    for way in ("watch", "camera"):
        for what in ("60", "full"):
            got = [v[1] for h in hits for v in _values(h, what, way).values() if v is not None]
            if got:
                sds.append(f"{NAMES[way]} {'60 fps' if what == '60' else 'full rate'} {float(np.median(got)):.3f}")
    if sds:
        lines.append("  stated sd of the fused speed at contact (m/s), median: " + ", ".join(sds) + f"  [{est}]")
    return lines


def _runtime(hits: Sequence[dict[str, Any]]) -> list[str]:
    threads = ", ".join(f"{k}={os.environ.get(k, 'not set')}" for k in THREAD_VARS)
    lines = [f"runtime, wall-clock seconds ({threads}):"]
    for kind in ("60 fps", "full rate", "whole span"):
        parts = []
        for way in ("watch", "camera"):
            s = [sec for h in hits for k, w, sec in h["seconds"] if k == kind and w == way]
            if s:
                parts.append(f"{NAMES[way]} median {float(np.median(s)):.3f} s, largest {max(s):.3f} s ({len(s)})")
        if parts:
            lines.append(f"  one {kind} fuse: " + "; ".join(parts))
    per_hit = [sum(sec for _, _, sec in h["seconds"]) for h in hits if h["seconds"]]
    if per_hit:
        lines.append(f"  every fuse of one hit together: median {float(np.median(per_hit)):.2f} s "
                     f"({len(per_hit)} hits)")
    return lines


def _per_hit(hits: Sequence[dict[str, Any]]) -> list[str]:
    lines = ["per hit (m/s; fused as value +- sd):"]
    for h in hits:
        ref = "none" if h["v_full"] is None else f"{h['v_full']:.2f}"
        parts = [f"v_ref {ref}"]
        if h.get("v_true") is not None:
            parts.append(f"truth {h['v_true']:.2f}")
        parts.append("plain " + " ".join("-" if v is None else f"{v:.2f}" for v in h["plain"].values()))
        for way in ("watch", "camera"):
            got = h["fused"].get(way)
            if got:
                parts.append(f"{NAMES[way]} " + " ".join("-" if v is None else f"{v[0]:.2f}+-{v[1]:.2f}"
                                                         for v in got.values()))
        lines.append(f"  {h['hit_id']}: " + "; ".join(parts))
    return lines


def _check_rates(hits: Sequence[dict[str, Any]], where: str) -> float:
    rates = sorted({h["fps"] for h in hits})
    if not rates:
        raise CheckError(f"no swing file in {where} could be read")
    if round(rates[-1] - rates[0], 6) >= RATE_TOL_FPS:
        raise CheckError(f"the swing files are at more than one frame rate: {', '.join(f'{r:g}' for r in rates)} fps "
                         f"(rates within {RATE_TOL_FPS:g} fps count as one)")
    return float(np.median([h["fps"] for h in hits]))


def _progress(i: int, n: int, started: float) -> None:
    if (i + 1) % 10 == 0 or i + 1 == n:
        print(f"  ... {i + 1} of {n} hits, {time.perf_counter() - started:.0f} s", file=sys.stderr, flush=True)


def summarise(hits: list[dict[str, Any]], head: list[str], inputs_label: str, counted: str,
              notes: Sequence[str] = (), per_hit: bool = False, truth: bool = False) -> str:
    """The whole report: the head, the blocks against each reference, baselines, runtime and notes."""
    lines = list(head)
    if truth:
        lines += block(hits, lambda h: h.get("v_true"), "the synthetic truth (the true wrist speed at contact)",
                       inputs_label, counted)
    lines += block(hits, lambda h: h["v_full"], "v_ref (measure's full-rate fit)", inputs_label, counted)
    lines += baselines(hits, inputs_label)
    lines += _runtime(hits)
    if per_hit:
        lines += _per_hit(hits)
    no_ref = [f"  {h['hit_id']}" for h in hits if h["v_full"] is None]
    if no_ref:
        lines += [f"no v_ref ({len(no_ref)} hits: fewer than 3 frames within 12.5 ms of contact with the wrist seen "
                  "at visibility 0.5 or more, or contact not among them; left out of every comparison):"] + no_ref
    problems = [f"  {h['hit_id']}, {p}" for h in hits for p in h["problems"]]
    if problems:
        lines += [f"fuses that did not run ({len(problems)}):"] + problems
    lines += list(notes)
    return "\n".join(lines)


def _head(where: str, label: str, hits: Sequence[dict[str, Any]], fps: float, extra: Sequence[str] = ()) -> list[str]:
    step = int(round(fps / TARGET_FPS))
    nth = ORDINAL.get(step, f"{step}th")
    frames = [n for h in hits for n in h["frames60"]]
    with_ref = sum(h["v_full"] is not None for h in hits)
    with_watch = sum(h["watch"] for h in hits)
    est = fused_label(label)
    return [
        f"fusion.check_speed60: {where}: {len(hits)} swing files at {fps:g} fps; 60 fps = every {nth} frame, "
        f"{step} phases. REPORT ONLY",
        f"labels: inputs {label}; v_ref and the plain 60 fps fit {label} (measuring code); fused speeds {est}",
        f"cut: the full-rate stretch at each phase, median {int(np.median(frames)) if frames else 0} frames; fusion "
        "fuses those frames alone and reads the wrist speed at metadata.t_hit_s",
        "same quantity: fusion's wrist_speed_mps and measure's hand_speed_mps are both the hitting wrist's speed "
        "relative to the hip centre; fusion's at the moment of contact, measure's a straight line over +-12.5 ms",
        *extra,
        f"hits: {len(hits)} read, {with_ref} with v_ref, {with_watch} with a watch window, "
        f"{sum(len(h['problems']) > 0 for h in hits)} with a fuse that did not run",
    ]


# ---- a session ----------------------------------------------------------------------------------------------------

def _summary_label(folder: Path) -> str:
    path = folder / "summary.json"
    if not path.is_file():
        return "?"
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("label") or "?")
    except (OSError, ValueError):
        return "?"


def _table(folder: Path) -> dict[str, dict[str, Any]]:
    """hit_id -> the hit table's row, when hits.parquet is there and readable."""
    path = folder / "hits.parquet"
    if not path.is_file():
        return {}
    try:
        from coach.hits import read_parquet

        return {str(r.get("hit_id")): r for r in read_parquet(path)}
    except Exception:  # the table is a check and the watch's clip name, never a reason to stop
        return {}


def check_session(folder: str | Path, raw: str | Path | None = None, config: FusionConfig = FusionConfig(),
                  per_hit: bool = False) -> str:
    """The report for one processed session folder (holding swings/), with each hit's watch window when the raw
    session folder (raw/<session>, default data/raw/sessions) and the clip's clock fit (sync/<clip>.json) give one."""
    refuse_held_out(Path(folder))
    if raw is not None:
        refuse_held_out(Path(raw))
    from coach.hits import RAW_SESSIONS
    from fusion.io import watch_window_or_reason

    raw_root = Path(raw).expanduser() if raw is not None else RAW_SESSIONS
    folder = Path(folder).expanduser().absolute()
    session = folder.name
    refuse_held_out(raw_root)
    refuse_held_out(raw_root / session)
    swings_dir = folder / "swings"
    if not swings_dir.is_dir():
        raise CheckError(f"no swings/ folder in {folder}: build the session with python -m measure.build first")
    files = sorted(swings_dir.glob("*.json"))
    if not files:
        raise CheckError(f"no skeleton files in {swings_dir}")
    summary = _summary_label(folder)
    label = MOCK if summary.upper() == MOCK else MEASURED
    table = _table(folder)
    hits, unread, no_watch = [], [], []
    started = time.perf_counter()
    for i, f in enumerate(files):
        refuse_held_out(f)
        try:
            swing = json.loads(f.read_text(encoding="utf-8"))
            meta = swing.get("metadata") or {}
            hid = str(meta.get("hit_id") or swing.get("id") or f.stem)
            row = {"clip": meta.get("clip"), "t_contact_s": meta.get("t_contact_s"), **table.get(hid, {})}
            watch, why = None, "the file names no clip"
            if row.get("clip"):
                refuse_held_out(folder / "sync" / f"{Path(str(row['clip'])).stem}.json")
                try:
                    times = load_swing_json(swing).times
                    watch, why = watch_window_or_reason(session, row, times=times, processed=folder.parent,
                                                        raw=raw_root)
                except FusionError as exc:
                    watch, why = None, str(exc)
            hit = hit_numbers(swing, watch, config, label)
        except (CheckError, FusionError, OSError, KeyError, ValueError, TypeError, IndexError) as exc:
            unread.append(f"  {f.name}: {exc}")
        else:
            hit["table_speed"] = (table.get(hid) or {}).get("hand_speed_mps")
            hits.append(hit)
            if watch is None:
                no_watch.append(f"  {hit['hit_id']}: {why}")
        _progress(i, len(files), started)
    fps = _check_rates(hits, str(swings_dir))
    if any(h["label"] == MOCK for h in hits):
        label = MOCK
    diffs = [abs(h["v_full"] - float(h["table_speed"])) for h in hits
             if h["v_full"] is not None and h.get("table_speed") is not None]
    check = (f"v_ref against hits.parquet's hand_speed_mps: {len(diffs)} hits, largest difference {max(diffs):.3f} m/s"
             if diffs else "v_ref against hits.parquet: no hit table speeds to compare")
    head = _head(f"{session} (summary label {summary})", label, hits, fps, [check])
    notes = ([f"no watch window ({len(no_watch)} hits):"] + no_watch if no_watch else [])
    notes += ([f"not read ({len(unread)} files):"] + unread if unread else [])
    counted = "U1's bars" if label == MEASURED else "U1's bars, but MOCK: counted for nothing"
    return summarise(hits, head, label, counted, notes, per_hit)


# ---- swing files with no session ----------------------------------------------------------------------------------

def check_files(paths: Sequence[str | Path], config: FusionConfig = FusionConfig(), per_hit: bool = False) -> str:
    """The report for swing files with no session, so no watch (U2: the repo's committed 120 fps swings). A file
    with no metadata.t_hit_s is read at the time of its contactFrame, and the report says so."""
    for p in paths:
        refuse_held_out(Path(p))
    hits, unread, notes = [], [], []
    label = MEASURED
    started = time.perf_counter()
    for i, p in enumerate(paths):
        try:
            swing = json.loads(Path(p).read_text(encoding="utf-8"))
            meta = dict(swing.get("metadata") or {})
            if meta.get("t_hit_s") is None:
                k = swing.get("contactFrame")
                if not isinstance(k, int) or not 0 <= k < len(swing["frames"]):
                    raise CheckError("no metadata.t_hit_s and no contactFrame")
                meta["t_hit_s"] = float(swing["frames"][k]["t"])
                notes.append(f"  {Path(p).name}: no t_hit_s; contact is contactFrame {k}'s time, "
                             f"{meta['t_hit_s']:.4f} s (not from sound)")
            meta.setdefault("hit_id", Path(p).stem)
            hit = hit_numbers({**swing, "metadata": meta}, None, config, label)
        except (CheckError, FusionError, OSError, KeyError, ValueError, TypeError, IndexError) as exc:
            unread.append(f"  {Path(p).name}: {exc}")
        else:
            hits.append(hit)
        _progress(i, len(paths), started)
    if not hits:
        raise CheckError("no swing file could be read: " + "; ".join(u.strip() for u in unread[:3]))
    fps = _check_rates(hits, "the files")
    if any(h["label"] == MOCK for h in hits):
        label = MOCK
    head = _head(f"{len(hits)} swing files with no session", label, hits, fps,
                 ["no session, so no watch window: fused+watch does not run"])
    notes = (["contact:"] + notes if notes else []) + ([f"not read ({len(unread)} files):"] + unread if unread else [])
    return summarise(hits, head, label, "U1's bars, not counted here", notes, per_hit)


# ---- simulated swings (MOCK) --------------------------------------------------------------------------------------

def synthetic_swing_file(seed: int, sim: Any = None) -> tuple[dict[str, Any], WatchWindow | None, dict[str, float]]:
    """(a fusion.synth swing as the swing file measure.build would write, its MOCK watch, the truth) for one seed.

    The file has frame times, clip frame numbers (counted from its first frame), the 33 landmarks ([0, 0, 0] where
    missing), metadata.t_hit_s, full_rate_frames and hand, and says it is MOCK. The truth: v_true, the true wrist
    speed relative to the hip centre at contact, and v_fit_clean, measure's full-rate fit on the noise-free joints."""
    from fusion import synth

    sim = sim if sim is not None else synth.SynthConfig()
    s = synth.make_swing(seed, sim)
    rate = float(sim.rate_hz)
    numbers = np.round((s.times - s.times[0]) * rate).astype(int)
    wrist = SLOT[ARM[s.hand]["wr"]]
    v_true = float(np.linalg.norm(s.motion.velocities(np.zeros(1))[0, wrist]))

    def as_file(joints: np.ndarray, name: str) -> dict[str, Any]:
        frames = [{"t": float(t), "clipFrame": int(c),
                   "joints": [[0.0, 0.0, 0.0] if not np.isfinite(p).all() else [float(x) for x in p] for p in J]}
                  for t, c, J in zip(s.times, numbers, joints)]
        contact = int(np.argmin(np.abs(s.times - s.t_contact)))
        return {"id": name, "fps": rate, "contactFrame": contact, "frames": frames,
                "metadata": {"hit_id": name, "hand": s.hand, "t_hit_s": float(s.t_contact),
                             "full_rate_frames": [int(s.full_rate[0]), int(s.full_rate[1])], "mock": True,
                             "label": MOCK, "source": "fusion.synth (MOCK)"}}

    name = f"sim-{seed:04d}"
    clean = hit_speeds(as_file(s.motion.landmarks(s.rel), name))["v_full"]
    return as_file(s.joints, name), s.watch, {"v_true": v_true, "v_fit_clean": clean}


def check_synthetic(swings: int, first_seed: int = 0, noise: str = "brief", config: FusionConfig = FusionConfig(),
                    per_hit: bool = False) -> str:
    """The report on `swings` simulated swings (seeds first_seed, ...), each with its simulated watch. MOCK."""
    from fusion import synth

    if swings < 1:
        raise CheckError("--synthetic needs at least 1 swing")
    if noise not in NOISE:
        raise CheckError(f"--noise must be one of {', '.join(sorted(NOISE))}, not {noise!r}")
    sim = replace(synth.SynthConfig(), **NOISE[noise])
    hits, gaps = [], []
    started = time.perf_counter()
    for i in range(swings):
        swing, watch, truth = synthetic_swing_file(first_seed + i, sim)
        hit = hit_numbers(swing, watch, config, MOCK)
        hit.update(truth)
        hits.append(hit)
        if truth["v_fit_clean"] is not None:
            gaps.append((truth["v_fit_clean"] - truth["v_true"]) / truth["v_true"])
        _progress(i, swings, started)
    fps = _check_rates(hits, "the simulated swings")
    noise_words = {"brief": "the brief's noise (1.5 cm across the image, 6 cm white in depth, 3% missing, 2% thrown "
                            "30 cm; 100 Hz gyro clipping at 2000 deg/s)",
                   "low": f"less, wandering pose noise (sd_plane {sim.sd_plane} m, sd_depth {sim.sd_depth} m, "
                          f"Markov depth, rho {sim.markov_rho}); the same gyro"}[noise]
    s = stats(gaps)
    extra = [f"simulated: seeds {first_seed} to {first_seed + swings - 1} of fusion.synth, {noise_words}",
             "definition gap, measure's full-rate fit on the noise-free truth against the true speed at contact: "
             + ("no pairs" if s is None else _numbers(s)) + "  [MOCK]"]
    head = _head(f"{swings} simulated swings", MOCK, hits, fps, extra)
    return summarise(hits, head, MOCK, "U1's bars, but MOCK: counted for nothing", (), per_hit, truth=True)


# ---- the command --------------------------------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m fusion.check_speed60",
                                 description="Fused 60 fps hand speed against the full-rate one (report only).")
    ap.add_argument("session", nargs="?", help="a processed session folder, data/processed/sessions/<session>")
    ap.add_argument("--raw", default=None,
                    help="the folder holding the raw session folders (default data/raw/sessions)")
    ap.add_argument("--swing-files", nargs="+", metavar="PATH", help="swing files with no session (no watch)")
    ap.add_argument("--synthetic", type=int, metavar="N", help="N simulated swings with their watch (MOCK)")
    ap.add_argument("--first-seed", type=int, default=0, help="with --synthetic: the first seed (default 0)")
    ap.add_argument("--noise", choices=sorted(NOISE), default="brief", help="with --synthetic: the pose noise")
    ap.add_argument("--per-hit", action="store_true", help="also print every hit's speeds")
    args = ap.parse_args(argv)
    if sum(x is not None for x in (args.session, args.swing_files, args.synthetic)) != 1:
        ap.error("give exactly one of: a session folder, --swing-files PATH ..., --synthetic N")
    try:
        if args.session is not None:
            text = check_session(args.session, raw=args.raw, per_hit=args.per_hit)
        elif args.swing_files is not None:
            text = check_files(args.swing_files, per_hit=args.per_hit)
        else:
            text = check_synthetic(args.synthetic, args.first_seed, args.noise, per_hit=args.per_hit)
    except (CheckError, FusionError) as exc:
        print(f"fusion.check_speed60: {exc}", file=sys.stderr)
        return 2
    print(text)
    return 0


__all__ = ["BARS", "MIN_WATCH_HITS", "Cut", "check_files", "check_session", "check_synthetic", "collect", "cut60",
           "hit_numbers", "main", "stats", "synthetic_swing_file", "verdict"]


if __name__ == "__main__":
    raise SystemExit(main())
