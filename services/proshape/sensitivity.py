"""How fast each shape feature changes near each phase, from a high frame rate swing.

    python -m proshape.sensitivity ../data/raw/swing_2115_fh.json --out proshape/sensitivity.json
    python -m proshape.sensitivity ../data/raw/swing_2115_fh.json --check

--check resamples the same swing to lower frame rates, re-marks the phases and
reports how far each feature moved from its full-rate value. It tests the band
model in shape.py on real data instead of trusting it.

Resampling takes evenly spaced frames at exact times (a cubic curve through the
120 fps source) at OFFSETS different starting points, then runs exactly what a
real low-rate clip goes through: the smooth 240 per second curve (dense.py),
phase marks, features. For each frame rate, phase and feature it keeps:
- worst: the largest error over the offsets (the per-swing band)
- bias: the mean signed error. Frame timing is random from swing to swing, so a
  median over many swings is off by about this much.
- sd: the spread of the error, which widens a pro range built from many swings.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from pipeline.pose import smooth
from proshape import PHASES
from proshape.dense import densify, spline_at
from proshape.phases import phase_frames, phase_marks
from proshape.shape import (FEATURES, SENSITIVITY_PATH, THRESHOLD, at_phases, band, is_safe,
                             safe_fps, series)
from proshape.skeleton import Track, load

NEAR_S = 0.017   # look this far either side of a mark for the steepest change


def rates(track: Track, marks: dict) -> dict[str, dict[str, float]]:
    win = max(1, int(round(0.025 * track.fps_real)) | 1)
    P = smooth(track.world, win) if win > 1 else track.world
    s = series(P)
    near = max(1, int(round(NEAR_S * track.fps_real)))
    out = {}
    for phase, i in phase_frames(marks).items():
        a, b = max(0, i - near), min(len(track) - 1, i + near)
        out[phase] = {}
        for name, values in s.items():
            d = np.gradient(values, track.t)
            if name.endswith("_deg"):
                d = np.gradient(np.unwrap(np.radians(values)), track.t) * 180 / np.pi
            seg = np.abs(d[a:b + 1])
            out[phase][name] = float(np.nanmax(seg)) if np.isfinite(seg).any() else float("nan")
    return out


TESTED_FPS = (25, 30, 50, 60)
OFFSETS = 24


def build(track: Track) -> dict:
    marks = phase_marks(track, contact=track.meta.get("contact_frame"))
    r = rates(track, marks)
    sens = {"source": track.id, "fps": track.fps_real, "hand": track.hand,
            "forward_s": marks["forward_s"], "top_to_contact_s": marks["top_to_contact_s"],
            "threshold": THRESHOLD, "rates": r, "dense": True, "offsets": OFFSETS,
            "note": "Calibrated on one 120 fps forehand with clean tracking and no motion blur, so real "
                    "broadcast clips will do worse. Re-run on more swings when the pilot data exists."}
    stats = resample_stats(track)
    rnd = lambda v: None if v is None else round(v, 4)
    sens["checked"] = {f"{fps:g}": {p: {f: rnd(v["worst"]) for f, v in feats.items()}
                                    for p, feats in phases.items()} for fps, phases in stats.items()}
    sens["stats"] = {f"{fps:g}": {p: {f: {"bias": rnd(v["bias"]), "sd": rnd(v["sd"])} for f, v in feats.items()}
                                  for p, feats in phases.items()} for fps, phases in stats.items()}
    sens["safe_fps"] = {p: {f: safe_fps(f, p, sens) for f in FEATURES} for p in PHASES}
    return sens


def resample_stats(track: Track, rates_to_test=TESTED_FPS, offsets: int = OFFSETS) -> dict:
    """Error of each feature at each phase when the swing is filmed at a lower frame rate
    and goes through the low-rate path (smooth curve, marks, features)."""
    full = phase_marks(track, contact=track.meta.get("contact_frame"))
    truth = at_phases(track.world, phase_frames(full))
    out = {}
    for fps in rates_to_test:
        errs = {p: {f: [] for f in FEATURES} for p in PHASES}
        for k in range(offsets):
            low = densify(resample_exact(track, fps, offset=k / (offsets * fps)))
            got = at_phases(low.world, phase_frames(phase_marks(low)))
            for p in PHASES:
                for f in FEATURES:
                    a, b = got[p][f], truth[p][f]
                    if np.isfinite(a) and np.isfinite(b):
                        errs[p][f].append(a - b)
        out[fps] = {p: {f: ({"worst": float(np.max(np.abs(v))), "bias": float(np.mean(v)), "sd": float(np.std(v))}
                            if v else {"worst": None, "bias": None, "sd": None})
                        for f, v in feats.items()} for p, feats in errs.items()}
    return out


def resample_errors(track: Track, rates_to_test=TESTED_FPS, offsets: int = OFFSETS) -> dict:
    """Worst feature error at each phase (see resample_stats)."""
    return {fps: {p: {f: v["worst"] for f, v in feats.items()} for p, feats in phases.items()}
            for fps, phases in resample_stats(track, rates_to_test, offsets).items()}


def resample_exact(track: Track, fps: float, offset: float = 0.0) -> Track:
    """Evenly spaced frames at exact times, read off a cubic curve through the source."""
    times = np.arange(track.t[0] + offset, track.t[-1] - 1e-9, 1.0 / fps)
    vis = None
    if track.vis is not None:
        vis = np.asarray(track.vis)[np.clip(np.searchsorted(track.t, times), 0, len(track) - 1)]
    return replace(track, t=times, world=spline_at(track.t, track.world, times), fps_real=fps, vis=vis,
                   img=None, meta={k: v for k, v in track.meta.items() if k != "contact_frame"})


def resample(track: Track, fps: float, offset: float = 0.0) -> Track:
    """Nearest-frame resample to a lower real frame rate, starting `offset` seconds in."""
    times = np.arange(track.t[0] + offset, track.t[-1], 1.0 / fps)
    idx = np.unique(np.clip(np.searchsorted(track.t, times), 0, len(track) - 1))
    return replace(track, t=track.t[idx], world=track.world[idx], fps_real=fps,
                   vis=None if track.vis is None else track.vis[idx],
                   meta={k: v for k, v in track.meta.items() if k != "contact_frame"})


def check(track: Track, sens: dict) -> dict:
    errors = resample_errors(track)
    return {fps: {p: {f: {"max_err": v, "band": band(f, p, fps, sens), "safe": is_safe(f, p, fps, sens)}
                      for f, v in feats.items()} for p, feats in phases.items()}
            for fps, phases in errors.items()}


def _print_check(report: dict) -> None:
    for fps, phases in report.items():
        print(f"\n{fps} fps  (feature: worst error over {OFFSETS} offsets | band used | shape-safe?)")
        for p, feats in phases.items():
            cells = []
            for f, r in feats.items():
                e = "-" if r["max_err"] is None else f"{r['max_err']:.2f}"
                cells.append(f"{f.replace('_deg', '').replace('_ratio', '')} {e}|{r['band']:.2f}|{'Y' if r['safe'] else 'n'}")
            print(f"  {p:8s} " + "  ".join(cells))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("swing", help="a high frame rate swing (.json or .npz)")
    ap.add_argument("--hand", default="auto")
    ap.add_argument("--out", default=str(SENSITIVITY_PATH))
    ap.add_argument("--check", action="store_true", help="resample and test the bands instead of writing")
    a = ap.parse_args()
    track = load(a.swing, hand=a.hand)
    sens = build(track)
    if a.check:
        _print_check(check(track, sens))
        return
    Path(a.out).write_text(json.dumps(sens, indent=1))
    print(f"Wrote {a.out} from {track.id} at {track.fps_real:g} fps "
          f"(forward swing {sens['forward_s'] * 1000:.0f} ms)")


if __name__ == "__main__":
    main()
