"""What filming at 60 fps would do to the hand speed, checked on a real 240 (or 120) fps session. Owner: aryan.

    python -m measure.check_speed60 ../data/processed/sessions/<session>

Reads only the session's own skeleton files, swings/<hit_id>.json, which measure.build writes from the frames it
posed for the body numbers: every frame from 150 ms before contact to 100 ms after at the clip's full rate, with
their times on the phone's audio clock, the pose model's visibility and the moment of contact (metadata.t_hit_s),
in the hit table's metres (metadata.scale already applied). pipeline/cache.py's raw_cache.npz is not used: it is
the two-camera pipeline's cache, with no hit and no contact time on the audio clock.

For each hit it fits the hand speed (measure/body.py _fit_speed, the hit table's window for that rate) on the full-
rate frames, v_full, then keeps every 4th frame (every 2nd at 120 fps) at each of the 4 (2) phases and fits it
again with the window a 60 fps fit would use (hand_speed_half_s, +-1.75 frames), v60, at the same moment of
contact. The hit table never holds such a number: measure.build leaves hand speed out below about 81 fps, because
on aryan's own swings this check MEASURED a median |rel| of 23.3% (2026-12-03-pilot-test, 128 pairs, 90th
percentile 85.2%, mean +12.9%) and 21.7% (2026-12-04-pilot, 70 pairs, 68.2%, -2.5%). It prints
rel = (v60 - v_full) / v_full against the 60 fps bars (median |rel| <= 5%, 90th percentile <= 10%, mean within
+-3%), by phase, and v_full against the hit table's hand_speed_mps as a check that the files were read right.
Both fits use the same scale (the full-rate one), so this is the window's effect alone; a 60 fps build would
also measure its scale from fewer frames. Real files give real numbers: nothing here is MOCK unless the
session is (its summary.json label is printed).

data/processed/trials/ is held out: a path with a "trials" folder anywhere in it is refused before anything is
opened or listed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from measure.body import VIS_MIN, _fit_speed, contact_period_s, hand_speed_half_s
from physics.skeleton import ARM

TARGET_FPS = 60.0
# Skeleton files whose frame rates differ by less than this are one rate. A clip's rate comes from its frame times,
# so two clips of one session can differ in the 4th decimal (239.4843 and 239.4844 fps on aryan's Mac).
RATE_TOL_FPS = 0.01
BARS = {"median_abs": 0.05, "p90_abs": 0.10, "mean": 0.03}
HELD_OUT = "trials"


class CheckError(ValueError):
    """The folder can't be checked: held out, missing, or not at a rate 60 fps divides."""


def refuse_held_out(path: Path) -> None:
    """Raise CheckError when the path, as given or with its links followed, has a "trials" folder in it."""
    for p in (Path(path), Path(path).expanduser().resolve()):
        if any(part.lower() == HELD_OUT for part in p.parts):
            raise CheckError(f"refused: {path} is under a '{HELD_OUT}' folder, which is held out and never read")


def _wrist_track(swing: dict[str, Any], hand: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """(t, wrist (n, 3) with NaN where missing or seen under VIS_MIN, clip frame numbers, [lo, hi]) of one file."""
    frames = swing["frames"]
    j = ARM[hand]["wr"]
    t = np.asarray([float(f["t"]) for f in frames])
    X = np.asarray([f["joints"][j] for f in frames], float)
    X[np.all(X == 0.0, axis=1)] = np.nan  # a joint that wasn't found is [0, 0, 0] (measure/hit_files.py)
    vis = [f.get("visibility") for f in frames]
    for i, v in enumerate(vis):
        if v is not None and float(v[j]) < VIS_MIN:
            X[i] = np.nan
    clip = np.asarray([int(f.get("clipFrame", i)) for i, f in enumerate(frames)])
    lo, hi = (swing.get("metadata") or {}).get("full_rate_frames") or [0, len(frames) - 1]
    return t, X, clip, [int(lo), int(hi)]


def hit_speeds(swing: dict[str, Any]) -> dict[str, Any]:
    """One skeleton file: v_full, and v60 at each phase (None where the fit can't be made)."""
    meta = swing.get("metadata") or {}
    hand = meta.get("hand") or "R"
    tc = meta.get("t_hit_s")
    if tc is None:
        raise CheckError("no metadata.t_hit_s (the contact was not from sound)")
    tc = float(tc)
    fps = float(swing["fps"])
    step = int(round(fps / TARGET_FPS))
    t, X, clip, (lo, hi) = _wrist_track(swing, hand)
    v_full = _fit_speed(X, t, tc, contact_period_s(np.sort(t), tc, fps))
    run = np.arange(lo, hi + 1)
    out: dict[str, Any] = {"hit_id": meta.get("hit_id") or swing.get("id"), "fps": fps, "v_full": v_full,
                           "v60": {}, "scale_source": meta.get("scale_source")}
    for p in range(step):
        keep = run[(clip[run] - clip[lo]) % step == p]
        if keep.size < 2:
            out["v60"][p] = None
            continue
        ts = t[keep]
        period = float(np.median(np.diff(ts)))
        out["v60"][p] = _fit_speed(X[keep], ts, tc, period)
    return out


def _stats(rel: list[float]) -> dict[str, float] | None:
    if not rel:
        return None
    r = np.asarray(rel, float)
    return {"n": int(r.size), "median_abs": float(np.median(np.abs(r))), "p90_abs": float(np.percentile(np.abs(r), 90)),
            "mean": float(np.mean(r)), "max_abs": float(np.max(np.abs(r)))}


def _verdict(s: dict[str, float]) -> str:
    ok = s["median_abs"] <= BARS["median_abs"] and s["p90_abs"] <= BARS["p90_abs"] and abs(s["mean"]) <= BARS["mean"]
    return "PASS" if ok else "FAIL"


def _table_speeds(folder: Path) -> dict[str, float]:
    """hit_id -> the hit table's hand_speed_mps, when hits.parquet is there and readable."""
    path = folder / "hits.parquet"
    if not path.is_file():
        return {}
    try:
        import pyarrow.parquet as pq

        rows = pq.read_table(path, columns=["hit_id", "hand_speed_mps"]).to_pylist()
    except Exception:  # the comparison is a check, never a reason to stop
        return {}
    return {str(r["hit_id"]): float(r["hand_speed_mps"]) for r in rows if r.get("hand_speed_mps") is not None}


def check_session(folder: str | Path) -> str:
    """The report check_speed60 prints for one processed session folder (holding swings/)."""
    refuse_held_out(Path(folder))
    folder = Path(folder).expanduser()
    swings_dir = folder / "swings"
    if not swings_dir.is_dir():
        raise CheckError(f"no swings/ folder in {folder}: build the session with python -m measure.build first")
    files = sorted(swings_dir.glob("*.json"))
    if not files:
        raise CheckError(f"no skeleton files in {swings_dir}")
    label = "?"
    summary = folder / "summary.json"
    if summary.is_file():
        try:
            label = str(json.loads(summary.read_text()).get("label") or "?")
        except (OSError, ValueError):
            label = "?"
    table = _table_speeds(folder)
    hits, problems = [], []
    for f in files:
        refuse_held_out(f)
        try:
            hits.append(hit_speeds(json.loads(f.read_text())))
        except (CheckError, KeyError, ValueError, TypeError, IndexError) as exc:
            problems.append(f"{f.name}: {exc}")
    rates = sorted({h["fps"] for h in hits})
    for fps in rates:
        step = int(round(fps / TARGET_FPS))
        if step < 2 or abs(fps / step - TARGET_FPS) > 2.0:
            raise CheckError(f"the skeleton files are at {fps:g} fps: 60 fps is every n-th frame only of 120 or 240 fps")
    if not rates:
        raise CheckError(f"no skeleton file in {swings_dir} could be read: " + "; ".join(problems[:3]))
    if round(rates[-1] - rates[0], 6) >= RATE_TOL_FPS:  # closer than this: one rate read twice, not two rates
        raise CheckError(f"the skeleton files are at more than one frame rate: {', '.join(f'{r:g}' for r in rates)} "
                         f"fps (rates within {RATE_TOL_FPS:g} fps count as one)")
    fps = float(np.median([h["fps"] for h in hits]))
    step = int(round(fps / TARGET_FPS))
    rel, by_phase, none_full, none_60, table_diff = [], {p: [] for p in range(step)}, 0, 0, []
    for h in hits:
        if h["v_full"] is None:
            none_full += 1
            continue
        if h["hit_id"] in table:
            table_diff.append(abs(h["v_full"] - table[h["hit_id"]]))
        for p, v in h["v60"].items():
            if v is None:
                none_60 += 1
                continue
            r = (v - h["v_full"]) / h["v_full"]
            rel.append(r)
            by_phase[p].append(r)
    full_ms = 1000 * hand_speed_half_s(1.0 / fps)
    low_ms = 1000 * hand_speed_half_s(1.0 / (fps / step))
    lines = [f"check_speed60: {folder.name} ({label}): {len(files)} skeleton files at {fps:g} fps; 60 fps = every "
             f"{step}th frame, {step} phases",
             f"windows: full rate contact +-{full_ms:.1f} ms; 60 fps contact +-{low_ms:.2f} ms (measure/body.py)"]
    if table_diff:
        lines.append(f"full-rate speed from the files against hits.parquet's hand_speed_mps: {len(table_diff)} hits, "
                     f"largest difference {max(table_diff):.3f} m/s")
    else:
        lines.append("full-rate speed against hits.parquet: no hit table speeds to compare")
    lines.append(f"hits with no full-rate speed: {none_full}; 60 fps fits with no speed: {none_60} of "
                 f"{(len(hits) - none_full) * step}")
    s = _stats(rel)
    if s is None:
        lines.append("no pair of speeds to compare")
    else:
        lines.append(f"v60 against v_full, {s['n']} pairs: median |rel| {100 * s['median_abs']:.2f}%, 90th percentile "
                     f"{100 * s['p90_abs']:.2f}%, mean {100 * s['mean']:+.2f}%, largest {100 * s['max_abs']:.2f}%: "
                     f"{_verdict(s)} (bars: 5%, 10%, +-3%)")
        lines.append("by phase, mean rel: " + ", ".join(
            f"{p}: {100 * float(np.mean(v)):+.2f}% ({len(v)})" for p, v in by_phase.items() if v))
    lines += [f"not read: {p}" for p in problems]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m measure.check_speed60",
                                 description="60 fps hand speed against full rate, on a 240 or 120 fps session's skeleton files.")
    ap.add_argument("session", help="the processed session folder, data/processed/sessions/<session>")
    args = ap.parse_args(argv)
    try:
        print(check_session(args.session))
    except CheckError as exc:
        print(f"measure.check_speed60: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
