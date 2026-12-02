"""How much of a ball-speed gap goes with the forearm's turn rate (Prompt 14, item 5).

For two groups of clean hits, A (you) and B (the reference), from the hit table:

    total     = ln(mean speed_launch_mps of B / mean speed_launch_mps of A)
    turn      = ln(mean peak_rot_dps of B / mean peak_rot_dps of A)
    remainder = total - turn

Logs make the split add up: the speed ratio is the turn-rate ratio times whatever is left (a longer lever, a
cleaner strike, more body). share_turn = turn / total, the fraction of the gap that goes with the forearm's
turn rate. It is a split of a ratio, not a cause: a faster forearm can come with other changes.

Each number has an 80% range from a bootstrap: each group's hits resampled with replacement, the three
recomputed, their 10th and 90th percentiles kept. share_turn is given only when the total's range is clear of
zero; otherwise there is no gap to split, and the result says so.

Hits whose watch reading flat-topped are left out and counted: a peak_rot_dps at the sensor's limit is a floor,
not the turn rate. A hit counts as flat-topped when its peak sits within FLAT_TOL of the largest peak_rot_dps
in both groups and at least two hits sit there (the same watch on the same day: several swings at one ceiling
is the sensor's limit, one is just the fastest swing). That is the bench report's flat-top rule
(scripts/bench_report.py, FLAT_TOL and "or in several swings") applied to each hit's peak. A caller with
better information (the watch's own samples) passes `flat` instead.

    python -m reference.speed_split <session> [--you-block Normal] [--player ID] [--write]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import REPO_ROOT, finite, load_table
from reference.rows import exclude_reference, load_reference

FLAT_TOL = 0.003  # scripts/bench_report.py FLAT_TOL: within 0.3% of the largest value counts as at the top
N_BOOT = 4000
SEED = 0
RANGE_PCT = (10.0, 90.0)
RESULTS = REPO_ROOT / "docs" / "showcase" / "results.json"


def flat_topped(rows: list[dict[str, Any]], tol: float = FLAT_TOL) -> set[str]:
    """Hit ids whose peak_rot_dps sits at the watch's ceiling: within tol of the largest, when two or more do."""
    peaks = [(str(r.get("hit_id")), v) for r in rows if (v := finite(r.get("peak_rot_dps"))) is not None]
    if not peaks:
        return set()
    top = max(v for _, v in peaks)
    at_top = {h for h, v in peaks if v >= top * (1 - tol)}
    return at_top if len(at_top) >= 2 else set()


def _usable(rows: list[dict[str, Any]], flat: set[str]) -> tuple[np.ndarray, list[str], int, int]:
    """(N x 2 array of speed and peak turn rate, hit ids, how many flat-topped, how many missing a number)."""
    keep, ids, n_flat, n_missing = [], [], 0, 0
    for r in rows:
        if r.get("clean") is not True:
            continue
        hid = str(r.get("hit_id"))
        speed, rot = finite(r.get("speed_launch_mps")), finite(r.get("peak_rot_dps"))
        if speed is None or rot is None or speed <= 0 or rot <= 0:
            n_missing += 1
        elif hid in flat:
            n_flat += 1
        else:
            keep.append((speed, rot))
            ids.append(hid)
    return np.asarray(keep, dtype=float).reshape(-1, 2), ids, n_flat, n_missing


def _split(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    total = math.log(b[:, 0].mean() / a[:, 0].mean())
    turn = math.log(b[:, 1].mean() / a[:, 1].mean())
    return total, turn, total - turn


def speed_split(you_rows: list[dict[str, Any]], ref_rows: list[dict[str, Any]], *, flat: set[str] | None = None,
                min_hits: int = 5, n_boot: int = N_BOOT, seed: int = SEED, label: str = "MEASURED") -> dict[str, Any]:
    """Split ln(mean speed ratio, reference over you) into the forearm's turn rate and the rest (module docstring)."""
    you_rows = exclude_reference(list(you_rows))
    flat = flat_topped(list(you_rows) + list(ref_rows)) if flat is None else set(flat)
    a, a_ids, a_flat, a_missing = _usable(you_rows, flat)
    b, b_ids, b_flat, b_missing = _usable(ref_rows, flat)
    out: dict[str, Any] = {
        "label": label,
        "groups": {"you": len(a), "reference": len(b)},
        "left_out_flat_topped": {"count": a_flat + b_flat, "you": a_flat, "reference": b_flat,
                                 "rule": f"peak_rot_dps within {FLAT_TOL:.1%} of the largest, when two or more hits sit there"},
        "left_out_missing": {"you": a_missing, "reference": b_missing},
    }
    if len(a) < min_hits or len(b) < min_hits:
        out["result"] = "not enough hits"
        out["why"] = f"{len(a)} of yours and {len(b)} of the reference's are usable; {min_hits} each needed"
        return out
    total, turn, rest = _split(a, b)
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    sa, sb = a[ia].mean(axis=1), b[ib].mean(axis=1)  # (n_boot, 2) mean speed and mean turn rate
    tot_b = np.log(sb[:, 0] / sa[:, 0])
    turn_b = np.log(sb[:, 1] / sa[:, 1])
    rest_b = tot_b - turn_b

    def rng80(x: np.ndarray) -> list[float]:
        lo, hi = np.percentile(x, RANGE_PCT)
        return [float(lo), float(hi)]

    out.update({
        "result": "split",
        "means": {"you": {"speed_launch_mps": float(a[:, 0].mean()), "peak_rot_dps": float(a[:, 1].mean())},
                  "reference": {"speed_launch_mps": float(b[:, 0].mean()), "peak_rot_dps": float(b[:, 1].mean())}},
        "total": {"value": total, "range80": rng80(tot_b), "means": "ln(mean speed, reference over you)"},
        "turn": {"value": turn, "range80": rng80(turn_b), "means": "ln(mean peak forearm turn rate, reference over you)"},
        "remainder": {"value": rest, "range80": rng80(rest_b), "means": "total minus turn"},
        "range": "80%: the 10th to 90th percentile of a bootstrap over each group's hits",
        "hits": {"you": a_ids, "reference": b_ids},
    })
    lo, hi = out["total"]["range80"]
    if lo > 0 or hi < 0:
        with np.errstate(divide="ignore", invalid="ignore"):
            share_b = turn_b / tot_b
        out["share_turn"] = {"value": turn / total, "range80": rng80(share_b[np.isfinite(share_b)]),
                             "means": "the fraction of the speed gap that goes with the forearm's turn rate"}
    else:
        out["share_turn"] = None
        out["share_why"] = "the speed gap's 80% range includes zero, so there is no gap to split"
    return out


def write_results(entry: dict[str, Any], path: Path = RESULTS) -> None:
    """Set results["reference"]["speed_split"], keeping everything else."""
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(results, dict):
            raise ValueError("results.json is not an object")
    except FileNotFoundError:
        results = {}
    results.setdefault("reference", {})["speed_split"] = entry
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Split the ball-speed gap to the reference into forearm turn rate and the rest.")
    ap.add_argument("session", nargs="?", help="session folder name (default: the newest; MOCK when none)")
    ap.add_argument("--you-block", help="only your blocks whose name contains this (for example Normal)")
    ap.add_argument("--player", help="the reference player's id (needed when the session has two)")
    ap.add_argument("--write", action="store_true", help="write results.json reference.speed_split (real data only)")
    ap.add_argument("--results", type=Path, default=RESULTS)
    args = ap.parse_args(argv)
    table = load_table(args.session)
    ref = load_reference(args.session, args.player)
    you = [r for r in table.rows if not args.you_block or args.you_block.lower() in str(r.get("block")).lower()]
    label = "MOCK" if (table.mock or ref.mock) else "MEASURED"
    entry = speed_split(you, ref.rows, label=label)
    entry.update({"session": table.session, "reference_player": ref.player, "you_blocks": args.you_block or "all",
                  "script": "python -m reference.speed_split", "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print(json.dumps({k: entry.get(k) for k in ("label", "result", "groups", "total", "turn", "remainder", "share_turn",
                                                "share_why", "left_out_flat_topped", "why") if k in entry}, indent=1))
    if args.write:
        if label != "MEASURED":
            print("Refused to write results.json: these hits are MOCK.", file=sys.stderr)
            return 2
        write_results(entry, args.results)
        print(f"wrote reference.speed_split to {args.results}")
    return 0


__all__ = ["FLAT_TOL", "flat_topped", "speed_split", "write_results"]


if __name__ == "__main__":
    raise SystemExit(main())
