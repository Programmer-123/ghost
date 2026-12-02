"""Claim C3 on the bench recording: how closely the watch lines up with the phone over ten claps.

From inside services/, with the Python environment active:

    python ../scripts/sync_report.py --distance-m 3.0

It looks in data/raw/bench/ for the phone's clip (.mov, .mp4 or .wav) and the watch's
Sensor Logger export (a folder or a .zip), matches the claps the phone heard to the knocks
the watch felt (python -m sync.run with --events claps), runs the clap video check, writes
data/processed/bench/sync.json, and sets c3.sync_rms_ms_bench (with the worst error, the
number of claps and the fit) in docs/showcase/results.json, keeping every other entry.

--distance-m is the distance from the phone to where you clapped. It sets the sound's
travel time (about 2.9 ms per metre). It does not change the rms, only the offset; a
bench.json in the bench folder ({"distance_m": 3.0}) works too.

Nothing is written when the bench recording is missing, and results.json is never written
from MOCK input. The number comes from this script, never by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from sync.clocks import SyncFitError  # noqa: E402
from sync.run import summary, sync_files, write_sync_json  # noqa: E402

BENCH = ROOT / "data" / "raw" / "bench"
OUT = ROOT / "data" / "processed" / "bench" / "sync.json"
RESULTS = ROOT / "docs" / "showcase" / "results.json"
TARGET_MS = 3.0
CLAIM = "C3 Three sensors, one moment"
TARGET = "watch-to-phone timing error of 3 ms or less; prediction error shown with and without the watch"
CLIP_SUFFIXES = (".mov", ".mp4", ".m4v", ".wav")


def find_bench(folder: Path) -> tuple[Path | None, Path | None]:
    """The clip and the watch export in the bench folder (None for whichever is missing)."""
    if not folder.is_dir():
        return None, None
    clips = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in CLIP_SUFFIXES)
    exports = sorted(p for p in folder.iterdir()
                     if (p.is_dir() and any(q.stem.lower() in ("accelerometer", "totalacceleration")
                                            or "accelerometer" in q.stem.lower() for q in p.rglob("*.csv")))
                     or (p.is_file() and p.suffix.lower() == ".zip"))
    return (clips[0] if clips else None), (exports[0] if exports else None)


def bench_distance(folder: Path, given: float | None) -> float | None:
    if given is not None:
        return given
    meta = folder / "bench.json"
    if meta.exists():
        value = json.loads(meta.read_text(encoding="utf-8")).get("distance_m")
        return None if value is None else float(value)
    return None


def c3_entry(sync: dict[str, Any], previous: dict[str, Any] | None = None) -> dict[str, Any]:
    """The c3 entry: this script's bench numbers, keeping keys other scripts own (the with/without-watch part)."""
    entry = dict(previous or {})
    rms, worst = sync.get("rms_ms"), sync.get("worst_ms")
    vc = sync.get("video_check") or {}
    entry.update({
        "claim": CLAIM,
        "target": TARGET,
        "sync_rms_ms_bench": rms,
        "sync_worst_ms_bench": worst,
        "bench_events": sync.get("n_impacts"),
        "bench_event_kind": sync.get("events", {}).get("kind"),
        "bench_method": sync.get("method"),
        "bench_offset_mid_s": sync.get("offset_mid_s"),
        "bench_drift_ppm": sync.get("drift_ppm"),
        "bench_drift_fitted": sync.get("drift_fitted"),
        "bench_sound_delay_ms": sync.get("sound_delay_ms"),
        "bench_sound_delay_basis": sync.get("sound_delay_basis"),
        "bench_video_check": {k: vc[k] for k in ("claps", "seen", "median_frames", "median_ms", "max_abs_frames", "fps", "note")
                              if k in vc} or None,
        "bench_sync_json": str(OUT.relative_to(ROOT)),
        "bench_scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "scripts/sync_report.py",
    })
    if rms is None:
        bench = "bench: no knock-matched timing (motion fallback only)"
    else:
        bench = (f"bench: rms {rms:.2f} ms, worst {worst:.2f} ms over {sync.get('n_impacts')} matched events "
                 f"({'within' if rms <= TARGET_MS else 'over'} the {TARGET_MS:g} ms target)")
    with_without = entry.get("with_without_watch_result", "with/without-watch prediction error not measured yet")
    entry["result"] = f"{bench}; {with_without}"
    return entry


def write_results(path: Path, entry: dict[str, Any]) -> None:
    """Set results["c3"], keeping every other claim's entry as it is."""
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(results, dict):
            raise ValueError("results.json is not an object")
    except FileNotFoundError:
        results = {}
    results["c3"] = entry
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Claim C3 on the bench recording (ten claps).")
    ap.add_argument("--bench", type=Path, default=BENCH, help="folder with the clip and the watch export")
    ap.add_argument("--distance-m", type=float, help="phone to where you clapped, metres")
    ap.add_argument("--no-video-check", action="store_true", help="skip the clap video check (needs MediaPipe)")
    ap.add_argument("--out", type=Path, default=OUT, help="where to write sync.json")
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--no-write", action="store_true", help="print only")
    args = ap.parse_args(argv)

    clip, watch = find_bench(args.bench)
    if clip is None or watch is None:
        missing = " and ".join(x for x, p in (("the phone's clip", clip), ("the watch export", watch)) if p is None)
        print(f"No bench recording yet: {missing} not found in {args.bench}.\n"
              "Record the bench test (stand still 10 s, clap 5 times, 10 fast shadow swings, clap 5 times),\n"
              "then put the Slo-mo .mov and the Sensor Logger watch export (folder or .zip) there and run this again.\n"
              "Nothing was written.")
        return 2
    distance = bench_distance(args.bench, args.distance_m)
    video = not args.no_video_check and clip.suffix.lower() != ".wav"
    result = None
    for kind in ("claps", "any"):  # claps the sound labels as claps; failing that, every sharp sound
        try:
            result = sync_files(clip, watch, distance_m=distance, events=kind, video_check=video)
            break
        except SyncFitError as exc:
            print(f"Matching {kind}: {exc}")
        except (ImportError, RuntimeError) as exc:  # MediaPipe or its model file is missing
            result = sync_files(clip, watch, distance_m=distance, events=kind)
            result["video_check"] = {"note": f"video check skipped: {exc}"}
            break
    if result is None:
        print("Could not line up the claps. Nothing was written.")
        return 1
    if not video:
        result["video_check"] = {"note": "video check skipped" + (": the clip is sound only" if clip.suffix.lower() == ".wav" else "")}
    print(summary(result))
    if args.no_write:
        return 0
    print(f"Wrote {write_sync_json(args.out, result)}")
    if result["label"] != "MEASURED":
        print(f"{result['label']} input: results.json not touched.")
        return 0
    previous = None
    if args.results.exists():
        previous = json.loads(args.results.read_text(encoding="utf-8")).get("c3")
    entry = c3_entry(result, previous)
    write_results(args.results, entry)
    print(f"c3 in {args.results}: {entry['result']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
