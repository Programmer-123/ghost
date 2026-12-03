"""Exploratory mic bench: how far from the phone each clap was, from the watch's and the phone's microphones.

EXPLORATORY, NOT A CLAIM. It prints; it writes no file (not docs/showcase/results.json, not anything else), and the
coach never reads it. The runbook is docs/showcase/MIC_BENCH.md; the maths is in services/micbench/bench.py.

From inside services/, with the Python environment active:

    python ../scripts/mic_bench.py                                   # looks in data/raw/bench-mic/
    python ../scripts/mic_bench.py CLIP WATCH_EXPORT [--marks 1,2,3,4,1] [--claps 5] [--tie-m 1] [--temp-c 20]
                                   [--watch-audio PATH] [--json]
    python ../scripts/mic_bench.py CLIP WATCH_EXPORT --hits --distance-m D [--watch-to-strings-m 0.55]
                                   [--watch-to-hands-m 0.10] [--json]

With no paths it looks in data/raw/bench-mic/ for the phone's clip (.mov, .mp4 or .wav) and the watch's Sensor
Logger export (a folder or a .zip). --json prints the same numbers as JSON instead of the report.

Exit code 0 when it could measure (PASS or FAIL), 1 when it could not (no watch sound, the wrong number of clap
groups, too few claps matched), 2 when the bench recording is not there.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from micbench.bench import (DEFAULT_CLAPS, DEFAULT_MARKS, DEFAULT_TIE_M, GROUP_GAP_S, W_HANDS_M,  # noqa: E402
                            W_STRINGS_M, MicBenchError, NoBenchFiles, find_bench, format_bench, format_hits,
                            run_bench, run_hits)

BENCH = ROOT / "data" / "raw" / "bench-mic"


def _marks(text: str) -> list[float]:
    try:
        marks = [float(x) for x in text.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--marks must be metres separated by commas, like 1,2,3,4,1 ({exc})") from exc
    if not marks:
        raise argparse.ArgumentTypeError("--marks needs at least one distance")
    return marks


def _plain(o: Any) -> Any:
    import numpy as np

    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} can't be written as JSON")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Exploratory mic bench (not a claim; writes nothing).")
    ap.add_argument("clip", nargs="?", type=Path, help="the phone's clip (.mov) or its sound (.wav)")
    ap.add_argument("watch", nargs="?", type=Path, help="the watch's Sensor Logger export (folder or .zip)")
    ap.add_argument("--bench", type=Path, default=BENCH, help="folder to look in when no paths are given")
    ap.add_argument("--marks", type=_marks, default=list(DEFAULT_MARKS), help="tape marks in clap order, metres")
    ap.add_argument("--claps", type=int, default=DEFAULT_CLAPS, help="claps at each mark")
    ap.add_argument("--tie-m", type=float, default=DEFAULT_TIE_M, help="the mark whose claps tie the clocks, metres")
    ap.add_argument("--temp-c", type=float, help="air temperature, C (20 when not given, and the report says so)")
    ap.add_argument("--watch-audio", type=Path, help="the watch's sound file, when it is not found in the export")
    ap.add_argument("--group-gap-s", type=float, default=GROUP_GAP_S, help="a pause this long starts a new clap group")
    ap.add_argument("--hits", action="store_true", help="court mode: claps, forehands, claps")
    ap.add_argument("--distance-m", type=float, help="--hits: phone to the hitting spot where you clapped, metres")
    ap.add_argument("--watch-to-strings-m", type=float, default=W_STRINGS_M, help="--hits: ASSUMED watch to strings")
    ap.add_argument("--watch-to-hands-m", type=float, default=W_HANDS_M, help="ASSUMED watch to clapping hands")
    ap.add_argument("--json", action="store_true", help="print the numbers as JSON instead of the report")
    args = ap.parse_args(argv)

    def fail(exc: MicBenchError, code: int) -> int:
        if args.json:
            print(json.dumps({"ok": False, "exploratory": True, "error": str(exc), **exc.details}, indent=1,
                             default=_plain))
        else:
            print(f"Could not measure: {exc}\nNothing was written.")
        return code

    try:
        if args.clip is None:
            clip, watch = find_bench(args.bench)
        else:
            clip, watch = args.clip, args.watch
            if watch is None and args.watch_audio is None:
                raise MicBenchError("Give the watch export after the clip (or --watch-audio PATH)")
        if args.hits:
            result = run_hits(clip, watch, distance_m=args.distance_m, watch_audio=args.watch_audio,
                              temp_c=args.temp_c, w_strings_m=args.watch_to_strings_m,
                              w_hands_m=args.watch_to_hands_m, group_gap_s=args.group_gap_s)
        else:
            result = run_bench(clip, watch, watch_audio=args.watch_audio, marks=args.marks, claps=args.claps,
                               tie_m=args.tie_m, temp_c=args.temp_c, group_gap_s=args.group_gap_s,
                               w_hands_m=args.watch_to_hands_m)
    except NoBenchFiles as exc:
        return fail(MicBenchError(f"{exc} Record the bench (docs/showcase/MIC_BENCH.md), put the clip and the watch "
                                  "export there, and run this again."), 2)
    except MicBenchError as exc:
        return fail(exc, 1)
    if args.json:
        print(json.dumps({"ok": True, **result}, indent=1, default=_plain))
    else:
        print(format_hits(result) if args.hits else format_bench(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
