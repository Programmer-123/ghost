"""Is this clip what Ghost needs? 240 fps, raw 48 kHz sound, a complete sidecar, no dropped frames.

    cd services
    python -m capture.check ../data/raw/bench/GC_20261202T190000Z_B01.mov [more clips]

Reads the file itself (ffprobe: codec, size, frame times, sound) and the GhostCapture sidecar
beside it, if there is one, and prints yes or no lines. Exit code 0 when every clip passes,
1 when any clip fails a line, 2 when a file cannot be read. Nothing is written.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from capture.frames import frame_times_from_file, probe
from capture.sidecar import check as check_sidecar
from capture.sidecar import frame_gaps, load_sidecar, measured_fps, missing_fields, sidecar_for

FPS_OK = 239.0
RAW_SOUND = ("pcm_s16le", "pcm_s16be", "pcm_s24le", "pcm_f32le")


def inspect(video: Path) -> dict[str, Any]:
    """Everything the yes/no lines need, for one clip."""
    info = probe(video)
    times = frame_times_from_file(video)
    fps = measured_fps(times)
    side_path = sidecar_for(video)
    side = load_sidecar(side_path) if side_path else None
    gaps = frame_gaps(times, fps)
    a = info["audio"] or {}
    out: dict[str, Any] = {
        "file": video.name,
        "probe": info,
        "frames_in_file": int(times.size),
        "fps_measured": fps,
        "dropped_in_file": sum(g["missing"] for g in gaps),
        "gaps": gaps,
        "sidecar": side_path.name if side_path else None,
        "sidecar_missing": missing_fields(side) if side else None,
        "sidecar_problems": check_sidecar(side) if side else [],
        "sidecar_frames": len(side["frames"]["frame_times_us"]) if side and "frames" in side else None,
    }
    out["lines"] = {
        "240 fps": (fps is not None and fps >= FPS_OK, f"{fps:.2f} fps measured from frame times" if fps else "no frames"),
        "48 kHz raw sound": (a.get("codec") in RAW_SOUND and abs((a.get("sample_rate_hz") or 0) - 48_000) < 1,
                             f"{a.get('codec')} at {a.get('sample_rate_hz')} Hz" if a else "no sound stream"),
        "complete sidecar": (bool(side) and not out["sidecar_missing"],
                             "no sidecar beside the clip" if not side else
                             ("complete" if not out["sidecar_missing"] else f"missing {', '.join(out['sidecar_missing'])}")),
        "no dropped frames": (out["dropped_in_file"] == 0, f"{out['dropped_in_file']} missing in the file's frame times"),
    }
    if side and out["sidecar_frames"] is not None and out["sidecar_frames"] != out["frames_in_file"]:
        out["lines"]["sidecar matches file"] = (False, f"sidecar lists {out['sidecar_frames']} frames, file has {out['frames_in_file']}")
    return out


def format_report(r: dict[str, Any]) -> str:
    v = r["probe"]["video"] or {}
    lines = [f"{r['file']}: {v.get('codec')} {v.get('width')}x{v.get('height')}, "
             f"{r['frames_in_file']} frames, {r['probe'].get('duration_s') or 0:.2f} s"]
    for name, (ok, why) in r["lines"].items():
        lines.append(f"  {name}: {'yes' if ok else 'no'} ({why})")
    for p in r["sidecar_problems"]:
        lines.append(f"  sidecar: {p}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clips", nargs="+", type=Path)
    args = ap.parse_args(argv)
    worst = 0
    for clip in args.clips:
        try:
            r = inspect(clip)
        except Exception as exc:  # noqa: BLE001 - report any unreadable file and go on
            print(f"{clip}: could not read it ({exc})")
            worst = 2
            continue
        print(format_report(r))
        if not all(ok for ok, _ in r["lines"].values()):
            worst = max(worst, 1)
    return worst


if __name__ == "__main__":
    sys.exit(main())
