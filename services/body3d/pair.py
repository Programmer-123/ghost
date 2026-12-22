"""The same squash swings filmed by two phones about 45 degrees apart: does a reader say the same from both?

No truth here, only agreement. The contact pictures were found by eye (contacts-by-eye.json, the body check thread).

    python -m body3d.pair <folder with the clips> <models folder> --out pair.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .score import NUMBERS, flat, three

PAIRS = (("2557-a", "behind-dec11-2557-a.mp4"), ("2557-b", "behind-dec11-2557-b.mp4"))
SIDE = ("5380", "side-5380.mp4")


def read_clip(video: Path, frames: list[int], mp, ih) -> list[dict]:
    import cv2

    from .readers import box_of

    v, out = cv2.VideoCapture(str(video)), []
    want, f, got = {k + d: None for k in frames for d in (-1, 0, 1)}, 0, {}
    while f <= max(want):
        if not v.grab():
            break
        if f in want:
            rgb = v.retrieve()[1][:, :, ::-1].copy()
            a = mp(rgb)
            if a is not None:
                got[f] = {"mp": {k: a[k].tolist() for k in ("uv", "p", "seen")}, "ih": {k: x.tolist() for k, x in ih(rgb, box_of(a["all_uv"])).items()}}
        f += 1
    for k in frames:
        out.append({str(d): got[k + d] for d in (-1, 0, 1) if k + d in got})
    return out


def match(a: list[dict], b: list[dict]) -> list[tuple[int, int]]:
    """Which hits are the same swing: one clock shift that lines up the most of them within 60 ms."""
    best: list[tuple[int, int]] = []
    for x in a:
        for y in b:
            shift = y["t"] - x["t"]
            m = [(i, j) for i, p in enumerate(a) for j, r in enumerate(b) if abs(r["t"] - p["t"] - shift) < 60]
            best = max(best, m, key=len)
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("clips", type=Path), ap.add_argument("models", type=Path), ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args()
    from .readers import InstantHMR, MediaPipe

    mp = MediaPipe(o.models / "heavy.task")
    ih = InstantHMR(o.models / "instanthmr-medium-commercial.onnx", o.models / "mhr-body.onnx")
    hits = json.loads((o.clips / "contacts-by-eye.json").read_text())["hits"]
    side = read_clip(o.clips / SIDE[1], [h["first"] for h in hits[SIDE[0]]], mp, ih)
    rows = []
    for name, file in PAIRS:
        back = read_clip(o.clips / file, [h["first"] for h in hits[name]], mp, ih)
        for i, j in match(hits[SIDE[0]], hits[name]):
            read = lambda g: {"A": flat(g, "r"), "B": three(g, "mp", "r"), "C": three(g, "ih", "r")}
            rows.append({"clip": name, "side": read(side[i]), "back": read(back[j])})
    o.out.write_text(json.dumps(rows))
    print(len(rows), "swings seen by both")
    for n in NUMBERS:
        print(n)
        for r in "ABC":
            s, b = (np.array([x[w][r].get(n, np.nan) for x in rows]) for w in ("side", "back"))
            ok = np.isfinite(s) & np.isfinite(b)
            if ok.sum() < 3:
                print(f"  {r} read by both on {ok.sum()}")
                continue
            g = (b - s)[ok]
            print(f"  {r} both {ok.sum():2d}  side {np.median(s[ok]):6.1f}  behind {np.median(b[ok]):6.1f}  gap middle {np.median(g):6.1f}, largest tenth beyond {np.percentile(abs(g), 90):5.1f}, left after the shift {np.percentile(abs(g - np.median(g)), 90):5.1f}")


if __name__ == "__main__":
    main()
