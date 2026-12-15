"""THETIS tennis clips to raw pose, with Ghost's own MediaPipe code.

    python -m strokebank.thetis pose --root <THETIS checkout> [--workers 3]
    python -m strokebank.thetis rows --root <THETIS checkout>

THETIS (Gourgari et al., CVPRW 2013; github.com/THETIS-dataset/dataset): 55 people
filmed indoors by a Kinect, p1-p31 beginners and p32-p55 experts, 12 tennis strokes,
about 3 repeats each, 640x480 RGB at 17-18 fps. Shadow strokes: there is no ball.

Licence: the repository states no licence, only "please cite". So it is treated as
research use only (commercial_ok = False) and never goes into anything sold.

`pose` writes data/processed/strokebank/thetis/raw/<clip>.npz (git-ignored).
`rows` turns those into stroke-row-v1 rows in data/processed/strokebank/rows/thetis.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from strokebank.features import stroke_features
from strokebank.rows import OUT_ROOT, make_row, write_rows

SOURCE = "thetis"
RAW_DIR = OUT_ROOT / "thetis" / "raw"

STROKES = {  # THETIS folder -> (stroke family, stroke)
    "forehand_flat": ("forehand", "forehand_flat"),
    "forehand_openstands": ("forehand", "forehand_open_stance"),
    "forehand_slice": ("forehand", "forehand_slice"),
    "forehand_volley": ("volley", "forehand_volley"),
    "backhand": ("backhand", "backhand_one_hand"),
    "backhand2hands": ("backhand", "backhand_two_hand"),
    "backhand_slice": ("backhand", "backhand_slice"),
    "backhand_volley": ("volley", "backhand_volley"),
    "flat_service": ("serve", "serve_flat"),
    "kick_service": ("serve", "serve_kick"),
    "slice_service": ("serve", "serve_slice"),
    "smash": ("overhead", "smash"),
}
NAME = re.compile(r"^p(\d+)_([a-z0-9]+)_s(\d+)\.avi$", re.IGNORECASE)


def skill_of(subject: int) -> str:
    """THETIS README: p1-p31 beginners, p32-p55 experts."""
    if 1 <= subject <= 31:
        return "beginner"
    if 32 <= subject <= 55:
        return "expert"
    raise ValueError(f"THETIS subject out of range: p{subject}")


def parse_clip(path: Path) -> dict:
    m = NAME.match(path.name)
    if not m or path.parent.name not in STROKES:
        raise ValueError(f"Not a THETIS RGB clip name: {path}")
    subject = int(m.group(1))
    family, stroke = STROKES[path.parent.name]
    return {"clip": path.stem, "subject": f"p{subject}", "skill": skill_of(subject),
            "family": family, "stroke": stroke, "repeat": int(m.group(3))}


def clips(root: Path) -> list[Path]:
    rgb = root / "VIDEO_RGB"
    if not rgb.is_dir():
        raise FileNotFoundError(f"No VIDEO_RGB folder under {root}")
    return sorted(p for d in sorted(rgb.iterdir()) if d.name in STROKES
                  for p in d.glob("*.avi") if NAME.match(p.name))


def _pose_one(path_str: str) -> tuple[str, str]:
    from pipeline.pose import extract_raw  # imported in the worker

    path = Path(path_str)
    out = RAW_DIR / f"{path.stem}.npz"
    if out.exists():
        return path.stem, "kept"
    try:
        raw = extract_raw(str(path), max_width=640)
    except Exception as exc:  # one bad file must not stop the run
        return path.stem, f"failed: {exc}"
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, fps=raw["fps"], t=raw["t"], img=raw["img"], world=raw["world"],
                        vis=raw["vis"], size=np.asarray(raw["size"]))
    os.replace(tmp, out)
    return path.stem, "posed"


def pose(root: Path, workers: int) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    todo = [str(p) for p in clips(root)]
    print(f"{len(todo)} THETIS clips; raw pose to {RAW_DIR}")
    counts: dict[str, int] = {}
    if workers <= 1:
        results = map(_pose_one, todo)
    else:
        import multiprocessing as mp

        pool = mp.get_context("spawn").Pool(workers)
        results = pool.imap_unordered(_pose_one, todo, chunksize=4)
    for i, (stem, status) in enumerate(results, 1):
        key = status.split(":")[0]
        counts[key] = counts.get(key, 0) + 1
        if key == "failed":
            print(f"  {stem}: {status}", file=sys.stderr)
        if i % 100 == 0:
            print(f"  {i}/{len(todo)} {counts}", flush=True)
    print(f"done {counts}")
    return 0 if counts.get("failed", 0) < len(todo) else 1


HAND_STROKES = ("forehand_flat", "forehand_open_stance", "serve_flat")


def handedness(root: Path) -> dict[str, str]:
    """Each person's hitting hand: the longer wrist path over their forehands and flat serves."""
    votes: dict[str, list[str]] = {}
    for path in clips(root):
        meta = parse_clip(path)
        npz = RAW_DIR / f"{path.stem}.npz"
        if meta["stroke"] not in HAND_STROKES or not npz.exists():
            continue
        with np.load(npz) as z:
            _, q = stroke_features(z["world"], z["vis"], float(z["fps"]))
        if q.get("usable"):
            votes.setdefault(meta["subject"], []).append(q["hitting_side"])
    return {s: max(set(v), key=v.count) for s, v in votes.items()}


def rows(root: Path) -> int:
    out: list[dict] = []
    missing = 0
    hands = handedness(root)
    for path in clips(root):
        meta = parse_clip(path)
        npz = RAW_DIR / f"{path.stem}.npz"
        if not npz.exists():
            missing += 1
            continue
        with np.load(npz) as z:
            fps = float(z["fps"])
            feats, quality = stroke_features(z["world"], z["vis"], fps, meta["family"],
                                             side=hands.get(meta["subject"]))
        out.append(make_row(
            source=SOURCE, sport="tennis", family=meta["family"], stroke=meta["stroke"],
            subject=meta["subject"], skill=meta["skill"], clip=meta["clip"],
            fps=fps, features=feats, quality=quality,
            outcome={}, ball="none (shadow strokes)",
        ))
    path = write_rows(SOURCE, out)
    print(f"{len(out)} rows to {path} ({missing} clips without pose)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.thetis")
    ap.add_argument("step", choices=("pose", "rows"))
    ap.add_argument("--root", type=Path, required=True, help="THETIS checkout (has VIDEO_RGB/)")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    return pose(a.root, a.workers) if a.step == "pose" else rows(a.root)


if __name__ == "__main__":
    raise SystemExit(main())
