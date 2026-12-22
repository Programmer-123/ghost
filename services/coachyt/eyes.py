"""What an open picture model sees at each joint of the player. Owner: aryan.

A skeleton has no racket, no grip and no fingers. An open picture model (DINOv2, Apache 2.0, trained by its makers on
general photos, frozen here) turns a still into a grid of descriptions. This file reads that grid at the player's
joints and a little past each wrist, where a racket, club or bat would be. No picture is kept: only the numbers, in
the order of the hitting side first, so that a left-hander and a right-hander read the same.

    python -m coachyt.eyes read  --work <own folder> --stills <folder> --jobs jobs.json [--part 0 --of 4]
    python -m coachyt.eyes join  --work <own folder>

jobs.json holds [clip number in clips.npz, still 0 to 3, file name, [x0, y0, x1, y1]], the box in picture heights.
The numbers may improve the coaching model; the stills are never shown and never leave the machine.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from coachyt import files
from coachyt.pack import AT, FPS, JOINTS

MODEL, SIZE, WIDTH = "vit_base_patch14_reg4_dinov2.lvd142m", 280, 768
PAST = (0.7, 1.6)  # forearm lengths past the wrist
MARGIN = 1.35  # the crop is this much larger than the player
_RIGHT, _LEFT = ([k for j, k in AT.items() if j and j % 2 == side] for side in (0, 1))
_RAW = 2 + len(JOINTS) + 2 * len(PAST)  # as read: whole crop, player's box, joints, past the left and the right wrist
SPOTS = ("crop", "player", "nose", *(f"{n}:{s}" for s in ("hitting", "other") for n in (
    "ear", "shoulder", "elbow", "wrist", "finger", "hip", "knee", "ankle", "heel", "toe")),
    *(f"past_{p}:{s}" for s in ("hitting", "other") for p in PAST))


def order(left: bool | None) -> list[int]:
    """Where each of SPOTS sits in what was read, for a player who hits with the left or the right hand."""
    a, b = [2 + k for k in _RIGHT], [2 + k for k in _LEFT]
    end = 2 + len(JOINTS)
    pa, pb = [end + len(PAST) + i for i in range(len(PAST))], [end + i for i in range(len(PAST))]
    return [0, 1, 2, *b, *a, *pb, *pa] if left else [0, 1, 2, *a, *b, *pa, *pb]


def past_wrists(p: np.ndarray) -> np.ndarray:
    """(2 x PAST, 2): points on the line from elbow to wrist, carried on past the wrist, left arm first."""
    return np.array([p[AT[w]] + s * (p[AT[w]] - p[AT[e]]) for w, e in ((15, 13), (16, 14)) for s in PAST])


def frame_of(mask: np.ndarray, still: int, near: int = 2) -> int | None:
    """The filmed frame closest to a still, or None when the skeleton is missing there."""
    f = int(round((still + 0.5) * 2.5 * FPS))
    have = [i for i in range(max(0, f - near), min(len(mask), f + near + 1)) if mask[i]]
    return min(have, key=lambda i: abs(i - f)) if have else None


def read(work: Path, stills: Path, jobs: list, out: Path, batch: int = 8, log=print) -> int:
    """Run the picture model over the stills of `jobs` and keep one line of numbers per spot."""
    import cv2
    import timm
    import torch

    torch.set_num_threads(1)
    with np.load(work / "clips.npz") as z:
        mask = z["mask"]
    with np.load(work / "look.npz") as z:
        flat = z["flat"]
    net = timm.create_model(MODEL, pretrained=True, img_size=SIZE, num_classes=0).eval()
    skip, grid = net.num_prefix_tokens, SIZE // net.patch_embed.patch_size[0]
    mean, std = (np.array(net.pretrained_cfg[k], np.float32) * 255 for k in ("mean", "std"))
    key, got, wait = [], [], []

    def go() -> None:
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            y = net.forward_features(torch.from_numpy(np.stack([w[0] for w in wait]))).float()
        g = y[:, skip:].transpose(1, 2).reshape(len(wait), -1, grid, grid)
        pts = torch.from_numpy(np.stack([w[1] for w in wait]))[:, :, None] * 2 - 1
        at = torch.nn.functional.grid_sample(g, pts, align_corners=False, padding_mode="border")[..., 0]
        box = torch.stack([g[i, :, _cut(w[2][1], w[2][3], grid), _cut(w[2][0], w[2][2], grid)].mean((1, 2))
                           for i, w in enumerate(wait)])
        got.append(torch.cat([y[:, :1], box[:, None], at.transpose(1, 2)], 1).numpy().astype(np.float16))
        wait.clear()

    for n, (clip, k, name, box) in enumerate(jobs):
        f = frame_of(mask[clip], k)
        if f is None:
            continue
        im = cv2.imread(str(stills / name))
        h = im.shape[0]
        p = flat[clip, f].astype(np.float32) * h
        x0, y0, x1, y1 = (v * h for v in box)
        s = SIZE / (max(x1 - x0, y1 - y0) * MARGIN)
        m = np.array([[s, 0, SIZE / 2 - (x0 + x1) / 2 * s], [0, s, SIZE / 2 - (y0 + y1) / 2 * s]], np.float32)
        a = cv2.warpAffine(im, m, (SIZE, SIZE), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        a = (cv2.cvtColor(a, cv2.COLOR_BGR2RGB).astype(np.float32) - mean) / std
        spots = ((np.r_[p, past_wrists(p)] * s + m[:, 2]) / SIZE).astype(np.float32)
        edge = np.clip([(x0 * s + m[0, 2]) / SIZE, (y0 * s + m[1, 2]) / SIZE, (x1 * s + m[0, 2]) / SIZE,
                        (y1 * s + m[1, 2]) / SIZE], 0, 1)
        wait.append((a.transpose(2, 0, 1), spots, edge))
        key.append((clip, k))
        if len(wait) == batch:
            go()
        if n % 500 == 499:
            log(f"{n + 1} of {len(jobs)} stills")
    if wait:
        go()
    np.savez(out, key=np.array(key), f=np.concatenate(got), **{k: v for k, v in files.PROVENANCE.items()})
    return len(key)


def _cut(a: float, b: float, n: int) -> slice:
    lo = min(int(a * n), n - 1)
    return slice(lo, max(lo + 1, int(np.ceil(b * n))))


def join(work: Path, parts: list[Path]) -> float:
    """One big array over all clips: eyes.npy (clips, 4, spots, width), half floats, NaN where nothing was read."""
    with np.load(work / "clips.npz") as z:
        names = [str(n) for n in z["names"]]
    from coachyt.lab import left_hands

    left = left_hands(names, work)
    out = np.lib.format.open_memmap(work / "eyes.npy", "w+", np.float16, (len(names), 4, len(SPOTS), WIDTH))
    out[:] = np.nan
    n = 0
    for p in parts:
        with np.load(p) as z:
            key, f = z["key"], z["f"]
        for (c, k), v in zip(key, f):
            out[c, k] = v[order(left[c])]
        n += len(key)
    out.flush()
    return n / (4 * len(names))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m coachyt.eyes")
    ap.add_argument("cmd", choices=("read", "join"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--stills")
    ap.add_argument("--jobs")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args(argv)
    work = Path(a.work).expanduser()
    if a.cmd == "read":
        jobs = json.loads(Path(a.jobs).read_text(encoding="utf-8"))[a.part::a.of]
        print(read(work, Path(a.stills), jobs, work / f"eyes_part_{a.part}.npz"), "stills read")
    else:
        print(f"{join(work, sorted(work.glob('eyes_part_*.npz'))):.0%} of all stills have a description")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
