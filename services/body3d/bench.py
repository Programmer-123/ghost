"""The trackers against real sports video with known 3D bodies: ASPset-510, CC0. Three steps, each kept on disk.

    python -m body3d.bench cut   <ASPset-510 folder> <work>       # the pictures needed, from the clips that are there
    python -m body3d.bench read  <work> <models folder> [--part 0/4]
    python -m body3d.bench score <work> [--held-out]

Rules and pass marks: docs/frontier/BODY3D.md, written before any video was opened. Needs ezc3d, cv2, mediapipe and
onnxruntime for the first two steps, numpy alone for the last.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .angles import I, J
from .viewpoint import moments

CAMS = ("left", "mid", "right")
HELD_OUT = ("14ce", "5ff4", "b3c1", "c9f8", "fb7c")
FPS = 50
FILL = 0.45


def camera(folder: Path, who: str, cam: str, part: str = "trainval") -> tuple[np.ndarray, np.ndarray]:
    d = json.loads((folder / part / "cameras" / who / f"{who}-{cam}.json").read_text())
    return np.array(d["intrinsic_matrix"]).reshape(3, 4)[:, :3], np.array(d["extrinsic_matrix"]).reshape(4, 4)


def unseen(p: np.ndarray) -> list[tuple[int, str]]:
    """Fast-hand moments the first check never opened: at least 0.7 s from every one it did."""
    old = [i for i, _ in moments(p, fps=FPS)]
    return [m for m in moments(p, apart=0.75, fps=FPS) if all(abs(m[0] - i) >= 0.7 * FPS for i in old)]


def cut(folder: Path, work: Path, people: list[str] | None = None, part: str = "trainval", fresh: bool = False) -> None:
    import cv2
    import ezc3d

    (work / "cut").mkdir(parents=True, exist_ok=True)
    clips = sorted({(r[0], r[1]) for r in csv.reader((folder / "splits.csv").open()) if (r[2] == "test") == (part == "test")})
    for who, clip in clips:
        if people and who not in people:
            continue
        videos = {c: folder / part / "videos" / who / f"{who}-{clip}-{c}.mkv" for c in CAMS}
        if part == "test":  # one camera a clip
            videos = {c: v for c, v in videos.items() if v.exists()}
        if not videos or not all(v.exists() for v in videos.values()):
            continue
        c3d = ezc3d.c3d(str(folder / part / "joints_3d" / who / f"{who}-{clip}.c3d"))
        names = c3d["parameters"]["POINT"]["LABELS"]["value"]
        order = [names.index({"l": "left", "r": "right"}[n[0]] + n[1:]) for n in J]
        p = c3d["data"]["points"][:3].transpose(2, 1, 0)[:, order] / 1000  # metres, y down
        picks = [(i, side) for i, side in (unseen(p) if fresh else moments(p, fps=FPS)) if 4 <= i < len(p) - 4 and np.isfinite(p[i - 3 : i + 4]).all()]
        for cam, video in videos.items():
            k, e = camera(folder, who, cam, part)
            boxes = np.array([[float(x) for x in r] for r in list(csv.reader((folder / part / "boxes" / who / f"{who}-{clip}-{cam}.csv").open()))[1:]])
            want = {i + d: (i, d) for i, _ in picks for d in (-1, 0, 1)}
            v, f = cv2.VideoCapture(str(video)), 0
            while want and f <= max(want):
                ok = v.grab()
                if not ok:
                    break
                if f in want:
                    i, d = want[f]
                    im = v.retrieve()[1]
                    b = boxes[i]
                    h = (b[3] - b[1]) / FILL
                    x0, y0 = (b[0] + b[2]) / 2 - h * 8 / 9, (b[1] + b[3]) / 2 - h / 2
                    s = 720 / h
                    out = cv2.warpAffine(im, np.array([[s, 0, -x0 * s], [0, s, -y0 * s]]), (1280, 720), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
                    cv2.imwrite(str(work / "cut" / f"{who}-{clip}-{i}-{cam}-{d}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if d == 0:
                        world = np.concatenate([p, np.ones((*p.shape[:2], 1))], -1)
                        cp = (world[i - 3 : i + 4] * [1000, 1000, 1000, 1]) @ e[:3].T / 1000
                        uv = cp[3] @ k.T
                        side = dict(picks)[i]
                        meta = {"who": who, "clip": clip, "frame": i, "cam": cam, "arm": side, "focal": k[0, 0] * s,
                                "true": cp[3].tolist(), "up": (-e[:3, 1]).tolist(), "hand": (cp[6] - cp[0])[I[f"{side}_wrist"]].tolist(),
                                "uv": ((uv[:, :2] / uv[:, 2:] - [x0, y0]) * s).tolist()}
                        (work / "cut" / f"{who}-{clip}-{i}-{cam}.json").write_text(json.dumps(meta))
                f += 1


def read(work: Path, models: Path, part: int, parts: int, phone_only: bool = False) -> None:
    import cv2

    from .readers import InstantHMR, MediaPipe, box_of

    mp = MediaPipe(models / "heavy.task")
    ih = None if phone_only else InstantHMR(models / "instanthmr-medium-commercial.onnx", models / "mhr-body.onnx")
    (work / "read").mkdir(exist_ok=True)
    for f in sorted((work / "cut").glob("*.json"))[part::parts]:
        to = work / "read" / f.name
        if to.exists():
            continue
        m = json.loads(f.read_text())
        m["got"] = {}
        for d in (-1, 0, 1):
            im = cv2.imread(str(f.with_suffix("")) + f"-{d}.jpg")
            if im is None:
                continue
            rgb = im[:, :, ::-1].copy()
            a = mp(rgb)
            if a is None:
                continue
            box = box_of(a["all_uv"])
            one = {"mp": {k: a[k].tolist() for k in ("uv", "p", "seen")}}
            if ih:
                one["ih"] = {k: v.tolist() for k, v in ih(rgb, box, m["focal"]).items()}
                one["ih_lens"] = {k: v.tolist() for k, v in ih(rgb, box).items()}
            m["got"][str(d)] = one
        to.write_text(json.dumps(m))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="do", required=True)
    a = sub.add_parser("cut")
    a.add_argument("folder", type=Path), a.add_argument("work", type=Path), a.add_argument("--people", nargs="*"), a.add_argument("--part", default="trainval"), a.add_argument("--fresh", action="store_true")
    a = sub.add_parser("read")
    a.add_argument("work", type=Path), a.add_argument("models", type=Path), a.add_argument("--part", default="0/1"), a.add_argument("--phone-only", action="store_true")
    a = sub.add_parser("score")
    a.add_argument("work", type=Path), a.add_argument("--held-out", action="store_true"), a.add_argument("--out", type=Path)
    o = ap.parse_args()
    if o.do == "cut":
        cut(o.folder, o.work, o.people, o.part, o.fresh)
    elif o.do == "read":
        i, n = map(int, o.part.split("/"))
        read(o.work, o.models, i, n, o.phone_only)
    else:
        from .score import run

        run(o.work, o.held_out, o.out)


if __name__ == "__main__":
    main()
